"""
services/chunking.py

Sliding-window chunking over approximate tokens. Implemented from scratch (no LangChain or other RAG framework).

How sections become chunks
  1. Consecutive text or transcript sections of one document form a stream: one PDF page, a whole TXT file, or a
     whole audio transcript. PDF streams never cross a page, so page citations stay exact.
  2. Each stream is cut into fixed windows of chunk_size approximate tokens; consecutive windows share exactly
     chunk_overlap tokens. Windows start at 0, stride, 2 x stride, ... (stride = chunk_size - chunk_overlap) and the
     last window ends at the final token, so no text is lost.
  3. Tables (content_type "table") are split by whole rows, with the header row and its separator repeated in every
     piece, measured in the same approximate tokens. Figure descriptions are windowed on their own.

Every chunk is an exact, contiguous slice of the stream text and keeps the section metadata (source, document_id,
page_number, timestamp, modality, content_type, section_title, speaker_id, start_time, end_time, extraction_method,
extraction_confidence, figure_label, bbox). Audio windows that cover several utterances get the merged time range.
"""

import hashlib
import logging
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Section fields copied onto every chunk (None when the extractor did not provide them)
CARRIED_METADATA = (
    "content_type", "section_title", "speaker_id", "start_time", "end_time",
    "extraction_method", "extraction_confidence", "document_id", "legacy_document_id", "figure_label", "bbox",
)

def _validate(chunk_size: int, chunk_overlap: int) -> None:
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("Chunk size must be a positive integer.")
    if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int) or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Chunk overlap must be between 0 and chunk_size - 1.")


def _fragments(row: str, width: int) -> List[str]:
    """Cuts one table row line into pieces of at most width characters, preferring cell and word boundaries."""
    width = max(width, 8)
    out, rest = [], row
    while len(rest) > width:
        cut = max(rest.rfind("|", 0, width), rest.rfind(" ", 0, width))
        if cut <= 0:
            cut = width
        out.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest:
        out.append(rest)
    return out


def _split_table(text: str, chunk_size: int, measure: Optional[Callable[[str], int]] = None) -> Optional[List[Dict[str, Any]]]:
    """
    Splits a Markdown table section into pieces of whole rows, repeating the header in each piece.

    Design decisions:
      * Overlap is not applied to tables: every piece repeats the header and holds complete rows, so each piece is
        self-contained.
      * A row longer than the space left is cut into fragments labelled "[row part i/n]", so the size limit holds.
      * If the header (plus any caption) takes more than half of chunk_size it is not repeated (header_repeated=False).
      * A piece is a RECONSTRUCTION (header + rows), not one contiguous span of the source text. start_char and
        end_char bound the source rows it covers; original_row_start/original_row_end are 0-based data-row numbers.

    `measure` gives the size of a piece of text; the default is approx_token_count, the unit of chunk_size. Row
    fragments are cut by characters, which keeps them within the token budget because every approximate token is at
    least one character long.

    Returns a list of dicts (text, start_char, end_char, original_row_start, original_row_end, header_repeated,
    row_split) or None when the text has no Markdown table.
    """
    lines: List[Tuple[int, int, str]] = []
    pos = 0
    for raw in text.split("\n"):
        lines.append((pos, pos + len(raw), raw))
        pos += len(raw) + 1
    if measure is None:
        measure = approx_token_count
    table_idx = [i for i, (_, _, ln) in enumerate(lines) if ln.lstrip().startswith("|")]
    if len(table_idx) < 3:
        return None
    first, last = table_idx[0], table_idx[-1]
    header = [lines[first][2], lines[first + 1][2]]        # column names and the --- separator
    rows = lines[first + 2: last + 1]
    prefix = "\n".join(ln for _, _, ln in lines[:first] if ln.strip())
    suffix_lines = [ln for _, _, ln in lines[last + 1:] if ln.strip()]

    head_text = (prefix + "\n\n" if prefix else "") + "\n".join(header)
    header_repeated = measure(head_text) <= chunk_size // 2
    if not header_repeated:
        head_text = ""
    overhead = measure(head_text) + 1 if head_text else 0
    budget = max(8, chunk_size - overhead)

    pieces: List[Dict[str, Any]] = []
    group: List[Tuple[int, Tuple[int, int, str]]] = []
    size = 0

    def emit(body: str, start: int, end: int, r0: int, r1: int, split: bool):
        pieces.append({
            "text": (head_text + "\n" + body) if head_text else body,
            "start_char": start, "end_char": end, "original_row_start": r0, "original_row_end": r1,
            "header_repeated": header_repeated, "row_split": split,
        })

    def flush():
        nonlocal group, size
        if group:
            emit("\n".join(r[2] for _, r in group), group[0][1][0], group[-1][1][1], group[0][0], group[-1][0], False)
            group, size = [], 0

    for idx, row in enumerate(rows):
        row_len = measure(row[2]) + 1
        if row_len > budget:
            flush()
            parts = _fragments(row[2], budget - 20)
            for n, part in enumerate(parts, 1):
                emit(f"[row part {n}/{len(parts)}] {part}", row[0], row[1], idx, idx, True)
            continue
        if group and size + row_len > budget:
            flush()
        group.append((idx, row))
        size += row_len
    flush()
    if suffix_lines and pieces:
        note = "\n".join(suffix_lines)
        if measure(pieces[-1]["text"]) + 1 + measure(note) <= chunk_size:
            pieces[-1]["text"] += "\n" + note
            pieces[-1]["end_char"] = len(text)
        else:
            for part in _fragments(note, chunk_size - 20) if measure(note) > chunk_size else [note]:
                pieces.append({"text": part, "start_char": lines[last + 1][0], "end_char": len(text),
                               "original_row_start": None, "original_row_end": None,
                               "header_repeated": False, "row_split": False})
    return pieces or None


def _chunk_metadata(section: Dict[str, Any]) -> Dict[str, Any]:
    meta = {key: section.get(key) for key in CARRIED_METADATA}
    meta["content_type"] = section.get("content_type") or "text"
    table = section.get("table_data") or {}
    if table.get("pages"):
        meta["table_pages"] = list(table["pages"])
    return meta


# ---------------------------------------------------------------------------
# Sliding-window chunking over approximate tokens
# ---------------------------------------------------------------------------
#
# Token approximation (deterministic, no network, no model download)
#   Gemini's tokenizer is not available offline for the embedding model (the SDK's LocalTokenizer is marked
#   experimental, downloads its model files at runtime and covers generation models only). So window sizes use a
#   documented approximation instead. One approximate token is:
#     * a run of word characters (Unicode letters, digits, combining marks, underscore), cut into pieces of at most
#       MAX_WORD_UNIT_CHARS characters (never in front of a combining mark, so Indic syllables stay whole);
#     * a single CJK ideograph or kana character (these scripts are written without spaces);
#     * a single punctuation or symbol character.
#   Whitespace is not counted. For English prose Gemini produces roughly 1.2 to 1.4 real tokens per approximate
#   token, so a 256-unit window is about 300 to 360 real tokens. The approximation only decides where windows start
#   and end; every chunk is still an exact, contiguous slice of the source text.

STRATEGY_SLIDING_WINDOW = "sliding_window"   # recorded on every chunk as chunking_strategy

MAX_WORD_UNIT_CHARS = 20
MAX_WINDOW_TOKENS = 1024      # keeps windows inside the 2,048-token input limit of gemini-embedding-001
MAX_WINDOW_CHARS = 7500       # below the embedding service's 8,000-character guard; long windows are shortened
TEXT_STREAM_TYPES = {"text", "transcript"}
_STREAM_SEPARATOR = "\n\n"


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (0x3040 <= cp <= 0x30FF or 0x3400 <= cp <= 0x4DBF or 0x4E00 <= cp <= 0x9FFF
            or 0xF900 <= cp <= 0xFAFF or 0x20000 <= cp <= 0x2FA1F)


def _is_word_char(ch: str) -> bool:
    return ch == "_" or unicodedata.category(ch)[0] in "LNM"


def token_spans(text: str) -> List[Tuple[int, int]]:
    """(start, end) character spans of the approximate tokens in text, in order. See the note above."""
    spans: List[Tuple[int, int]] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if _is_cjk(ch) or not _is_word_char(ch):
            spans.append((i, i + 1))
            i += 1
            continue
        j = i + 1
        while j < n and _is_word_char(text[j]) and not _is_cjk(text[j]):
            j += 1
        a = i
        while a < j:
            b = min(a + MAX_WORD_UNIT_CHARS, j)
            while a + 1 < b < j and unicodedata.category(text[b])[0] == "M":
                b -= 1                                   # do not separate a base letter from its marks
            spans.append((a, b))
            a = b
        i = j
    return spans


def approx_token_count(text: str) -> int:
    """Number of approximate tokens in text (the unit used by the sliding-window strategy)."""
    return len(token_spans(text))


def _window_bounds(units: List[Tuple[int, int]], size: int, overlap: int, max_chars: int) -> List[Tuple[int, int]]:
    """
    Token-index windows [start, end) of at most `size` units, consecutive windows sharing `overlap` units.

    Windows start at 0, stride, 2*stride, ... (stride = size - overlap) and the last one ends at the final unit, so no
    text is lost and every window adds at least one new unit. A window whose characters exceed max_chars is shortened
    from the right; the next window then starts early enough that nothing is skipped.
    """
    n = len(units)
    if n == 0:
        return []
    stride = size - overlap
    out: List[Tuple[int, int]] = []
    start = 0
    while True:
        end = min(start + size, n)
        if units[end - 1][1] - units[start][0] > max_chars:
            lo, hi = start + 1, end                        # largest end whose span fits
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if units[mid - 1][1] - units[start][0] <= max_chars:
                    lo = mid
                else:
                    hi = mid - 1
            end = lo
        out.append((start, end))
        if end >= n:
            return out
        start = min(start + stride, max(start + 1, end - overlap))


def _clock(seconds: float, hours: bool) -> str:
    s = int(round(max(0.0, seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}" if hours else f"{h * 60 + m:02d}:{sec:02d}"


def _time_range(start: Optional[float], end: Optional[float]) -> str:
    """Same "MM:SS - MM:SS" format the audio extractor writes."""
    if start is None:
        return "00:00 - End"
    hours = max(start, end or 0.0) >= 3600
    return f"{_clock(start, hours)} - {_clock(end, hours) if end is not None else 'End'}"


def _stream_key(section: Dict[str, Any]) -> Tuple[Any, ...]:
    """Consecutive text sections with the same key form one stream. PDF streams never cross a page."""
    page = section.get("page_number", 1) if section.get("modality", "pdf") == "pdf" else None
    return (section.get("source", "document"), section.get("document_id"), section.get("modality", "pdf"),
            section.get("content_type") or "text", page)


def _streams(pages_data: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Groups the non-empty sections into streams, keeping document order. Tables and figures stand alone."""
    streams: List[List[Dict[str, Any]]] = []
    last_key = None
    for section in pages_data:
        text = section.get("text") or ""
        if not isinstance(text, str) or not text.strip():
            continue
        ctype = section.get("content_type") or "text"
        key = _stream_key(section)
        if ctype in TEXT_STREAM_TYPES and streams and key == last_key:
            streams[-1].append(section)
        else:
            streams.append([section])
        last_key = key if ctype in TEXT_STREAM_TYPES else None
    return streams


def _merge_window_metadata(sections: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Metadata for a window that covers one or more consecutive sections of the same stream."""
    first, last = sections[0], sections[-1]
    meta = {
        "source": first.get("source", "document"),
        "page_number": first.get("page_number", 1),
        "timestamp": first.get("timestamp"),
        "modality": first.get("modality", "pdf"),
    }
    meta.update(_chunk_metadata(first))
    meta["spanned_sections"] = [s.get("page_number", 1) for s in sections]
    if len(sections) == 1:
        return meta
    meta["section_title"] = next((s.get("section_title") for s in sections if s.get("section_title")), None)
    speakers = list(dict.fromkeys(s.get("speaker_id") for s in sections if s.get("speaker_id")))
    meta["speaker_id"] = speakers[0] if len(speakers) == 1 else None
    if len(speakers) > 1:
        meta["speaker_ids"] = speakers
    if first.get("start_time") is not None:
        meta["start_time"], meta["end_time"] = first.get("start_time"), last.get("end_time")
        meta["timestamp"] = _time_range(meta["start_time"], meta["end_time"])
    confidences = [s.get("extraction_confidence") for s in sections if isinstance(s.get("extraction_confidence"), (int, float))]
    meta["extraction_confidence"] = min(confidences) if confidences else None
    methods = list(dict.fromkeys(s.get("extraction_method") for s in sections if s.get("extraction_method")))
    meta["extraction_method"] = "+".join(methods) if methods else first.get("extraction_method")
    return meta


def _sliding_window_pieces(stream: List[Dict[str, Any]], size: int, overlap: int,
                           max_chars: int) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Returns (metadata, piece) pairs for one stream."""
    first = stream[0]
    if (first.get("content_type") or "text") == "table":
        rows = _split_table(first["text"], size, measure=approx_token_count)
        if rows:
            meta = _merge_window_metadata(stream)
            for piece in rows:
                piece["split_method"] = "table_rows"
                piece["token_count"] = approx_token_count(piece["text"])
            return [(meta, piece) for piece in rows]

    parts: List[str] = []
    bounds: List[Tuple[int, int]] = []           # character range of each section inside the stream text
    pos = 0
    for section in stream:
        body = section["text"].strip()
        if parts:
            pos += len(_STREAM_SEPARATOR)
        parts.append(body)
        bounds.append((pos, pos + len(body)))
        pos += len(body)
    text = _STREAM_SEPARATOR.join(parts)
    units = token_spans(text)
    out = []
    for w, (u0, u1) in enumerate(_window_bounds(units, size, overlap, max_chars)):
        a, b = units[u0][0], units[u1 - 1][1]
        covered = [sec for sec, (s0, s1) in zip(stream, bounds) if s0 < b and s1 > a]
        piece = {"text": text[a:b], "start_char": a, "end_char": b, "offset_basis": "stream",
                 "split_method": "token_window", "window_index": w, "token_count": u1 - u0}
        out.append((_merge_window_metadata(covered), piece))
    return out


def _chunk_key(doc: str, strategy: str, size: int, overlap: int, ordinal: int, chunk: Dict[str, Any]) -> str:
    """Deterministic chunk identity: same document, settings and position give the same key on every run."""
    text_hash = hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest()
    raw = f"{doc}|{strategy}|{size}|{overlap}|{ordinal}|{chunk.get('start_char')}|{chunk.get('end_char')}|{text_hash}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def chunk_document(
    pages_data: List[Dict[str, Any]],
    chunk_size: int = 256,
    chunk_overlap: int = 64,
) -> List[Dict[str, Any]]:
    """
    Splits extracted sections into overlapping sliding windows while keeping their metadata.

    Args:
        pages_data: Sections from the document processor (dicts with at least 'text').
        chunk_size: Window size in approximate tokens, from 1 to MAX_WINDOW_TOKENS.
        chunk_overlap: Tokens shared by consecutive windows, from 0 to chunk_size - 1.

    Returns:
        Chunk dicts with chunk_id (sequential int), chunk_key (deterministic hash), chunking_strategy
        ("sliding_window"), text, source, page_number, timestamp, modality, the carried section metadata, and
        split_method ("token_window" or "table_rows"), token_count, window_index, spanned_sections (the page or section
        numbers the window covers) and offset_basis "stream" (start_char/end_char index the stream text: the stripped
        section texts joined by a blank line). Empty or whitespace-only sections produce no chunks.
    """
    _validate(chunk_size, chunk_overlap)
    if chunk_size > MAX_WINDOW_TOKENS:
        raise ValueError(f"Window size must be at most {MAX_WINDOW_TOKENS} approximate tokens "
                         "(the embedding model accepts about 2,048 tokens).")
    strategy = STRATEGY_SLIDING_WINDOW
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for stream in _streams(pages_data):
        pairs.extend(_sliding_window_pieces(stream, chunk_size, chunk_overlap, MAX_WINDOW_CHARS))

    chunks: List[Dict[str, Any]] = []
    ordinals: Dict[str, int] = {}
    for meta, piece in pairs:
        if not piece["text"].strip():
            continue
        chunk = {k: (list(v) if isinstance(v, list) else v) for k, v in meta.items()}   # no shared lists
        chunk.update(piece)
        doc = str(chunk.get("document_id") or chunk.get("source") or "document")
        ordinal = ordinals.get(doc, 0)
        ordinals[doc] = ordinal + 1
        chunk["chunk_id"] = len(chunks)
        chunk["chunking_strategy"] = strategy
        chunk["chunk_key"] = _chunk_key(doc, strategy, chunk_size, chunk_overlap, ordinal, chunk)
        chunks.append(chunk)
    logger.info("Chunked %d sections into %d chunks (size=%d, overlap=%d approximate tokens)",
                len(pages_data), len(chunks), chunk_size, chunk_overlap)
    return chunks
