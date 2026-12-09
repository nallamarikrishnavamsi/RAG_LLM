"""
services/document_processor.py

Document loading and content extraction for PDF, TXT and Audio files.

Every extractor returns a list of "sections". A section is a plain dict with the
same keys for all three formats, so chunking, embedding and retrieval never need
to know which extractor produced the text:

    text, source, modality, page_number, timestamp,
    content_type, section_title, speaker_id, start_time, end_time,
    extraction_method, extraction_confidence, figure_label, warnings,
    document_id, bbox, table_data, layout

Fields that do not apply to a format are None (never invented).

PDF   : digital text in reading order (multi-column aware), repeated headers and
        footers removed, headings detected, ruled tables converted to Markdown,
        scanned pages sent to OCR (Tesseract first, Gemini vision as fallback),
        figures and charts described by a vision model.
TXT   : reliable encoding detection, Unicode normalisation, paragraph and heading
        preservation, size validation, section splitting for large files.
Audio : format and size validation, optional FFmpeg preprocessing, silence-aware
        splitting of long recordings, timestamped and speaker-labelled
        transcription through Gemini, timestamp validation and repair.

Optional tools are used when present and skipped with a warning when absent:
Tesseract + pytesseract + Pillow (OCR), charset-normalizer (encodings),
FFmpeg + ffprobe (audio preprocessing and splitting).
"""

import codecs
import hashlib
import io
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import unicodedata
import wave
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

try:
    import pymupdf as fitz  # current PyMuPDF name
except ImportError:  # older releases only ship the fitz name
    import fitz

import numpy as np

from google.genai import types

from utils.config import DEFAULT_LLM_MODEL, LLM_FALLBACK_MODELS
from utils.gemini_client import (
    GeminiError,
    TIMEOUT as _KIND_TIMEOUT,
    call_with_retry,
    get_client,
    run_with_model_fallback,
)


try:
    import pytesseract
    from PIL import Image
except ImportError:  # OCR through Tesseract is optional
    pytesseract = None
    Image = None

try:
    from charset_normalizer import from_bytes as _detect_charset
except ImportError:  # encoding detection falls back to a fixed list
    _detect_charset = None


logger = logging.getLogger("rag.extraction")


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

DEFAULT_OPTIONS: Dict[str, Any] = {
    "enable_ocr": True,           # OCR for scanned or garbled PDF pages
    "extract_tables": True,       # tables -> Markdown sections plus structured rows
    "borderless_tables": True,    # also look for tables without ruling lines (heuristic)
    "extract_equations": True,    # mark equations, convert them to LaTeX with the vision model when a key is given
    "describe_images": True,      # vision-model descriptions of figures (needs API key)
    "denoise_audio": False,       # extra FFmpeg noise filter before transcription
    "label_speakers": True,       # ask the model to label speakers
    "segment_seconds": 600,       # target length of one audio segment
    "glossary": None,             # technical terms to spell exactly (list or comma-separated text)
}

VISION_MODEL = DEFAULT_LLM_MODEL          # figures, charts, equations and OCR fallback (see utils/config.py)
TRANSCRIBE_MODEL = DEFAULT_LLM_MODEL      # audio transcription

MAX_PDF_MB = 50
MAX_TXT_MB = 20
MAX_AUDIO_MB = 200
MAX_AUDIO_MINUTES = 180
MIN_SEGMENT_SECONDS = 30            # bounds for the segment_seconds option
MAX_SEGMENT_SECONDS = 3600
MIN_AUDIO_BYTES = 2048

OCR_DPI = 200
OCR_MIN_CHARS = 30            # fewer characters than this on an image page means "scanned"
OCR_MIN_CONFIDENCE = 0.60     # below this, Tesseract output is replaced by Gemini OCR when possible
MAX_GEMINI_OCR_PAGES = 60
OCR_LANG = os.getenv("OCR_LANG", "eng")   # e.g. "eng+hin"; unavailable languages are dropped

MAX_FIGURES_PER_DOC = 8
MAX_EQUATIONS_PER_DOC = 15     # vision calls spent on equations per PDF
MIN_FIGURE_PX = 120           # smallest raster image side worth describing
MAX_PDF_PAGES = 500           # pages per PDF: every page is read, so a small file with many pages can be slow
MAX_SECTION_CHARS = 20000     # large TXT files are split into sections of about this size
LOW_CONFIDENCE = 0.60


# ---------------------------------------------------------------------------
# Common section schema, reports and text cleaning
# ---------------------------------------------------------------------------

def make_section(
    text: str,
    source: str,
    modality: str,
    page_number: int = 1,
    timestamp: Optional[str] = None,
    content_type: str = "text",
    section_title: Optional[str] = None,
    speaker_id: Optional[str] = None,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    extraction_method: str = "",
    extraction_confidence: Optional[float] = None,
    figure_label: Optional[str] = None,
    warnings: Optional[List[str]] = None,
    document_id: Optional[str] = None,
    bbox: Optional[Tuple[float, ...]] = None,
    table_data: Optional[Dict[str, Any]] = None,
    layout: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Builds one extracted content unit in the shared schema."""
    return {
        "text": text,
        "source": source,
        "modality": modality,
        "page_number": page_number,
        "timestamp": timestamp,
        "content_type": content_type,        # text, table, image_description, transcript
        "section_title": section_title,
        "speaker_id": speaker_id,
        "start_time": start_time,            # seconds, audio only
        "end_time": end_time,                # seconds, audio only
        "extraction_method": extraction_method,
        "extraction_confidence": extraction_confidence,
        "figure_label": figure_label,
        "warnings": list(warnings) if warnings else [],
        "document_id": document_id,          # content hash of the source file (128-bit SHA-256 prefix)
        "legacy_document_id": None,          # the pre-version-10 12-character id, set in _finalize_sections
        "bbox": tuple(round(v, 1) for v in bbox) if bbox else None,   # PDF only: (x0, y0, x1, y1) in points
        "table_data": table_data,            # tables only: {"header": [...], "rows": [[...]], "pages": [...]}
        "layout": layout,                    # PDF text only: per block bbox, font size, bold, heading flag
    }


def _new_report(filename: str, modality: str) -> Dict[str, Any]:
    return {"source": filename, "modality": modality, "warnings": []}


def _warn(report: Optional[Dict[str, Any]], message: str) -> None:
    if report is not None and message not in report["warnings"]:
        report["warnings"].append(message)
        logger.warning("%s: %s", report.get("source", "?"), message)


def document_id_for(file_bytes: bytes) -> str:
    """
    Stable ID for a file, based on its content (the same file uploaded twice gets the same ID): the first 128 bits
    of its SHA-256, as 32 hex characters.
    """
    return hashlib.sha256(file_bytes).hexdigest()[:32]


def legacy_document_id_for(file_bytes: bytes) -> str:
    """
    The 12-character SHA-1 ID used up to version 9. It is still stored next to the new ID (legacy_document_id) so
    indexes created with the old scheme keep matching after re-indexing.
    """
    return hashlib.sha1(file_bytes).hexdigest()[:12]


def _dedupe_sections(sections: List[Dict[str, Any]], report: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Drops sections whose text repeats an earlier section of the same type, and says so."""
    seen = set()
    kept: List[Dict[str, Any]] = []
    for sec in sections:
        norm = re.sub(r"\s+", " ", sec["text"].lower()).strip()
        if len(norm) < 60:
            kept.append(sec)
            continue
        # repeated speech at a different time is real content (someone said it twice), so audio sections are only
        # duplicates when the timestamp matches too; repetition loops inside one section are handled elsewhere
        when = (sec.get("timestamp"), sec.get("start_time")) if sec.get("modality") == "audio" else None
        key = (sec["content_type"], hashlib.sha1(norm.encode("utf-8")).hexdigest(), when)
        if key in seen:
            where = f"page {sec['page_number']}" if sec["modality"] == "pdf" else f"section {sec['page_number']}"
            _warn(report, f"Duplicate content removed ({where}).")
            report["duplicates_removed"] = report.get("duplicates_removed", 0) + 1
            continue
        seen.add(key)
        kept.append(sec)
    return kept


def _finalize_sections(sections: List[Dict[str, Any]], report: Dict[str, Any], file_bytes: bytes) -> List[Dict[str, Any]]:
    """Removes duplicates and stamps the document ID on every section."""
    sections = _dedupe_sections(sections, report)
    doc_id = document_id_for(file_bytes)
    legacy_id = legacy_document_id_for(file_bytes)
    report["document_id"] = doc_id
    report["legacy_document_id"] = legacy_id
    for sec in sections:
        sec["document_id"] = doc_id
        sec["legacy_document_id"] = legacy_id
    logger.info("%s: extracted %d section(s), document_id=%s", report.get("source"), len(sections), doc_id)
    return sections


def _merge_options(options: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    merged = dict(DEFAULT_OPTIONS)
    if options:
        merged.update({k: v for k, v in options.items() if v is not None})
    pages = merged.get("max_pdf_pages", MAX_PDF_PAGES)
    if isinstance(pages, bool) or not isinstance(pages, int) or not 1 <= pages <= 20000:
        raise ValueError(f"max_pdf_pages must be an integer between 1 and 20000, got {pages!r}.")
    seg = merged["segment_seconds"]
    if isinstance(seg, bool) or not isinstance(seg, (int, float)) or not math.isfinite(seg) \
            or not MIN_SEGMENT_SECONDS <= seg <= MAX_SEGMENT_SECONDS:
        raise ValueError(f"segment_seconds must be a number between {MIN_SEGMENT_SECONDS} and {MAX_SEGMENT_SECONDS}, "
                         f"got {seg!r}.")
    return merged


def _check_size(file_bytes: bytes, limit_mb: int, filename: str, label: str) -> None:
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > limit_mb:
        raise ValueError(
            f"{label} file '{filename}' is {size_mb:.1f} MB, which is above the {limit_mb} MB limit."
        )


def clean_text(text: str) -> str:
    """
    Cleans and normalizes extracted raw text.
    Keeps single line breaks and blank lines between paragraphs.
    """
    if not text:
        return ""

    text = text.replace('\xa0', ' ').replace('\x00', '')
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r' ?\n ?', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


_BULLET_START = re.compile(r'^([•●▪◦‣\-\*–]|\(?\d{1,3}[.)]|\(?[a-zA-Z][.)])\s+')


def _join_lines(lines: List[str]) -> str:
    """
    Joins the lines of one paragraph into running text: soft line breaks become
    spaces, words split by a hyphen at a line end are re-joined, and list items
    keep their own line.
    """
    out: List[str] = []
    cur = ""
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        if not cur:
            cur = s
        elif _BULLET_START.match(s):
            out.append(cur)
            cur = s
        elif len(cur) > 1 and cur.endswith("-") and cur[-2].isalpha() and s[0].islower():
            cur = cur[:-1] + s
        else:
            cur = cur + " " + s
    if cur:
        out.append(cur)
    return "\n".join(out)


def text_quality(text: str) -> float:
    """
    Returns a 0..1 score for how clean extracted text looks. Replacement
    characters, private-use glyphs and unmapped "(cid:N)" tokens lower the score.
    """
    if not text:
        return 0.0
    bad = text.count("�") + 6 * len(re.findall(r"\(cid:\d+\)", text))
    bad += sum(1 for ch in text if unicodedata.category(ch) in ("Co", "Cn") or (unicodedata.category(ch) == "Cc" and ch not in "\n\t"))
    return max(0.0, 1.0 - min(1.0, 5.0 * bad / max(1, len(text))))


def is_garbled(text: str) -> bool:
    """True when text is mostly unreadable (broken font encodings in a PDF)."""
    return bool(text) and text_quality(text) < 0.75


# ---------------------------------------------------------------------------
# PDF: blocks, layout, headings, headers and footers
# ---------------------------------------------------------------------------

_MATH_FONT = re.compile(
    r"cmmi|cmsy|cmex|cmmib|msam|msbm|mathit|mathrm|cambria\s*math|stix|mathematica|euclid|latinmodern.?math|symbol",
    re.IGNORECASE,
)
_MATH_CHARS = set("∑∏∫∮√∞≈≠≤≥±×÷∂∇∈∉⊂⊆∪∩∧∨¬→←⇒⇔∀∃∘⊗⊕αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩ")


class _Block:
    """One text block of a PDF page with its position, font statistics and direction."""

    __slots__ = ("x0", "y0", "x1", "y1", "lines", "size", "bold", "chars", "rotated", "math_font_chars", "math_chars")

    def __init__(self, x0, y0, x1, y1, lines, size, bold, chars, rotated=False, math_font_chars=0, math_chars=0):
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.lines = lines
        self.size = size
        self.bold = bold
        self.chars = chars
        self.rotated = rotated                  # text runs vertically or at an angle on the page
        self.math_font_chars = math_font_chars  # characters set in a mathematical font
        self.math_chars = math_chars            # characters that are mathematical symbols

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def text(self) -> str:
        return " ".join(s.strip() for s in self.lines).strip()

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)


def _read_blocks(page) -> List[_Block]:
    """
    Reads text blocks with PyMuPDF get_text("dict"): bounding boxes, font sizes, bold flags,
    line directions and font names. Coordinates are converted to the visual page, so pages
    stored with a /Rotate flag are read upright.
    """
    blocks: List[_Block] = []
    try:
        data = page.get_text("dict")
    except Exception:
        return blocks
    rot = getattr(page, "rotation_matrix", None) if getattr(page, "rotation", 0) else None

    for b in data.get("blocks", []):
        if b.get("type") != 0:
            continue
        lines: List[str] = []
        size_sum = 0.0
        chars = 0
        bold_chars = 0
        math_font_chars = 0
        math_chars = 0
        rotated_chars = 0
        for ln in b.get("lines", []):
            spans = ln.get("spans", [])
            line_text = "".join(sp.get("text", "") for sp in spans)
            if not line_text.strip():
                continue
            lines.append(line_text)
            dx, dy = ln.get("dir", (1.0, 0.0))
            if rot is not None:
                v = fitz.Point(dx, dy) * fitz.Matrix(rot.a, rot.b, rot.c, rot.d, 0, 0)
                dx, dy = v.x, v.y
            line_rotated = abs(dy) > 0.3
            for sp in spans:
                txt = sp.get("text", "")
                n = len(txt.strip())
                if not n:
                    continue
                chars += n
                if line_rotated:
                    rotated_chars += n
                size_sum += sp.get("size", 0.0) * n
                font = sp.get("font", "")
                if (sp.get("flags", 0) & 16) or "bold" in font.lower():
                    bold_chars += n
                if _MATH_FONT.search(font):
                    math_font_chars += n
                math_chars += sum(1 for ch in txt if ch in _MATH_CHARS)
        if not lines or chars == 0:
            continue
        rect = fitz.Rect(b["bbox"])
        if rot is not None:
            rect = (rect * rot).normalize()
        blocks.append(_Block(
            rect.x0, rect.y0, rect.x1, rect.y1, lines, size_sum / chars, bold_chars / chars >= 0.6, chars,
            rotated=rotated_chars / chars > 0.5, math_font_chars=math_font_chars, math_chars=math_chars,
        ))
    return blocks


_PAGE_NUMBER = re.compile(r"^\W*(?:page|p\.?)?\s*\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?\W*$", re.IGNORECASE)


def _margin_key(text: str) -> str:
    t = re.sub(r"\s+", " ", text.lower()).strip()
    return re.sub(r"\d+", "#", t)


def _in_margin(b: _Block, page_height: float, ratio: float = 0.12) -> bool:
    return b.y1 <= page_height * ratio or b.y0 >= page_height * (1 - ratio)


def _find_repeated_margin_text(page_blocks: List[List[_Block]], heights: List[float]) -> set:
    """
    Text that appears in the top or bottom margin of many pages is a running
    header or footer. Text seen on fewer pages is kept, so a real title that
    happens to sit near the top edge is never deleted.
    """
    n_pages = len(page_blocks)
    counts: Counter = Counter()
    for blocks, height in zip(page_blocks, heights):
        seen = set()
        for b in blocks:
            if _in_margin(b, height):
                key = _margin_key(b.text)
                if key and key not in seen:
                    seen.add(key)
                    counts[key] += 1
    min_pages = max(2, math.ceil(0.4 * n_pages))
    return {key for key, c in counts.items() if c >= min_pages}


def _is_noise_block(b: _Block, page_height: float, repeated: set) -> bool:
    if not _in_margin(b, page_height):
        return False
    text = b.text
    if _PAGE_NUMBER.match(text):
        return True
    return _margin_key(text) in repeated


def _body_font_size(page_blocks: List[List[_Block]]) -> float:
    weights: Counter = Counter()
    for blocks in page_blocks:
        for b in blocks:
            weights[round(b.size * 2) / 2] += b.chars
    return weights.most_common(1)[0][0] if weights else 10.0


def _is_heading(b: _Block, body_size: float) -> bool:
    text = b.text
    if len(text) < 3 or len(text) > 120 or len(b.lines) > 3:
        return False
    if re.fullmatch(r"[\d\W]+", text):
        return False
    larger = b.size >= body_size * 1.15
    boldish = b.bold and b.size >= body_size * 0.95 and len(text) <= 100 and not text.endswith((".", ",", ";"))
    numbered = bool(re.match(r"^(\d+(\.\d+)*\.?|[IVX]+\.|[A-Z]\.)\s+\S", text)) and (larger or b.bold)
    return (larger and not text.endswith((",", ";"))) or boldish or numbered


def _column_bands(narrow: List[_Block]) -> List[Tuple[float, float]]:
    """Groups narrow blocks into vertical bands (columns) by horizontal overlap."""
    if not narrow:
        return []
    items = sorted(narrow, key=lambda b: b.x0)
    bands: List[List[Any]] = []   # [x0, x1, block_count, total_height]
    for b in items:
        if bands and b.x0 < bands[-1][1] + 8:
            bands[-1][1] = max(bands[-1][1], b.x1)
            bands[-1][2] += 1
            bands[-1][3] += b.y1 - b.y0
        else:
            bands.append([b.x0, b.x1, 1, b.y1 - b.y0])
    kept = [(x0, x1) for x0, x1, count, height in bands if count >= 2 or height > 120]
    return kept


def _order_blocks(blocks: List[_Block], page_width: float) -> List[_Block]:
    """
    Returns blocks in reading order. On multi-column pages each column is read
    top to bottom before the next one; blocks that span the page (titles,
    abstracts, wide figures) split the page into zones read one after another.
    """
    if not blocks:
        return []
    wide_limit = 0.6 * page_width
    narrow = [b for b in blocks if b.width < wide_limit]
    bands = _column_bands(narrow)
    if len(bands) < 2:
        return sorted(blocks, key=lambda b: (b.y0, b.x0))

    def band_index(b: _Block) -> int:
        cx = (b.x0 + b.x1) / 2
        for i, (x0, x1) in enumerate(bands):
            if x0 - 2 <= cx <= x1 + 2:
                return i
        return min(range(len(bands)), key=lambda i: abs(cx - (bands[i][0] + bands[i][1]) / 2))

    ordered: List[_Block] = []
    buffer: List[_Block] = []

    def flush() -> None:
        buffer.sort(key=lambda b: (band_index(b), b.y0))
        ordered.extend(buffer)
        buffer.clear()

    for b in sorted(blocks, key=lambda b: (b.y0, b.x0)):
        if b.width >= wide_limit:
            flush()
            ordered.append(b)
        else:
            buffer.append(b)
    flush()
    return ordered


# ---------------------------------------------------------------------------
# PDF: tables and figures
# ---------------------------------------------------------------------------

def _clean_cell(cell: Any) -> str:
    return re.sub(r"\s+", " ", str(cell or "").replace("|", "\\|")).strip()


def _clean_rows(rows: List[List[Any]]) -> Tuple[List[List[str]], float]:
    """Cleans cell text, pads rows, drops empty rows and columns. Returns (rows, fill ratio)."""
    cleaned = []
    for r in rows or []:
        cells = [_clean_cell(c) for c in r]
        if any(cells):
            cleaned.append(cells)
    if len(cleaned) < 2:
        return [], 0.0
    ncols = max(len(r) for r in cleaned)
    if ncols < 2:
        return [], 0.0
    for r in cleaned:
        r.extend([""] * (ncols - len(r)))
    keep = [j for j in range(ncols) if any(r[j] for r in cleaned)]
    if len(keep) < 2:
        return [], 0.0
    cleaned = [[r[j] for j in keep] for r in cleaned]
    total = len(cleaned) * len(keep)
    fill = sum(1 for r in cleaned for c in r if c) / total
    if fill < 0.3:
        return [], fill
    return cleaned, fill


def _markdown_from_rows(rows: List[List[str]]) -> str:
    header, body = rows[0], rows[1:]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    lines.extend("| " + " | ".join(r) + " |" for r in body)
    return "\n".join(lines)


def _rows_to_markdown(rows: List[List[Any]]) -> Tuple[str, float]:
    """Turns extracted table rows into a Markdown table. Returns (markdown, fill ratio)."""
    cleaned, fill = _clean_rows(rows)
    return (_markdown_from_rows(cleaned) if cleaned else ""), fill


def _table_rows(page, tab) -> Tuple[List[List[Any]], int]:
    """
    Reads each table cell by re-extracting the text inside the cell rectangle,
    which keeps values like "0.81" intact. A cell that PyMuPDF reports as missing
    because it is part of a merged cell takes the value of the cell it belongs to
    (left neighbour for column spans, the cell above for row spans).
    Returns (rows, number of merged-cell positions filled).
    """
    merged = 0
    try:
        rows: List[List[Any]] = []
        for row in tab.rows:
            vals: List[Any] = []
            for j, bbox in enumerate(row.cells):
                if bbox is None:
                    merged += 1
                    if vals:
                        vals.append(vals[-1])
                    elif rows and j < len(rows[-1]):
                        vals.append(rows[-1][j])
                    else:
                        vals.append("")
                else:
                    vals.append(page.get_textbox(fitz.Rect(bbox)))
            rows.append(vals)
        if rows:
            return rows, merged
    except Exception:
        pass
    return tab.extract(), 0


_NUMERIC_CELL = re.compile(r"^[\s$€£%()+\-–.,:/\d]+$")


def _looks_like_borderless_table(rows: List[List[str]], fill: float) -> bool:
    """
    Text-aligned tables found by PyMuPDF's "text" strategy include many false positives
    (columns of prose, indented lists). A candidate is kept only when it behaves like a table:
    several rows, short cells, mostly filled, and numeric values or very short labels.
    """
    if len(rows) < 3 or len(rows[0]) < 2 or len(rows[0]) > 12 or fill < 0.65:
        return False
    cells = [c for r in rows for c in r if c]
    if not cells:
        return False
    lengths = [len(c) for c in cells]
    if max(lengths) > 80 or sum(lengths) / len(lengths) > 28:
        return False
    multi = sum(1 for r in rows if sum(1 for c in r if c) >= 2)
    if multi / len(rows) < 0.8:
        return False
    numeric = sum(1 for c in cells if _NUMERIC_CELL.match(c)) / len(cells)
    return numeric >= 0.25 or sum(lengths) / len(lengths) <= 14


def _extract_page_tables(page, allow_borderless: bool = True) -> List[Dict[str, Any]]:
    """
    Finds tables on a page with PyMuPDF find_tables(): ruled tables first (lines strategy),
    then borderless tables (text-alignment strategy) that pass a plausibility check.
    Each table keeps its rows as structured data and a Markdown rendering.
    """
    found: List[Dict[str, Any]] = []
    try:
        drawn = [fitz.Rect(d["rect"]) for d in page.get_drawings()]
    except Exception:
        drawn = []

    def add(tab, method: str, check) -> None:
        try:
            rows, merged = _table_rows(page, tab)
            cleaned, fill = _clean_rows(rows)
            rect = fitz.Rect(tab.bbox)
            if method == "pymupdf_table" and not any(not (d & rect).is_empty for d in drawn):
                # no ruling lines under this "ruled" table: it was found from text alignment alone
                method, check = "pymupdf_table_text", _looks_like_borderless_table
            if not cleaned or (check and not check(cleaned, fill)):
                return
            if method != "pymupdf_table" and any(_rect_overlap_ratio(rect, fitz.Rect(t["bbox"])) > 0.3 for t in found):
                return
            found.append({
                "bbox": tuple(rect), "rows": cleaned, "markdown": _markdown_from_rows(cleaned),
                "fill": fill, "method": method, "merged": merged,
            })
        except Exception:
            return

    try:
        for tab in getattr(page.find_tables(), "tables", None) or []:
            add(tab, "pymupdf_table", None)
    except Exception:
        pass
    if allow_borderless:
        try:
            for tab in getattr(page.find_tables(strategy="text"), "tables", None) or []:
                add(tab, "pymupdf_table_text", _looks_like_borderless_table)
        except Exception:
            pass
    return found


def _merge_cross_page_tables(page_tables: List[List[Dict[str, Any]]], page_blocks: List[List[_Block]], heights: List[float]) -> int:
    """
    Joins a table that continues on the next page into one table. A table continues when the
    previous page's last table ends near the bottom, the next page's first table starts near the
    top with the same number of columns, and no new "Table N" caption sits above it.
    The continuation is flagged with "merged_into" so it is not emitted twice.
    """
    merged_count = 0
    for i, tables in enumerate(page_tables):
        for t in tables:
            t.setdefault("pages", [i + 1])
    for i in range(1, len(page_tables)):
        if not page_tables[i] or not page_tables[i - 1]:
            continue
        prev = max(page_tables[i - 1], key=lambda t: t["bbox"][3])
        first = min(page_tables[i], key=lambda t: t["bbox"][1])
        root = prev.get("root", prev)
        if prev["bbox"][3] < 0.72 * heights[i - 1] or first["bbox"][1] > 0.28 * heights[i]:
            continue
        if len(root["rows"][0]) != len(first["rows"][0]):
            continue
        if any(_TABLE_CAPTION.match(b.text) and b.y1 <= first["bbox"][1] + 2 for b in page_blocks[i]):
            continue
        rows = first["rows"]
        if [c.lower() for c in rows[0]] == [c.lower() for c in root["rows"][0]]:
            rows = rows[1:]            # repeated header row
        root["rows"] = root["rows"] + rows
        root["markdown"] = _markdown_from_rows(root["rows"])
        root["pages"] = root["pages"] + [i + 1]
        first["merged_into"] = True
        first["root"] = root
        merged_count += 1
    return merged_count


_FIGURE_CAPTION = re.compile(
    r"^\s*((?:fig(?:ure)?|chart|diagram|plot|graph)\.?\s*[\dIVX]+[A-Za-z]?)\s*[.:\-–)]?\s*(.*)",
    re.IGNORECASE | re.DOTALL,
)
_TABLE_CAPTION = re.compile(r"^\s*(table\.?\s*[\dIVX]+[A-Za-z]?)\s*[.:\-–)]?\s*(.*)", re.IGNORECASE | re.DOTALL)


def _find_caption(rect, blocks: List[_Block], pattern) -> Optional[Tuple[str, str]]:
    """Finds a caption block just above or below a figure or table rectangle."""
    best = None
    best_gap = 1e9
    for b in blocks:
        text = b.text
        if not pattern.match(text):
            continue
        if b.x1 < rect.x0 or b.x0 > rect.x1:
            continue
        below = b.y0 - rect.y1
        above = rect.y0 - b.y1
        if 0 <= below <= 70:
            gap = below
        elif 0 <= above <= 70:
            gap = above
        else:
            continue
        if gap < best_gap:
            m = pattern.match(text)
            best, best_gap = (m.group(1).strip(), text), gap
    return best


def _rect_overlap_ratio(a, b) -> float:
    inter = a & b
    if inter.is_empty:
        return 0.0
    area = inter.width * inter.height
    smaller = min(a.width * a.height, b.width * b.height)
    return area / smaller if smaller > 0 else 0.0


def _figure_candidates(page, table_bboxes: List[Tuple[float, ...]]) -> List[Dict[str, Any]]:
    """Raster images and vector drawing clusters that look like figures or charts."""
    page_rect = page.rect
    page_area = page_rect.width * page_rect.height
    height = page_rect.height
    table_rects = [fitz.Rect(b) for b in table_bboxes]
    raw: List[Dict[str, Any]] = []

    try:
        for img in page.get_images(full=True):
            xref, pw, ph = img[0], img[2], img[3]
            if min(pw, ph) < MIN_FIGURE_PX:
                continue
            for r in page.get_image_rects(xref):
                raw.append({"rect": fitz.Rect(r), "xref": xref, "kind": "raster"})
    except Exception:
        pass

    if hasattr(page, "cluster_drawings"):
        try:
            for r in page.cluster_drawings():
                raw.append({"rect": fitz.Rect(r), "xref": None, "kind": "vector"})
        except Exception:
            pass

    accepted: List[Dict[str, Any]] = []
    for cand in sorted(raw, key=lambda c: c["rect"].width * c["rect"].height, reverse=True):
        r = cand["rect"]
        if r.width < 80 or r.height < 60:
            continue
        if r.width * r.height > 0.85 * page_area:
            continue
        if r.y1 <= height * 0.07 or r.y0 >= height * 0.95:
            continue
        if any(_rect_overlap_ratio(r, t) > 0.5 for t in table_rects):
            continue
        if any(_rect_overlap_ratio(r, a["rect"]) > 0.6 for a in accepted):
            continue
        accepted.append(cand)
    return accepted


def _render_clip(page, rect, max_side_px: int = 1600, dpi: int = 150) -> bytes:
    padded = fitz.Rect(rect.x0 - 4, rect.y0 - 4, rect.x1 + 4, rect.y1 + 4) & page.rect
    scale_dpi = min(dpi, max_side_px / max(padded.width, padded.height, 1) * 72)
    pix = page.get_pixmap(clip=padded, dpi=max(36, int(scale_dpi)))
    return pix.tobytes("png")


_FIGURE_PROMPT = """You are helping index a document for search. This image is a figure cropped from page {page} of "{filename}".{caption_hint}
If it is purely decorative (a logo, a portrait photo, a background or an icon), reply with exactly: NONE
Otherwise describe it in 3 to 6 sentences so a reader could find it by searching: the kind of figure (bar chart, line plot, flow diagram, architecture diagram, screenshot and so on), its title, axis labels or node labels, the key values, trends or relationships, and any text it contains.
Report only what is visible. Do not guess numbers that are not readable."""


def _describe_figure(png: bytes, page_no: int, filename: str, caption: Optional[str], api_key: str,
                     context: Optional[str] = None) -> Optional[str]:
    hint = f'\nThe nearby caption reads: "{caption[:300]}"' if caption else ""
    if context:
        hint += f'\nThe surrounding text says: "{context[:300]}"'
    prompt = _FIGURE_PROMPT.format(page=page_no, filename=filename, caption_hint=hint)
    part = types.Part.from_bytes(data=png, mime_type="image/png")
    reply = _generate_multimodal([part, prompt], api_key, VISION_MODEL).strip()
    if not reply or reply.upper().startswith("NONE"):
        return None
    return reply


def _figure_context(rect, blocks: List[_Block], label: Optional[str], caption_text: Optional[str]) -> Optional[str]:
    """Text that explains a figure: a sentence that cites it by label, else the paragraph just above it."""
    if label:
        num = re.search(r"[\dIVX]+[A-Za-z]?", label)
        if num:
            cite = re.compile(r"\b(?:fig(?:ure)?s?\.?)\s*" + re.escape(num.group(0)) + r"\b", re.IGNORECASE)
            for b in blocks:
                text = b.text
                if caption_text and text.startswith(caption_text[:30]):
                    continue
                m = cite.search(text)
                if m:
                    start = max(text.rfind(". ", 0, m.start()) + 2, 0)
                    end = text.find(". ", m.end())
                    return text[start: end + 1 if end != -1 else len(text)].strip()[:300]
    above = [
        b for b in blocks
        if b.y1 <= rect.y0 + 2 and b.x1 >= rect.x0 and b.x0 <= rect.x1 and len(b.text) > 40
        and not (caption_text and b.text.startswith(caption_text[:30]))
    ]
    if above:
        return max(above, key=lambda b: b.y1).text[:300]
    return None


_EQ_NUMBER = re.compile(r"\(\s*\d+(?:\.\d+)?\s*\)\s*$")


def _is_equation_block(b: _Block) -> bool:
    """A short block set in a math font, dense in math symbols, or an equation with a number like (3)."""
    text = b.text
    if b.rotated or len(text) > 240 or len(b.lines) > 5:
        return False
    if b.math_font_chars / b.chars >= 0.4 or b.math_chars / b.chars >= 0.12:
        return True
    return "=" in text and bool(_EQ_NUMBER.search(text)) and len(text) < 120


_EQUATION_PROMPT = (
    "This image shows a mathematical equation or expression cropped from a document. "
    "Reply with only its LaTeX source, without $ delimiters, code fences or commentary. "
    "If it is not a mathematical expression, reply with exactly: NONE"
)


def _equation_latex(png: bytes, api_key: str) -> Optional[str]:
    part = types.Part.from_bytes(data=png, mime_type="image/png")
    reply = _generate_multimodal([part, _EQUATION_PROMPT], api_key, VISION_MODEL).strip()
    reply = re.sub(r"^```(?:latex|tex)?\s*|\s*```$", "", reply).strip().strip("$").strip()
    if not reply or reply.upper().startswith("NONE"):
        return None
    return reply[:600]


def _equation_image_rects(page, figure_rects: List[Any]) -> List[Any]:
    """Small, wide raster images placed inside the text flow: likely equations stored as pictures."""
    out = []
    height = page.rect.height
    try:
        images = page.get_images(full=True)
    except Exception:
        return out
    for img in images:
        try:
            rects = page.get_image_rects(img[0])
        except Exception:
            continue
        if len(rects) != 1:
            continue
        r = fitz.Rect(rects[0])
        if not (15 <= r.height <= 90 and 30 <= r.width <= 480) or r.width / r.height < 1.2:
            continue
        if r.y1 <= height * 0.07 or r.y0 >= height * 0.95:
            continue
        if any(_rect_overlap_ratio(r, f) > 0.5 for f in figure_rects):
            continue
        out.append(r)
    return out


def _apply_equations(page, blocks: List[_Block], figure_rects: List[Any], api_key: Optional[str],
                     state: Dict[str, int], report: Dict[str, Any], page_no: int) -> Tuple[List[_Block], int]:
    """
    Replaces equation blocks (and inserts equation images) with explicit markers inside the text.
      [Equation] $$latex$$            converted by the vision model
      [Equation, uncertain] text      taken from the text layer; structure may be lost
      [Equation image, not read]      picture of an equation that could not be converted
    Returns (blocks, number of uncertain equations on this page).
    """
    out: List[_Block] = []
    uncertain = 0

    def convert(rect) -> Optional[str]:
        if not api_key or state["equations"] >= MAX_EQUATIONS_PER_DOC:
            return None
        state["equations"] += 1
        try:
            padded = fitz.Rect(rect.x0 - 4, rect.y0 - 4, rect.x1 + 4, rect.y1 + 4) & page.rect
            return _equation_latex(_render_clip(page, padded, dpi=200), api_key)
        except Exception as exc:
            _warn(report, f"Page {page_no}: an equation could not be converted to LaTeX ({exc}).")
            return None

    for b in blocks:
        if not _is_equation_block(b):
            out.append(b)
            continue
        report["equations_detected"] += 1
        latex = convert(fitz.Rect(b.bbox))
        if latex:
            text = f"[Equation] $${latex}$$"
            report["equations_latex"] += 1
        else:
            text = f"[Equation, uncertain] {b.text}"
            report["equations_uncertain"] += 1
            uncertain += 1
        out.append(_Block(b.x0, b.y0, b.x1, b.y1, [text], b.size, False, len(text)))

    for r in _equation_image_rects(page, figure_rects):
        latex = convert(r)
        if latex:
            report["equations_detected"] += 1
            report["equations_latex"] += 1
            text = f"[Equation] $${latex}$$"
        elif not api_key or state["equations"] >= MAX_EQUATIONS_PER_DOC:
            report["equations_detected"] += 1
            report["equations_unread"] += 1
            text = "[Equation image, not read]"
            uncertain += 1
        else:
            continue          # the model said it is not an equation
        body = max((b.size for b in blocks), default=10.0)
        out.append(_Block(r.x0, r.y0, r.x1, r.y1, [text], body, False, len(text)))
    return out, uncertain


# ---------------------------------------------------------------------------
# PDF: OCR for scanned or garbled pages
# ---------------------------------------------------------------------------

_TESS = {"checked": False, "ready": False, "langs": set()}


def _tesseract_ready() -> bool:
    if not _TESS["checked"]:
        _TESS["checked"] = True
        if pytesseract is not None and Image is not None:
            try:
                pytesseract.get_tesseract_version()
                _TESS["langs"] = set(pytesseract.get_languages(config=""))
                _TESS["ready"] = True
            except Exception:
                _TESS["ready"] = False
    return _TESS["ready"]


def _resolve_ocr_lang() -> str:
    wanted = [l for l in OCR_LANG.split("+") if l]
    usable = [l for l in wanted if l in _TESS["langs"]]
    return "+".join(usable) if usable else ("eng" if "eng" in _TESS["langs"] else OCR_LANG)


def _ocr_tesseract(png: bytes, info_out: Optional[Dict[str, Any]] = None) -> Tuple[str, float]:
    """Runs Tesseract on a preprocessed image and rebuilds paragraphs. Returns (text, mean word confidence 0..1)."""
    img, info = _preprocess_for_ocr(png)
    if info_out is not None:
        info_out.update(info)
    data = pytesseract.image_to_data(
        img, lang=_resolve_ocr_lang(), output_type=pytesseract.Output.DICT, timeout=120
    )
    paragraphs: Dict[Tuple[int, int], Dict[int, List[str]]] = {}
    confs: List[float] = []
    for i, word in enumerate(data["text"]):
        word = (word or "").strip()
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            continue
        if not word or conf < 0:
            continue
        confs.append(conf)
        key = (data["block_num"][i], data["par_num"][i])
        paragraphs.setdefault(key, {}).setdefault(data["line_num"][i], []).append(word)

    texts = []
    for lines in paragraphs.values():
        texts.append(_join_lines([" ".join(words) for _, words in sorted(lines.items())]))
    confidence = (sum(confs) / len(confs) / 100.0) if confs else 0.0
    return "\n\n".join(texts), confidence


def _estimate_skew(img) -> float:
    """
    Estimates the page skew in degrees (-8..8) with a projection-profile search: text lines are
    sharpest (highest variance of the row sums) when the page is level. Custom code, uses Pillow + numpy.
    """
    small = img.copy()
    small.thumbnail((900, 900))
    arr = np.asarray(small, dtype=np.uint8)
    ink = (arr < max(60, int(arr.mean() * 0.75))).astype(np.uint8) * 255
    if ink.sum() == 0:
        return 0.0
    base = Image.fromarray(ink)

    def score(angle: float) -> float:
        rotated = np.asarray(base.rotate(angle, resample=Image.BILINEAR), dtype=np.float32)
        return float(np.var(rotated.sum(axis=1)))

    coarse = max(np.arange(-8.0, 8.01, 1.0), key=score)
    fine = max(np.arange(coarse - 1.0, coarse + 1.01, 0.25), key=score)
    return float(fine)


def _ocr_render_dpi(page) -> int:
    """Renders at the native resolution of the scanned image (between 200 and 300 dpi)."""
    try:
        best = 0.0
        for img in page.get_images(full=True):
            for r in page.get_image_rects(img[0]):
                if r.width > 0:
                    best = max(best, img[2] / (r.width / 72.0))
        if best:
            return int(min(max(best, OCR_DPI), 300))
    except Exception:
        pass
    return OCR_DPI


def _preprocess_for_ocr(png: bytes) -> Tuple[Any, Dict[str, Any]]:
    """
    Prepares a page image for Tesseract: grayscale, orientation fix (90/180/270 degrees through
    Tesseract's OSD), small-angle deskew, and contrast stretch. Returns (PIL image, info).
    """
    from PIL import ImageOps
    img = Image.open(io.BytesIO(png)).convert("L")
    info: Dict[str, Any] = {"rotated": 0, "skew": 0.0}
    try:
        osd = pytesseract.image_to_osd(img, output_type=pytesseract.Output.DICT, timeout=60)
        turn = int(osd.get("rotate", 0))
        if turn in (90, 180, 270) and float(osd.get("orientation_conf", 0)) >= 2.0:
            img = img.rotate(-turn, expand=True, fillcolor=255)
            info["rotated"] = turn
    except Exception:
        pass                       # OSD needs enough text; skipping it is safe
    try:
        angle = _estimate_skew(img)
        if abs(angle) >= 0.3:
            img = img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=255)
            info["skew"] = round(angle, 2)
    except Exception:
        pass
    return ImageOps.autocontrast(img, cutoff=1), info


_OCR_PROMPT = (
    "Transcribe all text in this page image exactly as written, in natural reading order. "
    "Keep paragraph breaks and write any table as a Markdown table. Write mathematical expressions in LaTeX between $ signs. "
    "Do not summarize, translate or add commentary. "
    "If the page has no readable text, reply with exactly: NONE"
)


def _ocr_page(page, api_key: Optional[str], state: Dict[str, int], report: Dict[str, Any], page_no: int):
    """
    OCR one page. Returns (text, method, confidence) or None.
    Tesseract is used first; Gemini vision replaces it when Tesseract is missing
    or its confidence is low.
    """
    png = page.get_pixmap(dpi=_ocr_render_dpi(page)).tobytes("png")
    tess_result = None

    if _tesseract_ready():
        try:
            prep: Dict[str, Any] = {}
            text, conf = _ocr_tesseract(png, prep)
            if prep.get("rotated") or abs(prep.get("skew", 0.0)) >= 0.3:
                report["deskewed_pages"].append(page_no)
            if text.strip():
                tess_result = (text, "ocr_tesseract", round(conf, 2))
                if conf >= OCR_MIN_CONFIDENCE or not api_key:
                    return tess_result
        except Exception as exc:
            _warn(report, f"Tesseract failed on page {page_no}: {exc}")

    if api_key and state["gemini_ocr"] < MAX_GEMINI_OCR_PAGES:
        try:
            part = types.Part.from_bytes(data=png, mime_type="image/png")
            reply = _generate_multimodal([part, _OCR_PROMPT], api_key, VISION_MODEL).strip()
            state["gemini_ocr"] += 1
            if reply and not reply.upper().startswith("NONE"):
                return (clean_text(reply), "ocr_gemini", None)
        except Exception as exc:
            _warn(report, f"Gemini OCR failed on page {page_no}: {exc}")
    elif api_key:
        _warn(report, f"Gemini OCR limit of {MAX_GEMINI_OCR_PAGES} pages reached; later scanned pages were not read.")

    return tess_result


def _page_needs_ocr(page, text: str) -> bool:
    """A page needs OCR when its text layer is empty and images cover most of it, or the text is garbled."""
    chars = len(re.sub(r"\s", "", text))
    if chars >= OCR_MIN_CHARS:
        return is_garbled(text)
    try:
        images = page.get_images(full=True)
        if not images:
            return False
        covered = 0.0
        for img in images:
            for r in page.get_image_rects(img[0]):
                covered += r.width * r.height
        return covered >= 0.5 * page.rect.width * page.rect.height
    except Exception:
        return False


# ---------------------------------------------------------------------------
# PDF: main extractor
# ---------------------------------------------------------------------------

def _build_page_paragraphs(ordered: List[_Block], body_size: float) -> Tuple[List[str], List[str], bool]:
    """Returns (paragraphs, headings found, whether the first block is a heading)."""
    paragraphs: List[str] = []
    headings: List[str] = []
    first_is_heading = False
    for i, b in enumerate(ordered):
        if _is_heading(b, body_size):
            title = b.text
            headings.append(title)
            paragraphs.append(title)
            if i == 0:
                first_is_heading = True
        else:
            paragraphs.append(_join_lines(b.lines))
    return paragraphs, headings, first_is_heading


def _plan_figures(doc, page_tables: List[List[Dict[str, Any]]]) -> List[Tuple[int, Dict[str, Any]]]:
    """Collects figure candidates for the whole document and drops logos and repeats."""
    per_page: List[List[Dict[str, Any]]] = []
    xref_pages: Counter = Counter()
    for i, page in enumerate(doc):
        cands = _figure_candidates(page, [t["bbox"] for t in page_tables[i]])
        per_page.append(cands)
        for xref in {c["xref"] for c in cands if c["xref"] is not None}:
            xref_pages[xref] += 1

    planned: List[Tuple[int, Dict[str, Any]]] = []
    for i, cands in enumerate(per_page):
        for c in cands:
            if c["xref"] is not None and xref_pages[c["xref"]] >= 3:
                continue  # the same image on three or more pages is a logo or a banner
            planned.append((i, c))
    return planned


def extract_pdf_sections(
    file_bytes: bytes,
    filename: str,
    api_key: Optional[str] = None,
    options: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Extracts a PDF into sections. Returns (sections, report).
    Never needs an API key; the key only enables Gemini OCR fallback and figure descriptions.
    """
    opts = _merge_options(options)
    report = _new_report(filename, "pdf")
    _check_size(file_bytes, MAX_PDF_MB, filename, "PDF")
    if b"%PDF-" not in file_bytes[:1024]:
        raise ValueError(f"'{filename}' does not look like a valid PDF file.")

    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Failed to open PDF document '{filename}': {exc}")

    try:
        if doc.needs_pass:
            raise ValueError(f"PDF document '{filename}' is password protected.")
        sections = _extract_pdf_document(doc, filename, api_key, opts, report)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to process PDF document '{filename}': {exc}")
    finally:
        doc.close()

    if not sections:
        hint = ""
        if report.get("skipped_pages"):
            if not _merge_options(options)["enable_ocr"]:
                hint = " The pages look scanned and OCR is turned off in the extraction options."
            else:
                hint = " The pages look scanned; install Tesseract OCR or provide a Gemini API key to read them."
        raise ValueError(f"No extractable text found in PDF document '{filename}'.{hint}")
    return _finalize_sections(sections, report, file_bytes), report


def _union_bbox(rects) -> Optional[Tuple[float, float, float, float]]:
    rects = list(rects)
    if not rects:
        return None
    return (min(r[0] for r in rects), min(r[1] for r in rects), max(r[2] for r in rects), max(r[3] for r in rects))


def _extract_pdf_document(doc, filename: str, api_key: Optional[str], opts: Dict[str, Any], report: Dict[str, Any]):
    n_pages = len(doc)
    max_pages = opts.get("max_pdf_pages", MAX_PDF_PAGES)
    if n_pages > max_pages:
        raise ValueError(f"'{filename}' has {n_pages} pages; the limit is {max_pages}. Split the PDF into smaller files "
                         "(or raise max_pdf_pages if the machine can handle it).")
    report.update({
        "pages_total": n_pages, "pages_with_text": 0, "ocr_pages": [], "skipped_pages": [],
        "tables": 0, "borderless_tables": 0, "tables_merged_across_pages": 0, "merged_cells_filled": 0,
        "figures_described": 0, "figures_skipped": 0, "figure_duplicates_skipped": 0,
        "equations_detected": 0, "equations_latex": 0, "equations_uncertain": 0, "equations_unread": 0,
        "rotated_blocks_dropped": 0, "deskewed_pages": [],
    })

    # Pass 1: read every page once.
    page_blocks = [_read_blocks(p) for p in doc]
    page_tables = [
        _extract_page_tables(p, bool(opts["borderless_tables"])) if opts["extract_tables"] else []
        for p in doc
    ]
    heights = [p.rect.height for p in doc]
    report["tables_merged_across_pages"] = _merge_cross_page_tables(page_tables, page_blocks, heights)
    repeated = _find_repeated_margin_text(page_blocks, heights)
    body_size = _body_font_size(page_blocks)

    planned_figures: Dict[int, List[Dict[str, Any]]] = {}
    if opts["describe_images"]:
        for page_idx, cand in _plan_figures(doc, page_tables):
            planned_figures.setdefault(page_idx, []).append(cand)
        total_cands = sum(len(v) for v in planned_figures.values())
        if not api_key and total_cands:
            report["figures_skipped"] = total_cands
            _warn(report, f"{total_cands} figure(s) were not described because no Gemini API key was provided.")
            planned_figures = {}
        elif total_cands > MAX_FIGURES_PER_DOC:
            flat = [(i, c) for i, lst in planned_figures.items() for c in lst]
            flat.sort(key=lambda ic: ic[1]["rect"].width * ic[1]["rect"].height, reverse=True)
            kept = flat[:MAX_FIGURES_PER_DOC]
            report["figures_skipped"] = total_cands - len(kept)
            _warn(report, f"Only the {MAX_FIGURES_PER_DOC} largest of {total_cands} figures were described.")
            planned_figures = {}
            for i, c in kept:
                planned_figures.setdefault(i, []).append(c)

    sections: List[Dict[str, Any]] = []
    ocr_state = {"gemini_ocr": 0, "equations": 0}
    seen_figures: set = set()
    current_heading: Optional[str] = None
    ocr_unavailable_noted = False

    # Pass 2: build sections page by page.
    for i, page in enumerate(doc):
        page_no = i + 1
        table_rects = [fitz.Rect(t["bbox"]) for t in page_tables[i]]

        body_blocks = []
        rotated_blocks = []
        table_captions = set()          # captions move into their table section instead of repeating in the prose
        for t in page_tables[i]:
            cap = _find_caption(fitz.Rect(t["bbox"]), page_blocks[i], _TABLE_CAPTION)
            if cap:
                table_captions.add(cap[1])
        for b in page_blocks[i]:
            if _is_noise_block(b, heights[i], repeated) or b.text in table_captions:
                continue
            center = fitz.Point((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2)
            if any(r.contains(center) for r in table_rects):
                continue
            if b.rotated:
                rotated_blocks.append(b)
            else:
                body_blocks.append(b)

        # Rotated text: short pieces are margin stamps (arXiv ID, "DRAFT"), longer ones are kept after the body.
        kept_rotated = []
        for b in rotated_blocks:
            if len(b.text) < 120:
                report["rotated_blocks_dropped"] += 1
            else:
                kept_rotated.append(b)

        page_warnings: List[str] = []
        uncertain_eq = 0
        if opts["extract_equations"]:
            fig_rects = [c["rect"] for c in planned_figures.get(i, [])]
            body_blocks, uncertain_eq = _apply_equations(page, body_blocks, fig_rects, api_key, ocr_state, report, page_no)
        if uncertain_eq:
            page_warnings.append(
                f"{uncertain_eq} equation(s) on this page are uncertain: notation may be incomplete (fractions, scripts, symbols)."
            )

        ordered = _order_blocks(body_blocks, page.rect.width) + sorted(kept_rotated, key=lambda b: (b.x0, b.y0))
        paragraphs, headings, first_is_heading = _build_page_paragraphs(ordered, body_size)
        text = clean_text("\n\n".join(paragraphs))
        title_at_top = headings[0] if first_is_heading else current_heading
        layout = [
            {"bbox": tuple(round(v, 1) for v in b.bbox), "font_size": round(b.size, 1), "bold": b.bold,
             "heading": _is_heading(b, body_size), "rotated": b.rotated}
            for b in ordered
        ]

        if _page_needs_ocr(page, text):
            result = None
            if opts["enable_ocr"]:
                result = _ocr_page(page, api_key, ocr_state, report, page_no)
                if result is None and not _tesseract_ready() and not api_key and not ocr_unavailable_noted:
                    ocr_unavailable_noted = True
                    _warn(report, "Scanned pages found but no OCR engine is available. Install Tesseract and pytesseract, or provide a Gemini API key.")
            if result and result[0].strip():
                ocr_text, method, conf = result
                sections.append(make_section(
                    clean_text(ocr_text), filename, "pdf", page_no, content_type="text",
                    section_title=title_at_top, extraction_method=method, extraction_confidence=conf,
                    bbox=(0.0, 0.0, page.rect.width, page.rect.height),
                ))
                report["ocr_pages"].append(page_no)
                report["pages_with_text"] += 1
                if conf is not None and conf < LOW_CONFIDENCE:
                    _warn(report, f"Page {page_no}: low OCR confidence ({conf:.2f}).")
                if re.search(r"[∑∫√≤≥≈∂]|\\frac|\$\$", ocr_text) or sum(ch in _MATH_CHARS for ch in ocr_text) > 5:
                    _warn(report, f"Page {page_no}: OCR text may contain equations that were not converted reliably.")
            else:
                report["skipped_pages"].append(page_no)
                _warn(report, f"Page {page_no} could not be read (scanned or unreadable).")
            if headings:
                current_heading = headings[-1]
            continue   # tables and figures are already inside the OCR text

        if text:
            quality = round(text_quality(text), 2)
            sections.append(make_section(
                text, filename, "pdf", page_no, content_type="text",
                section_title=title_at_top, extraction_method="pymupdf", extraction_confidence=quality,
                bbox=_union_bbox(b.bbox for b in ordered), layout=layout, warnings=page_warnings,
            ))
            report["pages_with_text"] += 1
        elif not page_tables[i] and i not in planned_figures:
            report["skipped_pages"].append(page_no)
            _warn(report, f"Page {page_no} has no extractable content.")

        if headings:
            current_heading = headings[-1]

        for t in page_tables[i]:
            if t.get("merged_into"):
                continue          # already part of the table that started on an earlier page
            caption = _find_caption(fitz.Rect(t["bbox"]), page_blocks[i], _TABLE_CAPTION)
            table_text = _markdown_from_rows(t["rows"])
            label = None
            if caption:
                label = caption[0]
                table_text = f"{caption[1]}\n\n{table_text}"
            borderless = t["method"] == "pymupdf_table_text"
            tw: List[str] = []
            if borderless:
                tw.append("Borderless table found by text alignment; column boundaries may be imprecise.")
                report["borderless_tables"] += 1
            if t["merged"]:
                tw.append(f"{t['merged']} merged cell position(s) were filled with the merged cell's value.")
                report["merged_cells_filled"] += t["merged"]
            if len(t.get("pages", [])) > 1:
                tw.append(f"Table continues across pages {t['pages'][0]} to {t['pages'][-1]}.")
            confidence = round(t["fill"] * (0.8 if borderless else 1.0), 2)
            sections.append(make_section(
                table_text, filename, "pdf", page_no, content_type="table",
                section_title=title_at_top, extraction_method=t["method"],
                extraction_confidence=confidence, figure_label=label, bbox=t["bbox"], warnings=tw,
                table_data={"header": t["rows"][0], "rows": t["rows"][1:], "pages": t.get("pages", [page_no])},
            ))
            report["tables"] += 1

        for cand in planned_figures.get(i, []):
            caption = _find_caption(cand["rect"], page_blocks[i], _FIGURE_CAPTION)
            label = caption[0] if caption else None
            context = _figure_context(cand["rect"], page_blocks[i], label, caption[1] if caption else None)
            try:
                png = _render_clip(page, cand["rect"])
                digest = hashlib.md5(png).hexdigest()
                if digest in seen_figures:
                    report["figure_duplicates_skipped"] += 1
                    continue
                seen_figures.add(digest)
                description = _describe_figure(png, page_no, filename, caption[1] if caption else None, api_key, context)
            except Exception as exc:
                report["figures_skipped"] += 1
                _warn(report, f"Page {page_no}: figure could not be described ({exc}).")
                continue
            if not description:
                continue
            prefix = f"Figure on page {page_no}" + (f" ({label})" if label else "") + "."
            body = prefix + " " + description
            if caption:
                body += f"\nCaption: {caption[1]}"
            if context:
                body += f"\nSurrounding text: {context}"
            sections.append(make_section(
                body, filename, "pdf", page_no, content_type="image_description",
                section_title=title_at_top, extraction_method="gemini_vision",
                extraction_confidence=None, figure_label=label, bbox=tuple(cand["rect"]),
            ))
            report["figures_described"] += 1

    if report["equations_uncertain"] or report["equations_unread"]:
        _warn(report, (
            f"{report['equations_uncertain'] + report['equations_unread']} equation(s) are marked uncertain or unread. "
            + ("Provide a Gemini API key to convert them to LaTeX." if not api_key else "Check them against the original.")
        ))
    return sections


def extract_text_from_pdf(file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
    """
    Extracts text from PDF file bytes (kept for backward compatibility).
    Uses Tesseract OCR when it is installed; figure descriptions need an API key
    and are therefore off here. Use process_document_with_report for everything.
    """
    sections, _ = extract_pdf_sections(file_bytes, filename, api_key=None, options={"describe_images": False})
    return sections


# ---------------------------------------------------------------------------
# TXT
# ---------------------------------------------------------------------------

_BOMS = [
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
]


_AMBIGUOUS_SINGLE_BYTE = {
    "cp1250", "cp1252", "cp1254", "cp1257", "cp1258", "latin_1", "iso8859_1", "iso8859_2",
    "iso8859_4", "iso8859_9", "iso8859_10", "iso8859_13", "iso8859_15", "iso8859_16",
    "mac_roman", "mac_latin2", "cp437", "cp850", "cp852", "cp858",
}


def decode_text_bytes(file_bytes: bytes) -> Tuple[str, str]:
    """
    Decodes bytes to text and reports the encoding used.
    Order: byte-order mark, strict UTF-8, charset-normalizer, Windows-1252, Latin-1.
    """
    for bom, encoding in _BOMS:
        if file_bytes.startswith(bom):
            try:
                return file_bytes.decode(encoding), encoding
            except UnicodeDecodeError:
                break
    try:
        return file_bytes.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass
    if _detect_charset is not None:
        matches = _detect_charset(file_bytes)
        best = matches.best()
        if best is not None and best.encoding:
            name = best.encoding.lower().replace("-", "_")
            if name in ("mac_cyrillic", "koi8_r", "koi8_u", "iso8859_5", "cp866"):
                # Cyrillic single-byte encodings are confused with one another. Windows-1251 is by
                # far the most common in real files, so prefer it when it is an equally good fit.
                for m in matches:
                    if m.encoding and m.encoding.lower().replace("-", "_") == "cp1251" and m.chaos <= best.chaos + 0.02:
                        return str(m), "cp1251"
            if name not in _AMBIGUOUS_SINGLE_BYTE:
                return str(best), best.encoding          # multi-byte or non-Latin: reliable
            # Single-byte Latin encodings are hard to tell apart and the detector breaks ties
            # arbitrarily (French or German cp1252 text is often reported as cp1250). If cp1252
            # is an equally good candidate, use it. Otherwise trust a regional guess only when
            # there is enough text for it to be dependable.
            for m in matches:
                if m.encoding and m.encoding.lower().replace("-", "_") == "cp1252" and m.chaos <= best.chaos + 0.02:
                    return str(m), "cp1252"
            if len(file_bytes) >= 2000:
                return str(best), best.encoding
    try:
        return file_bytes.decode("cp1252"), "cp1252"
    except UnicodeDecodeError:
        return file_bytes.decode("latin-1"), "latin-1"


def normalize_unicode_text(text: str) -> str:
    """
    NFC-normalizes text, unifies line endings and removes invisible junk.
    Zero-width joiners are kept because Indic and Persian scripts depend on them.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    for junk in ("﻿", "​", "­"):
        text = text.replace(junk, "")
    return text


def _looks_binary(text: str) -> bool:
    if not text:
        return False
    controls = sum(1 for ch in text if unicodedata.category(ch) == "Cc" and ch not in "\n\t\f")
    return controls / len(text) > 0.02


def _iter_paragraphs(text: str):
    """Yields paragraphs one at a time by reading the text line by line."""
    buffer: List[str] = []
    for line in io.StringIO(text):
        line = line.rstrip("\n")
        if line.strip():
            buffer.append(line)
        elif buffer:
            yield "\n".join(buffer)
            buffer = []
    if buffer:
        yield "\n".join(buffer)


_NUMBERED_HEADING = re.compile(r"^\d+(\.\d+){0,3}[.)]?\s+[A-Zऀ-෿]")
_KEYWORD_HEADING = re.compile(r"^(chapter|section|unit|part|module|lecture|appendix)\s+[\dIVXivx]+\b", re.IGNORECASE)


def _paragraph_heading(par: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Returns (heading, remaining_body). A paragraph is a heading when it is a
    short single line that looks like one, or a line underlined with === or ---.
    """
    lines = par.split("\n")
    first = lines[0].strip()

    if len(lines) >= 2 and re.fullmatch(r"[=\-~]{3,}", lines[1].strip()) and 0 < len(first) <= 100:
        return first, "\n".join(lines[2:]).strip() or None
    if len(lines) >= 2 and first.startswith("#") and 0 < len(first.lstrip("#").strip()) <= 100:
        return first.lstrip("#").strip(), "\n".join(lines[1:]).strip() or None
    if len(lines) != 1 or not (3 <= len(first) <= 100):
        return None, par
    if first.startswith("#"):
        return first.lstrip("#").strip() or None, None
    if first.endswith((".", ",", ";", "?")):
        return None, par
    if _KEYWORD_HEADING.match(first):
        return first, None
    if _NUMBERED_HEADING.match(first) and len(first) <= 80:
        return first, None
    letters = [c for c in first if c.isalpha()]
    if len(letters) >= 3 and first.isupper() and len(first) <= 70:
        return first, None
    if first.endswith(":") and len(first) <= 40 and len(first.split()) <= 5:
        return first.rstrip(":").strip(), None
    return None, par


def _split_long_paragraph(par: str, limit: int) -> List[str]:
    """Pieces of at most `limit` characters, cut at sentence ends when possible, else at spaces, else hard."""
    pieces, rest = [], par
    while len(rest) > limit:
        window = rest[:limit]
        cut = max(window.rfind(". "), window.rfind("? "), window.rfind("! "), window.rfind("\n"))
        if cut >= limit // 2:
            cut += 1
        else:
            cut = window.rfind(" ")
            if cut < limit // 2:
                cut = limit
        pieces.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    if rest:
        pieces.append(rest)
    return [p for p in pieces if p]


def _split_txt_sections(text: str) -> List[Tuple[Optional[str], str]]:
    """Splits text into (title, body) sections at headings and at MAX_SECTION_CHARS."""
    sections: List[Tuple[Optional[str], str]] = []
    state: Dict[str, Any] = {"title": None, "buffer": [], "size": 0, "has_body": False}

    def flush() -> None:
        body = "\n\n".join(state["buffer"]).strip()
        if body:
            sections.append((state["title"], body))
        state["buffer"], state["size"], state["has_body"] = [], 0, False

    def add_body(par: str) -> None:
        if len(par) > MAX_SECTION_CHARS:
            # one paragraph longer than a section (text without blank lines): split it at sentence, then word,
            # boundaries so the section-size limit holds; the pieces stay under the current heading
            for piece in _split_long_paragraph(par, MAX_SECTION_CHARS):
                add_body(piece)
            return
        if state["size"] + len(par) > MAX_SECTION_CHARS and state["has_body"]:
            keep_title = state["title"]
            flush()
            state["title"] = keep_title   # a long section continues under the same title
        state["buffer"].append(par)
        state["size"] += len(par)
        state["has_body"] = True

    for par in _iter_paragraphs(text):
        heading, rest = _paragraph_heading(par)
        if heading is None:
            add_body(par)
            continue
        if state["has_body"]:
            flush()
            state["title"] = heading
        elif state["buffer"]:
            # consecutive headings with no text between them: keep both in the title
            state["title"] = f"{state['title']}: {heading}"
        else:
            state["title"] = heading
        state["buffer"].append(heading)   # keep the heading words inside the section text
        state["size"] += len(heading)
        if rest:
            add_body(rest)
    flush()
    return sections


def extract_txt_sections(
    file_bytes: bytes,
    filename: str,
    options: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Extracts a plain text file into sections. Returns (sections, report)."""
    report = _new_report(filename, "txt")
    _check_size(file_bytes, MAX_TXT_MB, filename, "TXT")
    if not file_bytes.strip():
        raise ValueError(f"TXT document '{filename}' is empty.")

    raw_text, encoding = decode_text_bytes(file_bytes)
    report["encoding"] = encoding
    if encoding not in ("utf-8", "utf-8-sig", "ascii"):
        _warn(report, f"Encoding detected as {encoding}; check that special characters look correct.")

    text = normalize_unicode_text(raw_text)
    if _looks_binary(text):
        raise ValueError(f"'{filename}' looks like a binary or corrupted file, not plain text.")
    if "�" in text:
        _warn(report, "Some characters could not be decoded and appear as replacement marks.")

    text = clean_text(text)
    if not text:
        raise ValueError(f"TXT document '{filename}' is empty.")

    parts = _split_txt_sections(text)
    sections = [
        make_section(
            body, filename, "txt", idx, content_type="text", section_title=title,
            extraction_method=f"text:{encoding}", extraction_confidence=round(text_quality(body), 2),
        )
        for idx, (title, body) in enumerate(parts, 1)
    ]
    sections = _finalize_sections(sections, report, file_bytes)
    report["sections"] = len(sections)
    report["characters"] = len(text)
    return sections, report


def extract_text_from_txt(file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
    """Extracts text from TXT file bytes (kept for backward compatibility)."""
    try:
        sections, _ = extract_txt_sections(file_bytes, filename)
        return sections
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to process TXT document '{filename}': {exc}")


# ---------------------------------------------------------------------------
# Audio: validation, preprocessing, segmentation
# ---------------------------------------------------------------------------

_AUDIO_MIME = {
    "mp3": "audio/mp3", "wav": "audio/wav", "m4a": "audio/m4a",
    "ogg": "audio/ogg", "flac": "audio/flac", "aac": "audio/aac",
}
AUDIO_EXTENSIONS = tuple(_AUDIO_MIME.keys())
# MIME types the Gemini API documents for audio input. M4A is not among them, so an M4A file must be converted
# (FFmpeg) to WAV before it is sent. The type is passed explicitly on upload: guessing it from the file extension
# gives platform-dependent answers (for example audio/x-wav).
GEMINI_AUDIO_MIME = {"wav": "audio/wav", "mp3": "audio/mp3", "aac": "audio/aac", "ogg": "audio/ogg", "flac": "audio/flac"}


def gemini_audio_mime(path: str) -> str:
    """The documented Gemini MIME type for an audio file path; ValueError for a format Gemini does not accept."""
    ext = path.lower().rsplit(".", 1)[-1] if "." in path else ""
    if ext not in GEMINI_AUDIO_MIME:
        raise ValueError(f"The Gemini API does not accept .{ext} audio directly; it must be converted to WAV first "
                         "(install FFmpeg so the app can convert it).")
    return GEMINI_AUDIO_MIME[ext]


def sniff_audio_format(data: bytes) -> Optional[str]:
    """Identifies the audio container from its first bytes instead of trusting the file extension."""
    h = data[:16]
    if h.startswith(b"ID3"):
        return "mp3"
    if h[:4] == b"RIFF" and h[8:12] == b"WAVE":
        return "wav"
    if h[:4] == b"fLaC":
        return "flac"
    if h[:4] == b"OggS":
        return "ogg"
    if h[4:8] == b"ftyp":
        return "m4a"
    if len(h) >= 2 and h[0] == 0xFF:
        if (h[1] & 0xF6) == 0xF0:
            return "aac"
        if (h[1] & 0xE0) == 0xE0 and ((h[1] >> 1) & 3) != 0:
            return "mp3"
    return None


def _have(tool: str) -> bool:
    return shutil.which(tool) is not None


_ENCODERS: Dict[str, bool] = {}


def _ffmpeg_has_encoder(name: str) -> bool:
    if name not in _ENCODERS:
        try:
            out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20).stdout
            _ENCODERS[name] = name in out
        except Exception:
            _ENCODERS[name] = False
    return _ENCODERS[name]


def _wav_header_duration(path: str) -> Optional[float]:
    """
    Duration of any WAV file (PCM, float, compressed) from its RIFF chunks: data size / byte rate. Exact for
    constant-rate WAV, which is every WAV codec the project accepts. None when the header is unusable.
    """
    try:
        with open(path, "rb") as fh:
            if fh.read(12)[8:12] != b"WAVE":
                return None
            byte_rate = None
            while True:
                head = fh.read(8)
                if len(head) < 8:
                    return None
                cid, size = head[:4], int.from_bytes(head[4:], "little")
                if cid == b"fmt ":
                    fmt_chunk = fh.read(size)
                    if len(fmt_chunk) < 12:
                        return None
                    byte_rate = int.from_bytes(fmt_chunk[8:12], "little")
                    if size % 2:
                        fh.read(1)
                elif cid == b"data":
                    if not byte_rate:
                        return None
                    file_left = os.path.getsize(path) - fh.tell()
                    return min(size, file_left) / float(byte_rate)       # a truncated file is measured as stored
                else:
                    fh.seek(size + (size % 2), 1)
    except (OSError, ValueError):
        return None


def _flac_duration(path: str) -> Optional[float]:
    """Duration of a FLAC file from its STREAMINFO block (total samples / sample rate); None when not recorded."""
    try:
        with open(path, "rb") as fh:
            if fh.read(4) != b"fLaC":
                return None
            header = fh.read(4)
            if len(header) < 4 or (header[0] & 0x7F) != 0:               # STREAMINFO must be the first block
                return None
            info = fh.read(34)
            if len(info) < 18:
                return None
            bits = int.from_bytes(info[10:18], "big")
            rate = bits >> 44
            total = bits & ((1 << 36) - 1)
            return total / float(rate) if rate and total else None
    except OSError:
        return None


def _audio_duration(path: str, fmt: str) -> Optional[float]:
    """
    Measured duration in seconds, or None when it cannot be determined reliably. WAV and FLAC are read from their
    headers; other formats need ffprobe. No estimate from file size is made: an estimate could be too short.
    """
    if fmt == "wav":
        try:
            with wave.open(path, "rb") as w:
                rate = w.getframerate()
                if rate:
                    return w.getnframes() / float(rate)
        except Exception:
            pass
        measured = _wav_header_duration(path)
        if measured:
            return measured
    if fmt == "flac":
        measured = _flac_duration(path)
        if measured:
            return measured
    if _have("ffprobe"):
        try:
            out = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", path],
                capture_output=True, text=True, timeout=60,
            ).stdout.strip()
            value = float(out)
            return value if value > 0 else None
        except Exception:
            return None
    return None


def _detect_silences(path: str, duration: float, noise_db: int = -35, min_len: float = 0.6) -> List[Tuple[float, float]]:
    """Silent stretches (start, end) in seconds, found with FFmpeg's silencedetect filter."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-nostats", "-i", path,
             "-af", f"silencedetect=noise={noise_db}dB:d={min_len}", "-f", "null", "-"],
            capture_output=True, text=True, timeout=900,
        )
    except Exception:
        return []
    starts = [float(x) for x in re.findall(r"silence_start:\s*(-?[\d.]+)", result.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([\d.]+)", result.stderr)]
    silences = []
    for i, s in enumerate(starts):
        e = ends[i] if i < len(ends) else duration
        silences.append((max(0.0, s), e))
    return silences


def _prepare_audio(src: str, out_dir: str, denoise: bool) -> Optional[Tuple[str, str]]:
    """
    Converts to mono 16 kHz, removes rumble below 80 Hz and evens out loudness.
    Optionally applies FFmpeg's FFT denoiser. Returns (path, format) or None on failure.
    """
    filters = ["highpass=f=80", "dynaudnorm=f=200:g=15"]
    if denoise:
        filters.insert(1, "afftdn=nf=-30")
    if _ffmpeg_has_encoder("libmp3lame"):
        fmt, codec = "mp3", ["-c:a", "libmp3lame", "-b:a", "48k"]
    else:
        fmt, codec = "flac", ["-c:a", "flac"]
    out = os.path.join(out_dir, f"prepared.{fmt}")
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", src, "-vn",
           "-ac", "1", "-ar", "16000", "-af", ",".join(filters), *codec, out]
    try:
        subprocess.run(cmd, capture_output=True, timeout=3600, check=True)
        return out, fmt
    except Exception:
        return None


def _plan_segments(duration: float, silences: List[Tuple[float, float]], target: float, window: float = 45.0) -> List[Tuple[float, float]]:
    """
    Splits a long recording into pieces of about `target` seconds, cutting in the
    middle of the silence nearest to each boundary so words are not cut in half.
    """
    if duration <= target * 1.25:
        return [(0.0, duration)]
    cuts: List[float] = []
    pos = 0.0
    while duration - pos > target * 1.25:
        goal = pos + target
        candidates = [(s + e) / 2 for s, e in silences if goal - window <= (s + e) / 2 <= goal + window]
        cut = min(candidates, key=lambda m: abs(m - goal)) if candidates else goal
        cuts.append(cut)
        pos = cut
    edges = [0.0] + cuts + [duration]
    return list(zip(edges[:-1], edges[1:]))


def _cut_segment(src: str, start: float, end: float, out: str) -> bool:
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
           "-i", src, "-c", "copy", out]
    try:
        subprocess.run(cmd, capture_output=True, timeout=600, check=True)
        return os.path.exists(out) and os.path.getsize(out) > 0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Audio: transcription and timestamp handling
# ---------------------------------------------------------------------------

_TIME = r"(?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?"
_TS_RE = re.compile(r"\[\s*(" + _TIME + r")\s*(?:[-–—]\s*(" + _TIME + r")\s*)?\]")
_SPEAKER_RE = re.compile(r"^\W{0,3}(Speaker\s*(?:\d+|[A-Z]))\W{0,3}\s*:\**\s*", re.IGNORECASE)


def _parse_clock(value: str) -> float:
    total = 0.0
    for part in value.split(":"):
        total = total * 60 + float(part)
    return total


def _fmt_clock(seconds: float, hours: bool) -> str:
    s = int(round(max(0.0, seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}" if hours else f"{h * 60 + m:02d}:{sec:02d}"


def _format_range(start: Optional[float], end: Optional[float]) -> str:
    if start is None:
        return "00:00 - End"
    hours = max(start, end or 0.0) >= 3600
    right = _fmt_clock(end, hours) if end is not None else "End"
    return f"{_fmt_clock(start, hours)} - {right}"


def _normalize_speaker(label: str) -> str:
    m = re.match(r"speaker\s*(\w+)", label, re.IGNORECASE)
    return f"Speaker {m.group(1).upper()}" if m else label.strip()


def parse_timestamped_transcript(
    transcript_text: str,
    filename: str,
    modality: str,
    offset_seconds: float = 0.0,
    clip_duration: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Parses "[MM:SS - MM:SS] Speaker 1: text" lines into sections.

    Timestamps are read relative to the clip, validated and repaired, then shifted
    by `offset_seconds` so segments of a long recording share one clock.
    Without any timestamps and without a known duration the section is labelled
    "00:00 - End"; with a known duration the times are estimated from text length
    and the confidence is lowered.
    """
    raw: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None

    def start_new(start, end, speaker):
        nonlocal cur
        if cur is not None and cur["lines"]:
            raw.append(cur)
        cur = {"start": start, "end": end, "speaker": speaker, "lines": []}

    for line in transcript_text.splitlines():
        s = line.strip()
        if not s:
            continue
        m = _TS_RE.search(s)
        if m:
            start = _parse_clock(m.group(1))
            end = _parse_clock(m.group(2)) if m.group(2) else None
            rest = (s[:m.start()] + " " + s[m.end():]).strip()
            speaker = None
            sm = _SPEAKER_RE.match(rest)
            if sm:
                speaker = _normalize_speaker(sm.group(1))
                rest = rest[sm.end():].strip()
            start_new(start, end, speaker)
            if rest:
                cur["lines"].append(rest)
            continue
        sm = _SPEAKER_RE.match(s)
        if sm:
            speaker = _normalize_speaker(sm.group(1))
            rest = s[sm.end():].strip()
            if cur is None:
                start_new(None, None, speaker)
            elif cur["speaker"] not in (None, speaker):
                start_new(cur["start"], cur["end"], speaker)
            elif cur["speaker"] is None:
                cur["speaker"] = speaker
            if rest:
                cur["lines"].append(rest)
            continue
        if cur is None:
            start_new(None, None, None)
        cur["lines"].append(s)
    if cur is not None and cur["lines"]:
        raw.append(cur)

    if not raw and transcript_text.strip():
        raw.append({"start": None, "end": None, "speaker": None, "lines": [transcript_text.strip()]})
    if not raw:
        return []

    for r in raw:
        r["text"] = clean_text("\n".join(r["lines"]))
    raw = [r for r in raw if r["text"]]
    if not raw:
        return []

    has_times = any(r["start"] is not None for r in raw)
    confidences = [1.0] * len(raw)
    notes: List[List[str]] = [[] for _ in raw]

    if not has_times:
        if clip_duration:
            total_chars = sum(len(r["text"]) for r in raw) or 1
            pos = 0.0
            for i, r in enumerate(raw):
                span = clip_duration * len(r["text"]) / total_chars
                r["start"], r["end"] = pos, pos + span
                pos += span
                confidences[i] = 0.3
                notes[i].append("timestamps estimated from text length")
        else:
            sections = []
            for idx, r in enumerate(raw, 1):
                sections.append(make_section(
                    r["text"], filename, modality, idx, timestamp="00:00 - End", content_type="transcript",
                    speaker_id=r["speaker"], extraction_method="gemini_transcription",
                    extraction_confidence=0.3, warnings=["no timestamps in transcript"],
                ))
            return sections
    else:
        # Fill missing starts and ends from neighbours.
        for i, r in enumerate(raw):
            if r["start"] is None:
                r["start"] = raw[i - 1]["end"] if i > 0 and raw[i - 1]["end"] is not None else 0.0
                confidences[i] = min(confidences[i], 0.5)
                notes[i].append("start time inferred")
        for i, r in enumerate(raw):
            if r["end"] is None:
                later = [x["start"] for x in raw[i + 1:] if x["start"] is not None and x["start"] > r["start"]]
                r["end"] = later[0] if later else (clip_duration if clip_duration else None)
                if r["end"] is not None:
                    confidences[i] = min(confidences[i], 0.8)
                    notes[i].append("end time inferred")

    # Validate and repair against the known clip length and ordering.
    prev_start = None
    for i, r in enumerate(raw):
        start, end = r["start"], r["end"]
        if clip_duration:
            if start > clip_duration + 2:
                start = max(0.0, min(start, clip_duration))
                confidences[i] = min(confidences[i], 0.4)
                notes[i].append("start was beyond the audio length")
            if end is not None and end > clip_duration + 2:
                end = clip_duration
                confidences[i] = min(confidences[i], 0.6)
                notes[i].append("end clamped to audio length")
        if end is not None and end <= start:
            nxt = [x["start"] for x in raw[i + 1:] if x["start"] is not None and x["start"] > start]
            end = nxt[0] if nxt else (clip_duration if clip_duration and clip_duration > start else start)
            confidences[i] = min(confidences[i], 0.6)
            notes[i].append("end time was not after start")
        if prev_start is not None and start < prev_start - 2:
            confidences[i] = min(confidences[i], 0.4)
            notes[i].append("timestamp went backwards")
        prev_start = start
        r["start"], r["end"] = start, end

    sections = []
    for idx, r in enumerate(raw, 1):
        abs_start = r["start"] + offset_seconds
        abs_end = (r["end"] + offset_seconds) if r["end"] is not None else None
        sections.append(make_section(
            r["text"], filename, modality, idx,
            timestamp=_format_range(abs_start, abs_end), content_type="transcript",
            speaker_id=r["speaker"], start_time=round(abs_start, 2),
            end_time=round(abs_end, 2) if abs_end is not None else None,
            extraction_method="gemini_transcription", extraction_confidence=round(confidences[idx - 1], 2),
            warnings=notes[idx - 1],
        ))
    return sections


def _build_transcription_prompt(label_speakers: bool, segment_idx: int, total_segments: int, previous_tail: str,
                                glossary: Optional[List[str]] = None) -> str:
    parts = [
        "Transcribe the speech in this audio accurately and completely, in the language that is spoken. "
        "Do not translate, summarize or add commentary.",
        "Split the transcript into sections of roughly 15 to 60 seconds. Start every section on a new line with a "
        "timestamp range in the form [MM:SS - MM:SS], measured from the start of this audio clip. "
        "Use [HH:MM:SS - HH:MM:SS] only if the clip is longer than one hour. "
        "Timestamps must increase and must not go past the end of the clip.",
        "Write [inaudible] where speech cannot be understood instead of guessing. Ignore music and background noise.",
        "Transcribe only what is actually said. Never add words, never complete unfinished sentences and never repeat "
        "a phrase that was not repeated. Keep technical terms, acronyms, code identifiers and numbers exactly as spoken; "
        "do not replace an unusual term with a more common word.",
    ]
    if glossary:
        parts.append("These domain terms may occur. When you hear them, spell them exactly like this: " + ", ".join(glossary) + ".")
    if label_speakers:
        parts.append(
            "If more than one person speaks, begin each section with a label such as 'Speaker 1:' or 'Speaker 2:' "
            "and keep the same label for the same voice. If only one person speaks, do not add labels."
        )
    if total_segments > 1:
        parts.append(f"This clip is part {segment_idx + 1} of {total_segments} of one recording; its timestamps start at 00:00.")
        if previous_tail and label_speakers:
            parts.append(f"The previous part ended with: \"{previous_tail}\". Keep speaker labels consistent with it.")
    return "\n\n".join(parts)


def _generate_multimodal(contents: list, api_key: str, model_name: str) -> str:
    """
    Calls Gemini with mixed content (image or uploaded audio plus a prompt).
    Kept inside the extraction module. Uses the shared client and error policy: recoverable errors
    are retried with backoff, and other models are tried only for errors another model can fix.
    """
    client = get_client(api_key, 180.0)
    candidates = [model_name] + [m for m in [DEFAULT_LLM_MODEL] + LLM_FALLBACK_MODELS if m != model_name]
    candidates = list(dict.fromkeys(candidates))

    def call(model: str) -> str:
        response = client.models.generate_content(model=model, contents=contents)
        text = getattr(response, "text", None)
        if text and text.strip():
            return text
        raise ValueError(f"Model {model} returned an empty response.")

    text, _ = run_with_model_fallback(candidates, call, label="multimodal extraction")
    return text


def _gemini_transcribe_file(path: str, prompt: str, api_key: str) -> str:
    """
    Uploads one audio file to Gemini and returns the raw transcript text.
    After the upload, waits (up to about two minutes) for the file to become ACTIVE. If it never
    does, a timeout error is raised instead of generating from a file that is not ready.
    """
    client = get_client(api_key, 300.0)
    uploaded = client.files.upload(file=path, config={"mime_type": gemini_audio_mime(path)})
    try:
        state = getattr(getattr(uploaded, "state", None), "name", None)
        waited = 0.0
        while state not in (None, "ACTIVE"):
            if state == "FAILED":
                raise ValueError("Audio upload failed during processing.")
            if waited >= 120:
                raise GeminiError(_KIND_TIMEOUT, f"Timed out waiting for the uploaded audio to be processed (last state: {state}).")
            time.sleep(2)
            waited += 2
            uploaded = client.files.get(name=uploaded.name)
            state = getattr(getattr(uploaded, "state", None), "name", None)
        return _generate_multimodal([uploaded, prompt], api_key, TRANSCRIBE_MODEL)
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass


def _parse_glossary(value: Any) -> List[str]:
    if not value:
        return []
    items = value.replace("\n", ",").split(",") if isinstance(value, str) else list(value)
    cleaned = [re.sub(r"\s+", " ", str(x)).strip() for x in items]
    return [x for x in dict.fromkeys(cleaned) if x][:60]


def _transcribe_with_retry(path: str, prompt: str, api_key: str, attempts: int = 3) -> str:
    """
    Transcribes one segment. Overload, rate-limit and timeout errors are retried with bounded
    exponential backoff; invalid keys, exhausted quota, bad audio and other errors are raised at once.
    """
    return call_with_retry(
        lambda: _gemini_transcribe_file(path, prompt, api_key),
        max_attempts=attempts, base_delay=2.0, max_delay=30.0, label="audio transcription",
    )


_REPEAT_LOOP = re.compile(r"(.{12,}?)(?:\s*\1){3,}", re.DOTALL)


def _collapse_repetition_loops(sections: List[Dict[str, Any]], report: Dict[str, Any]) -> None:
    """Speech models sometimes loop on one phrase. A phrase repeated four or more times in a row is cut to one."""
    for sec in sections:
        new_text, n = _REPEAT_LOOP.subn(r"\1", sec["text"])
        if n:
            sec["text"] = new_text.strip()
            sec["warnings"].append("A repeated phrase (possible model loop) was collapsed.")
            sec["extraction_confidence"] = min(sec["extraction_confidence"] or 1.0, 0.5)
            _warn(report, "A repeated phrase in the transcript looked like a model loop and was collapsed.")


def transcribe_audio(
    file_bytes: bytes,
    filename: str,
    api_key: str,
    options: Optional[Dict[str, Any]] = None,
    report: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Validates, preprocesses, splits and transcribes an audio file.
    Returns timestamped, speaker-labelled sections shifted to one global clock.
    """
    opts = _merge_options(options)
    if report is None:
        report = _new_report(filename, "audio")
    if not api_key:
        raise ValueError("Gemini API key is required for audio transcription.")

    _check_size(file_bytes, MAX_AUDIO_MB, filename, "Audio")
    if len(file_bytes) < MIN_AUDIO_BYTES:
        raise ValueError(f"Audio file '{filename}' is too small to contain speech.")

    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    sniffed = sniff_audio_format(file_bytes)
    fmt = sniffed or ext
    if sniffed is None:
        _warn(report, "The file header was not recognised as audio; trying it anyway.")
    elif ext in AUDIO_EXTENSIONS and sniffed != ext:
        _warn(report, f"File extension is .{ext} but the content looks like {sniffed.upper()}; using the content type.")
    if fmt not in _AUDIO_MIME:
        raise ValueError(f"Unsupported or unrecognised audio format for '{filename}'.")

    with tempfile.TemporaryDirectory() as work_dir:
        src = os.path.join(work_dir, f"input.{fmt}")
        with open(src, "wb") as f:
            f.write(file_bytes)

        duration = _audio_duration(src, fmt)
        if duration is not None and (not math.isfinite(duration) or duration <= 0):
            raise ValueError(f"Audio file '{filename}' contains no audio (its measured duration is {duration} seconds).")
        if duration is None:
            if sniffed is None:
                raise ValueError(f"Audio file '{filename}' could not be read; it may be corrupted.")
            # Without a measured duration neither the length limit nor the splitting can be guaranteed.
            raise ValueError(
                f"The duration of '{filename}' ({fmt.upper()}) could not be measured, so the {MAX_AUDIO_MINUTES}-minute "
                "limit and the segment splitting cannot be enforced. Install FFmpeg (it provides ffprobe), or upload "
                "the recording as WAV or FLAC, whose duration is read from the file header.")
        else:
            report["duration_seconds"] = round(duration, 1)
            if duration > MAX_AUDIO_MINUTES * 60:
                raise ValueError(f"Audio file '{filename}' is {duration / 60:.0f} minutes long; the limit is {MAX_AUDIO_MINUTES} minutes.")

        work_path, work_fmt = src, fmt
        silences: List[Tuple[float, float]] = []
        if _have("ffmpeg"):
            prepared = _prepare_audio(src, work_dir, bool(opts["denoise_audio"]))
            if prepared:
                work_path, work_fmt = prepared
                prepared_duration = _audio_duration(work_path, work_fmt)
                if prepared_duration is None:
                    raise ValueError(f"The converted audio of '{filename}' could not be measured, so the duration limit "
                                     "and segment splitting cannot be enforced; the conversion probably failed.")
                if not math.isfinite(prepared_duration) or prepared_duration <= 0:
                    raise ValueError(f"Audio file '{filename}' contains no audio after conversion.")
                if prepared_duration:
                    # the converted WAV gives an exact measurement: enforce the limit again and record it
                    duration = prepared_duration
                    report["duration_seconds"] = round(duration, 1)
                    if duration > MAX_AUDIO_MINUTES * 60:
                        raise ValueError(f"Audio file '{filename}' is {duration / 60:.0f} minutes long after conversion; "
                                         f"the limit is {MAX_AUDIO_MINUTES} minutes.")
            else:
                _warn(report, "Audio preprocessing failed; the original file was used.")
            if duration:
                silences = _detect_silences(src, duration)   # measured on the original, before loudness normalisation
                silent = sum(e - s for s, e in silences)
                speech_ratio = 1.0 - min(1.0, silent / duration)
                report["speech_ratio"] = round(speech_ratio, 2)
                if speech_ratio < 0.05:
                    raise ValueError(f"No speech detected in '{filename}' (the audio is almost entirely silent).")
                if speech_ratio < 0.2:
                    _warn(report, f"Only {speech_ratio:.0%} of the audio contains sound; transcription may be sparse.")
        else:
            _warn(report, "FFmpeg is not installed, so audio preprocessing, silence detection and splitting were skipped.")

        if work_fmt not in GEMINI_AUDIO_MIME:
            raise ValueError(f"'{filename}' is {work_fmt.upper()} audio, which Gemini does not accept directly, and it "
                             "could not be converted to WAV. Install FFmpeg, or upload WAV, MP3, AAC, OGG or FLAC.")

        target = float(opts["segment_seconds"])
        if duration and _have("ffmpeg"):
            plan = _plan_segments(duration, silences, target)
        else:
            plan = [(0.0, duration)] if duration else [(0.0, None)]
            if duration and duration > target * 1.25:
                _warn(report, "Long recording sent as one piece because FFmpeg is not available to split it.")

        report["segments"] = len(plan)
        glossary = _parse_glossary(opts.get("glossary"))
        failed: List[Dict[str, Any]] = []
        report["failed_segments"] = failed
        all_sections: List[Dict[str, Any]] = []
        previous_tail = ""
        for idx, (seg_start, seg_end) in enumerate(plan):
            seg_path = work_path
            clip_len = (seg_end - seg_start) if seg_end is not None else None
            if len(plan) > 1:
                seg_path = os.path.join(work_dir, f"segment_{idx}.{work_fmt}")
                if not _cut_segment(work_path, seg_start, seg_end, seg_path):
                    raise ValueError(f"Could not split '{filename}' into segments.")
            prompt = _build_transcription_prompt(
                bool(opts["label_speakers"]), idx, len(plan), previous_tail, glossary
            )
            span = f"{_fmt_clock(seg_start, False)} - {_fmt_clock(seg_end, False)}" if seg_end is not None else "whole file"
            try:
                transcript = _transcribe_with_retry(seg_path, prompt, api_key)
            except Exception as exc:
                if len(plan) == 1:
                    raise
                failed.append({"segment": idx + 1, "start": seg_start, "end": seg_end, "error": str(exc)})
                _warn(report, f"Segment {idx + 1} of {len(plan)} ({span}) failed and is missing from the transcript: {exc}")
                continue
            transcript = (transcript or "").strip()
            if not transcript:
                failed.append({"segment": idx + 1, "start": seg_start, "end": seg_end, "error": "no text returned"})
                _warn(report, f"Segment {idx + 1} of {len(plan)} ({span}) returned no text.")
                continue
            sections = parse_timestamped_transcript(
                transcript, filename, "audio", offset_seconds=seg_start, clip_duration=clip_len
            )
            all_sections.extend(sections)
            previous_tail = sections[-1]["text"][-160:] if sections else ""

    if not all_sections:
        raise ValueError(f"No transcription output received for audio file '{filename}'.")

    _collapse_repetition_loops(all_sections, report)
    if failed:
        report["incomplete"] = True
        _warn(report, f"The transcript is incomplete: {len(failed)} of {report['segments']} segment(s) could not be transcribed.")
    all_sections = _finalize_sections(all_sections, report, file_bytes)
    for idx, sec in enumerate(all_sections, 1):
        sec["page_number"] = idx
    if any(s["speaker_id"] for s in all_sections):
        report["speakers"] = sorted({s["speaker_id"] for s in all_sections if s["speaker_id"]})
        if report.get("segments", 1) > 1:
            _warn(report, "Speaker labels were assigned per segment and may not match across segments.")
    low = sum(1 for s in all_sections if (s["extraction_confidence"] or 1.0) < LOW_CONFIDENCE)
    if low:
        _warn(report, f"{low} transcript section(s) have uncertain timestamps.")
    return all_sections


# ---------------------------------------------------------------------------
# Common entry points and quality checks
# ---------------------------------------------------------------------------

def assess_extraction_quality(sections: List[Dict[str, Any]], report: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Summarises extraction quality for one file: content types, methods, low-confidence
    sections and warnings. Run it before chunking so problems are visible early.
    """
    report = dict(report) if report else {"warnings": []}
    report["warnings"] = list(report.get("warnings", []))
    total_chars = sum(len(s["text"]) for s in sections)
    report["section_count"] = len(sections)
    report["total_characters"] = total_chars
    report["content_types"] = dict(Counter(s.get("content_type", "text") for s in sections))
    report["methods"] = dict(Counter(s.get("extraction_method", "") for s in sections))

    low = [
        s for s in sections
        if s.get("extraction_confidence") is not None and s["extraction_confidence"] < LOW_CONFIDENCE
    ]
    report["low_confidence_sections"] = len(low)
    if not sections:
        _warn(report, "Nothing was extracted.")
    elif total_chars < 200:
        _warn(report, f"Very little text was extracted ({total_chars} characters).")
    if low and sections and len(low) / len(sections) > 0.3:
        _warn(report, f"{len(low)} of {len(sections)} sections have low extraction confidence.")
    return report


def process_document_with_report(
    file_bytes: bytes,
    filename: str,
    api_key: Optional[str] = None,
    options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Router for PDF, TXT and Audio that returns {"sections": [...], "report": {...}}.

    options (all optional): enable_ocr, extract_tables, describe_images,
    denoise_audio, label_speakers, segment_seconds.
    """
    if not file_bytes:
        raise ValueError(f"Uploaded file '{filename}' is empty.")

    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""

    if ext == "pdf":
        sections, report = extract_pdf_sections(file_bytes, filename, api_key, options)
    elif ext == "txt":
        sections, report = extract_txt_sections(file_bytes, filename, options)
    elif ext in AUDIO_EXTENSIONS:
        report = _new_report(filename, "audio")
        sections = transcribe_audio(file_bytes, filename, api_key, options, report)
    else:
        raise ValueError(
            f"Unsupported file format '.{ext}'. Supported formats: PDF, TXT, Audio (MP3, WAV, M4A, OGG, FLAC, AAC)."
        )
    return {"sections": sections, "report": assess_extraction_quality(sections, report)}


def process_uploaded_document(file_bytes: bytes, filename: str, api_key: str = None) -> List[Dict[str, Any]]:
    """
    Unified router that returns only the sections (kept for backward compatibility).
    Supports PDF, TXT, and Audio (MP3, WAV, M4A, OGG, FLAC, AAC).
    """
    return process_document_with_report(file_bytes, filename, api_key)["sections"]
