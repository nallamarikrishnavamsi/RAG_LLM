"""
services/summary_service.py

Structured study summaries for documents of any length.

Short documents are summarised in one call. When the text does not fit the character budget the document is
split into consecutive sections, each section is condensed into notes, and the final summary is written from
those notes (map-reduce), so the whole document contributes rather than a sample. Section calls are capped by
max_section_calls; if the cap is hit, evenly spaced sections are used and the summary says it is partial.

prepare_context_for_summary() builds a SINGLE bounded text (used by topic and quiz generation); it never
exceeds max_chars and samples evenly across the document in order when the text is too long.
"""

import logging
from typing import Any, Dict, List, Optional

from utils.config import DEFAULT_LLM_MODEL
from services.llm_service import generate_text
from utils.validation import strict_int

logger = logging.getLogger("rag.summary")

DEFAULT_MAX_CHARS = 24000
MIN_CONTEXT_CHARS = 500     # below this the sampling note alone would not fit and no useful summary is possible


def _label(chunk: Dict[str, Any]) -> str:
    source = chunk.get("source")
    page = chunk.get("page_number", 1)
    return f"[{source}, section {page}]" if source else f"[Section/Page {page}]"


def _format(chunk: Dict[str, Any], text: Optional[str] = None) -> str:
    return f"{_label(chunk)} {chunk['text'] if text is None else text}"


def prepare_context_for_summary(chunks: List[Dict[str, Any]], max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """
    Returns document text of at most max_chars characters. If everything fits it is returned whole; otherwise
    evenly spaced chunks are taken (in document order) until the budget is used, and a note says that the
    text is a sample.
    """
    strict_int("max_chars", max_chars, MIN_CONTEXT_CHARS)
    blocks = [_format(c) for c in chunks if c.get("text", "").strip()]
    if sum(len(b) for b in blocks) + 2 * max(len(blocks) - 1, 0) <= max_chars:
        return "\n\n".join(blocks)

    note = "[Note: the document is long; the text below is an evenly spaced sample of its sections.]"
    budget = max_chars - len(note) - 2
    mean_len = sum(len(b) for b in blocks) / len(blocks)
    wanted = max(1, int(budget // (mean_len + 2)))
    step = len(blocks) / wanted
    picked, used = [], 0
    for i in range(wanted):
        block = blocks[int(i * step)]
        if used + len(block) + 2 > budget:
            if not picked:
                block = block[:budget]
            else:
                continue
        picked.append(block)
        used += len(block) + 2
    return note + "\n\n" + "\n\n".join(picked)


def split_into_sections(chunks: List[Dict[str, Any]], max_chars: int) -> List[str]:
    """Groups consecutive chunks into sections of at most max_chars (a longer single chunk is cut)."""
    sections, current, size = [], [], 0
    for chunk in chunks:
        if not chunk.get("text", "").strip():
            continue
        block = _format(chunk)[:max_chars]
        if current and size + len(block) + 2 > max_chars:
            sections.append("\n\n".join(current))
            current, size = [], 0
        current.append(block)
        size += len(block) + 2
    if current:
        sections.append("\n\n".join(current))
    return sections


_SUMMARY_PROMPT = """You are an expert AI Learning Assistant.

Analyze the study material below and write a well-structured summary using exactly these Markdown sections:

### Concise Overview
A high-level summary of what the material covers.

### Main Concepts
The primary theoretical or practical concepts, explained.

### Important Points
Bullet list of specific rules, facts, definitions or methods.

### Key Takeaways
Points a student must remember for exams or practical use.

Use only the material. {extra}
---
{label}
{text}
"""


def generate_document_summary(
    chunks: List[Dict[str, Any]],
    api_key: str,
    llm_model: str = DEFAULT_LLM_MODEL,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_section_calls: int = 6,
    return_info: bool = False,
):
    """
    Generates the structured summary. With return_info=True returns (summary, info) where info reports
    'mode' ('single' or 'hierarchical'), 'sections', 'sections_used', 'partial' and 'llm_calls'.
    """
    strict_int("max_chars", max_chars, MIN_CONTEXT_CHARS)
    strict_int("max_section_calls", max_section_calls, 1)
    if not chunks or not any(c.get("text", "").strip() for c in chunks):
        raise ValueError("No document content available for summarization.")

    sections = split_into_sections(chunks, max_chars)
    info: Dict[str, Any] = {"mode": "single", "sections": len(sections), "sections_used": len(sections),
                            "partial": False, "llm_calls": 1}

    if len(sections) == 1:
        prompt = _SUMMARY_PROMPT.format(extra="", label="DOCUMENT CONTENT:", text=sections[0])
        summary = generate_text(prompt=prompt, api_key=api_key, model_name=llm_model)
        return (summary, info) if return_info else summary

    selected = sections
    if len(sections) > max_section_calls:
        step = len(sections) / max_section_calls
        selected = [sections[int(i * step)] for i in range(max_section_calls)]
        info["partial"] = True
    notes = []
    for i, section in enumerate(selected, 1):
        prompt = (f"Condense this part ({i} of {len(selected)}) of a study document into dense notes: key concepts, "
                  f"definitions, facts, methods and results. Use only the text. Plain bullet points.\n\n{section}")
        notes.append(f"Part {i}:\n" + generate_text(prompt=prompt, api_key=api_key, model_name=llm_model))
    extra = ("The notes cover only a spread of the document's parts, so begin the overview by saying the summary is partial."
             if info["partial"] else "The text is a set of notes covering the whole document in order.")
    final = _SUMMARY_PROMPT.format(extra=extra, label="NOTES:", text="\n\n".join(notes)[:max_chars])
    summary = generate_text(prompt=final, api_key=api_key, model_name=llm_model)
    info.update({"mode": "hierarchical", "sections_used": len(selected), "llm_calls": len(selected) + 1})
    return (summary, info) if return_info else summary
