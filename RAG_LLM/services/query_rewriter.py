"""
services/query_rewriter.py

LLM-based query reformulation for conversation-aware RAG: a follow-up such as "What are its limitations?"
is rewritten into a standalone search query using the recent chat history.

This is NOT deterministic preprocessing: it is a model call (with a low thinking level, using the model's default
sampling, which Gemini 3 models are tuned for), so the same question can be rewritten slightly differently. Because a model can change an entity, add an unsupported concept or drop a constraint, every
rewrite is validated against the original question and the original is used whenever the rewrite is rejected
or the call fails. rewrite_query_with_status() reports which of these happened.
"""

import logging
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from services.llm_service import generate_text
from utils.config import DEFAULT_LLM_MODEL, LIGHT_THINKING_LEVEL, LLM_DETERMINISTIC_TEMPERATURE

logger = logging.getLogger("rag.rewriter")

MAX_REWRITE_CHARS = 400
# Words a rewrite is expected to replace; they are ignored when checking that the original meaning survives
_REFERENCE_WORDS = {
    "it", "its", "this", "that", "these", "those", "they", "them", "their", "he", "she", "him", "her",
    "one", "ones", "there", "such", "above", "former", "latter", "same",
}
_FILLER_WORDS = {
    "a", "an", "the", "in", "on", "of", "to", "for", "is", "are", "was", "were", "be", "do", "does", "did",
    "and", "or", "but", "what", "which", "who", "how", "why", "can", "could", "would", "should", "with",
    "as", "by", "at", "me", "you", "i", "tell", "explain", "more", "about", "please", "give", "show",
}


def _is_word_char(ch: str) -> bool:
    # letters, digits and combining marks of ANY script (Devanagari vowel signs, for example, are marks, which
    # str.isalnum() does not accept), so Hindi, Telugu or Bengali words stay whole
    return unicodedata.category(ch)[0] in "LNM"


def _tokens(text: str) -> List[str]:
    """Words of any script, keeping inner '-', '_' and '.' (GPT-4o, v2.5); trailing punctuation is dropped."""
    tokens, current = [], []
    for ch in text:
        if _is_word_char(ch) or (current and ch in "-_."):
            current.append(ch)
        else:
            if current:
                tokens.append("".join(current).rstrip("-_."))
            current = []
    if current:
        tokens.append("".join(current).rstrip("-_."))
    return [t for t in tokens if t]


def _has_term(text: str, term: str) -> bool:
    """
    True when term occurs in text as whole tokens in sequence, compared case-insensitively in any script:
    "RAG" does not match "barrage", "3" does not match "13".
    """
    needle = [t.casefold() for t in _tokens(term)]
    hay = [t.casefold() for t in _tokens(text)]
    if not needle:
        return False
    return any(hay[i: i + len(needle)] == needle for i in range(len(hay) - len(needle) + 1))


def _entities(text: str) -> List[str]:
    """Runs of two or more capitalised words that are not at the start of the question (multiword names)."""
    words = _tokens(text)
    runs, current = [], []
    for i, w in enumerate(words):
        if i > 0 and w[0].isupper() and w.lower() not in _FILLER_WORDS:
            current.append(w)
        else:
            if len(current) >= 2:
                runs.append(" ".join(current))
            current = []
    if len(current) >= 2:
        runs.append(" ".join(current))
    return runs


def _specific_terms(text: str) -> List[str]:
    """Numbers, acronyms and capitalised words after the first token: the terms a rewrite must not invent."""
    out = []
    for i, tok in enumerate(_tokens(text)):
        if any(ch.isdigit() for ch in tok) or (len(tok) >= 2 and tok.isupper()):
            out.append(tok)
        elif i > 0 and tok[0].isupper() and tok.lower() not in _FILLER_WORDS and tok.lower() not in _REFERENCE_WORDS:
            out.append(tok)
    return out


def is_acceptable_rewrite(original: str, rewritten: str, history: Optional[str] = None) -> Tuple[bool, str]:
    """
    Checks that a rewritten query still means the original question.
    Rejects: empty or very long output, several lines (an answer instead of a query), a lost number, acronym or
    multiword name (matched as whole tokens, not substrings), and a rewrite that drops most of the original's
    content words. When the conversation history is given, it also rejects a rewrite that introduces a number,
    acronym or capitalised name found in neither the question nor the history (an unsupported entity). Lower-case
    concepts cannot be checked this way. Returns (ok, reason).
    """
    if not rewritten or not rewritten.strip():
        return False, "empty rewrite"
    if len(rewritten) > MAX_REWRITE_CHARS:
        return False, "rewrite is too long"
    if "\n" in rewritten.strip():
        return False, "rewrite spans several lines"
    for tok in _tokens(original):
        is_number = any(ch.isdigit() for ch in tok)
        is_acronym = len(tok) >= 2 and tok.isupper()
        if (is_number or is_acronym) and not _has_term(rewritten, tok):
            return False, f"rewrite lost '{tok}'"
    for name in _entities(original):
        if not _has_term(rewritten, name):
            return False, f"rewrite lost '{name}'"
    content = [t.casefold() for t in _tokens(original)
               if t.lower() not in _REFERENCE_WORDS and t.lower() not in _FILLER_WORDS]
    if content:
        kept = sum(1 for t in content if _has_term(rewritten, t))
        if kept / len(content) < 0.6:
            return False, "rewrite dropped words of the original question"
    if history is not None:
        support = original + "\n" + history
        for term in _specific_terms(rewritten):
            if not _has_term(support, term):
                return False, f"rewrite introduced '{term}', which is not in the question or the conversation"
    return True, "ok"


def rewrite_query_with_status(
    user_question: str,
    chat_history: List[Dict[str, Any]],
    api_key: str,
    llm_model: str = DEFAULT_LLM_MODEL,
) -> Tuple[str, Dict[str, Any]]:
    """
    Reformulates a follow-up question into a standalone query and reports what happened.

    Returns:
        (query, info) where info["status"] is one of
        "not_needed" (no history), "rewritten", "unchanged" (the model returned the same question),
        "rejected" (the rewrite failed validation) or "error" (the model call failed).
        The returned query is the original question in every case except "rewritten".
        When the model was called, info["usage"] holds the token counts it reported (see generate_text).
    """
    original = user_question.strip()
    if not chat_history or len(chat_history) < 2:
        return original, {"status": "not_needed", "reason": "no earlier conversation"}

    recent = chat_history[-6:]
    history_lines = []
    for msg in recent:
        role = "User" if msg.get("role") == "user" else "Assistant"
        history_lines.append(f"{role}: {str(msg.get('content', ''))[:600]}")
    history_str = "\n".join(history_lines)

    prompt = f"""You are a query reformulation assistant for a retrieval system.

Given the conversation history and a follow-up question, rewrite the follow-up into a standalone search query.
Replace pronouns and references (it, this, that, they) with the concrete topic from the history.
Keep every name, number and constraint from the follow-up. Do not add facts that are not in the conversation.
If it is unclear which topic a reference points to, return the follow-up question unchanged.

Do NOT answer the question. Output only the rewritten query on one line.

Conversation History:
{history_str}

Follow-up Question:
{original}

Standalone Search Query:"""

    usage: Dict[str, Any] = {}
    try:
        raw = generate_text(
            prompt=prompt, api_key=api_key, model_name=llm_model,
            temperature=LLM_DETERMINISTIC_TEMPERATURE, max_output_tokens=2048,   # thinking counts toward the cap
            thinking_level=LIGHT_THINKING_LEVEL, usage=usage,
        )
    except Exception as exc:
        logger.warning("Query rewriting failed (%s); using the original question.", exc)
        return original, {"status": "error", "reason": str(exc)[:200]}

    rewritten = raw.strip().strip("\"'").strip()
    ok, reason = is_acceptable_rewrite(original, rewritten, history=history_str)
    if not ok:
        logger.warning("Query rewrite rejected (%s): %r", reason, rewritten[:120])
        return original, {"status": "rejected", "reason": reason, "candidate": rewritten[:200], "usage": usage}
    if rewritten.lower() == original.lower():
        return original, {"status": "unchanged", "reason": "model returned the same question", "usage": usage}
    return rewritten, {"status": "rewritten", "reason": "ok", "usage": usage}


def rewrite_query_if_needed(
    user_question: str,
    chat_history: List[Dict[str, Any]],
    api_key: str,
    llm_model: str = DEFAULT_LLM_MODEL,
) -> str:
    """Returns only the query string (see rewrite_query_with_status for the outcome)."""
    return rewrite_query_with_status(user_question, chat_history, api_key, llm_model)[0]
