"""
services/topic_service.py

Extracts main topics, subtopics and keywords from document content as validated JSON.
The model output is checked and cleaned (types, empty values, duplicates, size limits); malformed topics are
dropped, and ValueError is raised when nothing usable remains.
"""

from typing import Any, Dict, List

from utils.config import DEFAULT_LLM_MODEL
from services.llm_service import generate_json
from services.summary_service import prepare_context_for_summary

MAX_TOPICS = 12
MAX_ITEMS = 10
MAX_TEXT = 120


def _clean_list(value: Any) -> List[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    out, seen = [], set()
    for item in value:
        if not isinstance(item, str):
            continue
        text = " ".join(item.split())[:MAX_TEXT]
        if text and text.lower() not in seen:
            seen.add(text.lower())
            out.append(text)
        if len(out) >= MAX_ITEMS:
            break
    return out


def validate_topics(data: Any) -> Dict[str, Any]:
    """Normalises model output to {'main_topics': [{'topic', 'subtopics', 'keywords'}]}; raises ValueError."""
    items = data.get("main_topics") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError("expected a JSON object with a 'main_topics' list")
    topics = []
    seen = set()
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("topic"), str):
            continue
        name = " ".join(item["topic"].split())[:MAX_TEXT]
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        topics.append({"topic": name, "subtopics": _clean_list(item.get("subtopics")),
                       "keywords": _clean_list(item.get("keywords"))})
        if len(topics) >= MAX_TOPICS:
            break
    if not topics:
        raise ValueError("no valid topics in the model output")
    return {"main_topics": topics}


def extract_core_topics(chunks: List[Dict[str, Any]], api_key: str, llm_model: str = DEFAULT_LLM_MODEL) -> Dict[str, Any]:
    """Returns {'main_topics': [{'topic': str, 'subtopics': [str], 'keywords': [str]}]}."""
    if not chunks:
        raise ValueError("No document content available for topic extraction.")
    document_text = prepare_context_for_summary(chunks)
    prompt = f"""You are an expert educational content analyzer.

Identify the core learning topics of the document text below. Return at most {MAX_TOPICS} topics, each with
subtopics and keywords taken from the text.

Respond with a JSON object of exactly this shape:
{{"main_topics": [{{"topic": "Main Topic Name", "subtopics": ["Subtopic 1"], "keywords": ["Keyword 1"]}}]}}

Document Text:
{document_text}
"""
    return generate_json(prompt=prompt, api_key=api_key, model_name=llm_model, validator=validate_topics)
