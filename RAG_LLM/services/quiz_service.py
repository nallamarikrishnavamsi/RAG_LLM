"""
services/quiz_service.py

Multiple-choice quizzes generated from the document, validated before use, graded locally.

Checks applied to every generated question: exactly the options A to D with distinct non-empty text, one valid
correct answer, a non-empty explanation, and an 'evidence' phrase that must occur in the document text (questions
whose evidence cannot be found are dropped as ungrounded). Options are shuffled so the correct answer is not
biased toward one letter. Weak distractors and ambiguous questions cannot be detected automatically: review
generated quizzes before using them for assessment.
"""

import random
import re
from typing import Any, Dict, List, Optional

from utils.config import DEFAULT_LLM_MODEL
from services.llm_service import generate_json
from utils.validation import strict_int
from services.summary_service import prepare_context_for_summary

LETTERS = ("A", "B", "C", "D")
MAX_QUESTIONS = 20


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (text or "").lower())).strip()


def validate_quiz_item(item: Any) -> Optional[Dict[str, Any]]:
    """Returns a cleaned question dict, or None when the item is unusable."""
    if not isinstance(item, dict):
        return None
    question = item.get("question")
    options = item.get("options")
    answer = str(item.get("correct_answer", "")).strip().upper()
    explanation = item.get("explanation")
    if not isinstance(question, str) or not question.strip():
        return None
    if isinstance(options, list) and len(options) == 4:
        options = dict(zip(LETTERS, options))
    if not isinstance(options, dict) or set(map(str.upper, map(str, options))) != set(LETTERS):
        return None
    options = {str(k).upper(): v for k, v in options.items()}
    if not all(isinstance(options[k], str) and options[k].strip() for k in LETTERS):
        return None
    if len({_norm(options[k]) for k in LETTERS}) != 4:
        return None
    if answer not in LETTERS:
        return None
    if not isinstance(explanation, str) or not explanation.strip():
        return None
    return {"question": question.strip(), "options": {k: options[k].strip() for k in LETTERS},
            "correct_answer": answer, "explanation": explanation.strip(),
            "evidence": str(item.get("evidence", "")).strip()}


def shuffle_options(question: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    """Randomises option order and remaps the correct answer."""
    texts = [question["options"][k] for k in LETTERS]
    correct_text = question["options"][question["correct_answer"]]
    rng.shuffle(texts)
    out = dict(question)
    out["options"] = dict(zip(LETTERS, texts))
    out["correct_answer"] = LETTERS[texts.index(correct_text)]
    return out


def validate_quiz(data: Any) -> List[Dict[str, Any]]:
    items = data.get("quiz") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError("expected a JSON object with a 'quiz' list")
    cleaned = [q for q in (validate_quiz_item(i) for i in items) if q]
    if not cleaned:
        raise ValueError("no valid questions in the model output")
    return cleaned


def generate_quiz_questions(
    chunks: List[Dict[str, Any]],
    api_key: str,
    num_questions: int = 5,
    llm_model: str = DEFAULT_LLM_MODEL,
    seed: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Returns up to num_questions validated, grounded questions with ids 1..n. Raises ValueError if none
    survive validation.
    """
    if not chunks:
        raise ValueError("No document content available for quiz generation.")
    strict_int("num_questions", num_questions, 1, MAX_QUESTIONS)

    document_text = prepare_context_for_summary(chunks)
    ask = num_questions + 2                                  # spare questions to absorb dropped ones
    prompt = f"""You are an educational assessment expert.

Write {ask} multiple-choice questions based strictly on the document below.

Requirements:
1. Exactly four options labeled "A", "B", "C", "D"; exactly one is correct; the wrong options must be plausible and
   clearly wrong according to the document.
2. Each question must stand alone without seeing the document.
3. "evidence" is a short phrase (4 to 15 words) copied verbatim from the document that proves the correct answer.
4. The explanation says why the correct option is right.

Respond with JSON of exactly this shape:
{{"quiz": [{{"id": 1, "question": "...", "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
"correct_answer": "A", "evidence": "...", "explanation": "..."}}]}}

Document Text:
{document_text}
"""
    questions = generate_json(prompt=prompt, api_key=api_key, model_name=llm_model, validator=validate_quiz)

    # evidence must occur inside ONE chunk: a joined corpus could create a false match across a chunk boundary
    texts = [_norm(c.get("text", "")) for c in chunks]
    grounded = [q for q in questions if q["evidence"] and any(_norm(q["evidence"]) in t for t in texts)]
    if not grounded:
        raise ValueError("None of the generated questions could be matched to the document text.")
    rng = random.Random(seed)
    final = [shuffle_options(q, rng) for q in grounded[:num_questions]]
    for i, q in enumerate(final, 1):
        q["id"] = i
    return final


def grade_user_answer(question_obj: Dict[str, Any], user_selected_option: str) -> Dict[str, Any]:
    """Grades locally. Raises ValueError for an option outside A to D or a malformed question."""
    correct = str(question_obj.get("correct_answer", "")).strip().upper()
    chosen = str(user_selected_option).strip().upper()
    if correct not in LETTERS:
        raise ValueError("The question has no valid correct answer.")
    if chosen not in LETTERS:
        raise ValueError(f"Selected option must be one of A, B, C, D; got {user_selected_option!r}.")
    return {"is_correct": chosen == correct, "user_answer": chosen, "correct_answer": correct,
            "explanation": question_obj.get("explanation", "No detailed explanation provided.")}
