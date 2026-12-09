"""
services/llm_service.py

Unified service to communicate with Google Gemini for text generation and structured JSON.
Uses the google-genai SDK through the shared client cache in utils/gemini_client.py.

  * one generation configuration (model, output limit, timeout) in utils/config.py; no temperature is sent by
    default because Gemini 3 models are tuned for their default sampling and the newest ignore it
  * optional thinking_level for short mechanical calls, sent only to models that support it
  * a response without text is reported with its cause (output limit reached, blocked, or empty)
  * JSON mode (response_mime_type="application/json") with an optional response schema,
    followed by Python-side parsing and validation
  * error classification: only recoverable errors are retried, and the next model is tried
    only when another model can actually help (see utils/gemini_client.py)
"""

import json
import logging
import re
from typing import Any, Callable, Dict, List, Optional, Union

from google.genai import types

from utils.config import (
    DEFAULT_LLM_MODEL,
    LLM_DETERMINISTIC_TEMPERATURE,
    LLM_FALLBACK_MODELS,
    LLM_MAX_OUTPUT_TOKENS,
    LLM_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
)
from utils.gemini_client import (
    GeminiError,
    INVALID,
    UNKNOWN,
    classify_error,
    get_client,
    run_with_model_fallback,
)

logger = logging.getLogger("rag.llm")

# LLM model candidates to try in order (configured in utils/config.py, overridable by environment variables)
LLM_MODEL_CANDIDATES = [DEFAULT_LLM_MODEL] + [m for m in LLM_FALLBACK_MODELS if m != DEFAULT_LLM_MODEL]

# finish reasons that mean the response was withheld rather than cut short
_BLOCK_REASONS = {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY", "LANGUAGE"}


def supports_thinking_level(model: str) -> bool:
    """
    thinking_level exists from Gemini 3 on; Gemini 2.x and older use thinking_budget and reject thinking_level.
    The '-latest' aliases point to current (Gemini 3 or later) models.
    """
    name = model.replace("models/", "").lower()
    return not re.match(r"gemini-(1|2)(\.|-)", name)


def _finish_reason(response: Any) -> Optional[str]:
    candidates = getattr(response, "candidates", None) or []
    reason = getattr(candidates[0], "finish_reason", None) if candidates else None
    return getattr(reason, "name", None) or (str(reason) if reason else None)


def _block_reason(response: Any) -> Optional[str]:
    feedback = getattr(response, "prompt_feedback", None)
    reason = getattr(feedback, "block_reason", None) if feedback else None
    return getattr(reason, "name", None) or (str(reason) if reason else None)


def explain_empty_response(response: Any, model: str, max_output_tokens: Optional[int]) -> GeminiError:
    """A clear error for a response without text: output limit reached, blocked, or simply empty."""
    blocked = _block_reason(response)
    if blocked:
        return GeminiError(UNKNOWN, f"Model '{model}' blocked the prompt ({blocked}).", model)
    reason = _finish_reason(response)
    if reason == "MAX_TOKENS":
        return GeminiError(UNKNOWN, f"Model '{model}' reached the output limit (max_output_tokens={max_output_tokens}) "
                                    "before writing any answer; on thinking models the reasoning counts toward this "
                                    "limit, so raise it or lower the thinking level.", model)
    if reason in _BLOCK_REASONS:
        return GeminiError(UNKNOWN, f"Model '{model}' withheld the response (finish reason {reason}).", model)
    return GeminiError(UNKNOWN, f"Empty response from model '{model}' (finish reason {reason or 'unknown'}).", model)


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------

def extract_json_from_text(text: str) -> Union[Dict, List]:
    """
    Parses JSON from raw model output.

    Tries, in order: the whole text, a ```json fenced block, and finally every '{' or '[' in the
    text as the start of a JSON value (json.JSONDecoder.raw_decode), returning the first one that
    parses. Unlike a greedy "first brace to last brace" match, this survives explanatory text that
    contains braces and outputs with more than one JSON-like block.
    """
    if not text or not text.strip():
        raise ValueError("Empty string received from LLM response.")

    cleaned = text.strip()
    candidates = [cleaned]
    for fence in re.finditer(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE):
        candidates.append(fence.group(1).strip())

    decoder = json.JSONDecoder()
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
        for match in re.finditer(r"[\{\[]", candidate):
            try:
                value, _ = decoder.raw_decode(candidate[match.start():])
            except json.JSONDecodeError:
                continue
            if isinstance(value, (dict, list)):
                return value

    raise ValueError(f"Failed to parse JSON from LLM output.\nRaw output:\n{text}")


# ---------------------------------------------------------------------------
# Text generation
# ---------------------------------------------------------------------------

def _build_config(
    temperature: Optional[float],
    max_output_tokens: Optional[int],
    json_mode: bool,
    response_schema: Optional[Any],
    system_instruction: Optional[str],
    thinking_level: Optional[str] = None,
) -> types.GenerateContentConfig:
    kwargs: Dict[str, Any] = {}
    if thinking_level:
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_output_tokens:
        kwargs["max_output_tokens"] = max_output_tokens
    if system_instruction:
        kwargs["system_instruction"] = system_instruction
    if json_mode:
        kwargs["response_mime_type"] = "application/json"
        if response_schema is not None:
            kwargs["response_schema"] = response_schema
    return types.GenerateContentConfig(**kwargs)


_USAGE_FIELDS = (("prompt_tokens", "prompt_token_count"), ("output_tokens", "candidates_token_count"),
                 ("thinking_tokens", "thoughts_token_count"), ("total_tokens", "total_token_count"))


def _record_usage(usage: Optional[Dict[str, Any]], response: Any, model: str) -> None:
    """Adds the token counts of one successful response to `usage` (when the caller asked for them)."""
    if usage is None:
        return
    meta = getattr(response, "usage_metadata", None)
    usage["calls"] = usage.get("calls", 0) + 1
    usage["model"] = model
    version = getattr(response, "model_version", None)
    if isinstance(version, str) and version:
        usage["model_version"] = version
    for key, attr in _USAGE_FIELDS:
        value = getattr(meta, attr, None) if meta is not None else None
        if isinstance(value, int) and not isinstance(value, bool):
            usage[key] = usage.get(key, 0) + value
        else:
            usage.setdefault(key, None)


def generate_text(
    prompt: str,
    api_key: str,
    model_name: str = DEFAULT_LLM_MODEL,
    *,
    temperature: Optional[float] = LLM_TEMPERATURE,
    max_output_tokens: Optional[int] = LLM_MAX_OUTPUT_TOKENS,
    json_mode: bool = False,
    response_schema: Optional[Any] = None,
    system_instruction: Optional[str] = None,
    timeout_s: float = LLM_TIMEOUT_SECONDS,
    thinking_level: Optional[str] = None,
    usage: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Generates text with Gemini.

    usage: optional dict that receives the token counts reported by the API (prompt_tokens, output_tokens,
    thinking_tokens, total_tokens; None when the API does not report one), the model that answered, its
    model_version and the number of calls. Counts are added up, so one dict can collect several calls.

    Raises ValueError for a missing key or empty prompt and GeminiError (with a .kind) for API
    failures. The preferred model is tried first; other candidates are tried only for errors where
    another model can help (unknown model, overload, rate limit, timeout).
    """
    if not api_key:
        raise ValueError("Gemini API key is missing.")
    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    clean_preferred = model_name.replace("models/", "").strip()
    candidates = [clean_preferred] + [m for m in LLM_MODEL_CANDIDATES if m != clean_preferred]
    client = get_client(api_key, timeout_s)

    def call(model: str, schema: Optional[Any]) -> str:
        level = thinking_level if thinking_level and supports_thinking_level(model) else None
        config = _build_config(temperature, max_output_tokens, json_mode, schema, system_instruction, level)
        try:
            response = client.models.generate_content(model=model, contents=prompt, config=config)
        except Exception as exc:
            if level and classify_error(exc) == INVALID and "think" in str(exc).lower():
                # this model does not accept thinking_level: repeat once without it
                logger.warning("Model %s rejected thinking_level=%s; retrying without it.", model, level)
                config = _build_config(temperature, max_output_tokens, json_mode, schema, system_instruction, None)
                response = client.models.generate_content(model=model, contents=prompt, config=config)
            else:
                raise
        text = getattr(response, "text", None)
        if text and text.strip():
            _record_usage(usage, response, model)
            return text.strip()
        raise explain_empty_response(response, model, max_output_tokens)

    try:
        text, _ = run_with_model_fallback(candidates, lambda m: call(m, response_schema), label="generate_text")
        return text
    except GeminiError as exc:
        # A schema the API cannot handle is an invalid request: retry once without the schema.
        if exc.kind == INVALID and json_mode and response_schema is not None:
            logger.warning("Response schema rejected (%s); retrying without a schema.", exc)
            text, _ = run_with_model_fallback(candidates, lambda m: call(m, None), label="generate_text")
            return text
        raise


def generate_json(
    prompt: str,
    api_key: str,
    model_name: str = DEFAULT_LLM_MODEL,
    *,
    schema: Optional[Any] = None,
    validator: Optional[Callable[[Any], Any]] = None,
    temperature: Optional[float] = LLM_DETERMINISTIC_TEMPERATURE,
    max_output_tokens: Optional[int] = LLM_MAX_OUTPUT_TOKENS,
    max_attempts: int = 2,
    thinking_level: Optional[str] = None,
    usage: Optional[Dict[str, Any]] = None,
) -> Union[Dict, List]:
    """
    Generates structured JSON: JSON mode on the API side, parsing and an optional validator on the
    Python side. When parsing or validation fails, the request is repeated once with the problem
    stated in the prompt. The validator may return a cleaned value and must raise ValueError when
    the structure is unusable.
    """
    last_error: Optional[Exception] = None
    current_prompt = prompt
    for attempt in range(max(1, max_attempts)):
        raw = generate_text(
            current_prompt, api_key, model_name, temperature=temperature,
            max_output_tokens=max_output_tokens, json_mode=True, response_schema=schema,
            thinking_level=thinking_level, usage=usage,
        )
        try:
            parsed = extract_json_from_text(raw)
            return validator(parsed) if validator else parsed
        except ValueError as exc:
            last_error = exc
            logger.warning("JSON output rejected (attempt %d of %d): %s", attempt + 1, max_attempts, str(exc)[:200])
            current_prompt = (
                prompt + "\n\nYour previous reply could not be used (" + str(exc)[:200].replace("\n", " ") +
                "). Reply again with only valid JSON that follows the requested structure."
            )
    raise ValueError(f"The model did not return valid JSON: {last_error}")
