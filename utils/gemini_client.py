"""
utils/gemini_client.py

Shared plumbing for every Gemini call in the project:

  * get_client()      one cached google-genai client per (API key, timeout)
  * classify_error()  turns an SDK exception into one of a few error kinds
  * call_with_retry() bounded exponential backoff, only for recoverable errors
  * run_with_model_fallback()
                      tries model candidates, but only moves to the next model for
                      errors where another model can help

Why the error kinds matter: an invalid API key, an exhausted quota or a malformed
request will fail the same way on every model, so they are raised at once instead of
being retried or "fixed" by switching models.
"""

import hashlib
import logging
import math
import random
import re
import threading
import time
from typing import Callable, Iterable, List, Optional, Tuple, TypeVar

from google import genai
from google.genai import types

logger = logging.getLogger("rag.gemini")

T = TypeVar("T")

# ---------------------------------------------------------------------------
# Error kinds
# ---------------------------------------------------------------------------

MODEL_NOT_FOUND = "model_not_found"   # unknown or unsupported model: try the next model
OVERLOADED = "overloaded"             # 500/503 style: retry, then try the next model
RATE_LIMIT = "rate_limit"             # 429 per-minute limit: back off and retry
QUOTA = "quota_exhausted"             # daily or billing quota: stop, switching models will not help
AUTH = "auth"                         # invalid key or no permission: stop
INVALID = "invalid_request"           # malformed input or configuration: stop
TIMEOUT = "timeout"                   # network or deadline: retry
UNKNOWN = "unknown"                   # anything else: stop

RETRYABLE_KINDS = {OVERLOADED, RATE_LIMIT, TIMEOUT}
MAX_RETRY_AFTER_SECONDS = 65.0        # honour a server retry hint up to about a minute (per-minute limits)
FALLBACK_KINDS = {MODEL_NOT_FOUND, OVERLOADED, RATE_LIMIT, TIMEOUT}

_FRIENDLY = {
    MODEL_NOT_FOUND: "The requested Gemini model is not available for this key.",
    OVERLOADED: "The Gemini service is overloaded or temporarily unavailable. Try again shortly.",
    RATE_LIMIT: "Gemini rate limit reached (requests or tokens per minute). Wait a moment and try again.",
    QUOTA: "A Gemini quota for this API key or project is used up (for example the daily limit). Wait for it to reset "
           "or check the plan and billing.",
    AUTH: "The Gemini API key was rejected. Check that the key is valid and has access to the Gemini API.",
    INVALID: "Gemini rejected the request as invalid.",
    TIMEOUT: "The request to Gemini timed out.",
    UNKNOWN: "The Gemini request failed.",
}


class GeminiError(RuntimeError):
    """A Gemini call failed. `kind` is one of the error kinds above."""

    def __init__(self, kind: str, message: str, model: Optional[str] = None):
        super().__init__(message)
        self.kind = kind
        self.model = model


def _status_code(exc: BaseException) -> Optional[int]:
    for attr in ("code", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    return None


def _error_body(exc: BaseException) -> dict:
    """The 'error' object of a Gemini error response, when the SDK exception carries one (errors.APIError.details)."""
    details = getattr(exc, "details", None)
    if isinstance(details, dict):
        return details.get("error", details) if isinstance(details.get("error", details), dict) else {}
    return {}


def _quota_ids(exc: BaseException) -> List[str]:
    """quotaId values from a QuotaFailure detail, e.g. 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier'."""
    ids = []
    for item in _error_body(exc).get("details", []) or []:
        if isinstance(item, dict) and str(item.get("@type", "")).endswith("google.rpc.QuotaFailure"):
            for violation in item.get("violations", []) or []:
                if isinstance(violation, dict) and violation.get("quotaId"):
                    ids.append(str(violation["quotaId"]))
    return ids


_RETRY_IN = re.compile(r"retry in\s+([0-9]+(?:\.[0-9]+)?)\s*(ms|s)\b", re.IGNORECASE)


def retry_after_seconds(exc: BaseException) -> Optional[float]:
    """
    Server-suggested wait before retrying, from a RetryInfo detail ('retryDelay': '17s') or the message text
    ('Please retry in 17.59s'). None when the error gives no hint.
    """
    for item in _error_body(exc).get("details", []) or []:
        if isinstance(item, dict) and str(item.get("@type", "")).endswith("google.rpc.RetryInfo"):
            match = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)s\s*", str(item.get("retryDelay", "")))
            if match:
                return float(match.group(1))
    match = _RETRY_IN.search(str(exc))
    if match:
        value = float(match.group(1))
        return value / 1000.0 if match.group(2).lower() == "ms" else value
    return None


def classify_error(exc: BaseException) -> str:
    """Maps an exception raised by the SDK (or the network layer) to an error kind."""
    if isinstance(exc, GeminiError):
        return exc.kind
    msg = str(exc).lower()
    code = _status_code(exc)

    if code in (401, 403) or any(k in msg for k in (
        "api key not valid", "api_key_invalid", "permission_denied", "unauthenticated", "permission denied",
    )):
        return AUTH
    if code == 429 or "resource_exhausted" in msg or "too many requests" in msg or "rate limit" in msg:
        # Gemini reports per-minute limits with the words "exceeded your current quota" too, so the words alone
        # cannot tell a short rate limit from a used-up daily quota. The QuotaFailure quotaId can: "...PerMinute..."
        # is a rate limit (retry after the suggested delay), "...PerDay..." is a daily quota (retrying today is
        # pointless). A bare "Resource has been exhausted" with no details is usually transient: retry it.
        ids = " ".join(_quota_ids(exc)).lower()
        if "perminute" in ids or "persecond" in ids:
            return RATE_LIMIT
        if "perday" in ids or "per day" in msg or "daily" in msg or "prepay" in msg or "credits" in msg:
            return QUOTA
        if ids:
            return QUOTA                    # another named quota (for example a spend cap): not fixed by waiting
        return RATE_LIMIT
    if code == 404 or "not found" in msg or "is not supported for" in msg or "model not" in msg:
        return MODEL_NOT_FOUND
    if code in (500, 502, 503, 504) or any(k in msg for k in (
        "unavailable", "overloaded", "high demand", "spikes in demand", "internal error",
    )):
        return OVERLOADED
    if code == 408 or any(k in msg for k in ("timed out", "timeout", "deadline_exceeded", "connection reset", "connection error")):
        return TIMEOUT
    if code == 400 or "invalid_argument" in msg or "invalid argument" in msg:
        return INVALID
    return UNKNOWN


def friendly_message(kind: str) -> str:
    return _FRIENDLY.get(kind, _FRIENDLY[UNKNOWN])


# ---------------------------------------------------------------------------
# Client cache
# ---------------------------------------------------------------------------

_CLIENTS: dict = {}
_CLIENT_LOCK = threading.Lock()


def get_client(api_key: str, timeout_s: Optional[float] = None) -> genai.Client:
    """
    Returns a cached client for this key. Clients are keyed by a hash of the API key (the key
    itself is not stored as a dict key), so several users or keys never share a client.
    """
    if not api_key:
        raise GeminiError(AUTH, "Gemini API key is missing.")
    cache_key = (hashlib.sha256(api_key.encode("utf-8")).hexdigest(), timeout_s)
    with _CLIENT_LOCK:
        client = _CLIENTS.get(cache_key)
        if client is None:
            if timeout_s:
                client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
            else:
                client = genai.Client(api_key=api_key)
            _CLIENTS[cache_key] = client
        return client


def close_clients() -> None:
    """Closes and forgets every cached client (call on shutdown or in tests)."""
    with _CLIENT_LOCK:
        for client in _CLIENTS.values():
            closer = getattr(client, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:
                    pass
        _CLIENTS.clear()


# ---------------------------------------------------------------------------
# Retry and model fallback
# ---------------------------------------------------------------------------

def call_with_retry(
    fn: Callable[[], T],
    *,
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 20.0,
    sleep: Callable[[float], None] = None,
    retry_kinds: Iterable[str] = RETRYABLE_KINDS,
    label: str = "Gemini call",
) -> T:
    """
    Calls fn(), retrying only errors whose kind is in retry_kinds. The wait doubles after each
    failure (base_delay, 2x, 4x ...) up to max_delay, with a little jitter. Other errors are raised at once.
    """
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError(f"max_attempts must be a positive integer, got {max_attempts!r}.")
    for name, value in (("base_delay", base_delay), ("max_delay", max_delay)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a non-negative finite number, got {value!r}.")
    if max_delay < base_delay:
        raise ValueError("max_delay must not be smaller than base_delay.")
    sleep = sleep or time.sleep
    retry_kinds = set(retry_kinds)
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except Exception as exc:
            kind = classify_error(exc)
            if kind not in retry_kinds or attempt >= max_attempts:
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            delay += random.uniform(0, delay * 0.1)
            hinted = retry_after_seconds(exc) if kind == RATE_LIMIT else None
            if hinted is not None:
                if hinted > MAX_RETRY_AFTER_SECONDS:
                    raise                    # the server asks for a long wait: report it instead of blocking the app
                delay = max(delay, hinted + random.uniform(0, 0.5))
            logger.warning("%s failed (%s, attempt %d of %d): %s. Retrying in %.1fs.",
                           label, kind, attempt, max_attempts, exc, delay)
            sleep(delay)


def run_with_model_fallback(
    models: List[str],
    call: Callable[[str], T],
    *,
    max_attempts: int = 3,
    base_delay: float = 1.0,
    sleep: Callable[[float], None] = None,
    label: str = "Gemini call",
) -> Tuple[T, str]:
    """
    Runs call(model) for each candidate model in turn. Each model gets bounded retries for
    recoverable errors. The next model is tried only when the failure kind is one where another
    model can help (unknown model, overload, per-minute rate limit, timeout). Authentication,
    quota, invalid-request and unknown errors are raised immediately as GeminiError.
    Returns (result, model that worked).
    """
    if not models:
        raise GeminiError(UNKNOWN, f"{label}: no model candidates.")
    last_exc: Optional[BaseException] = None
    last_kind = UNKNOWN
    for model in models:
        try:
            result = call_with_retry(
                lambda m=model: call(m), max_attempts=max_attempts, base_delay=base_delay,
                sleep=sleep, label=f"{label} ({model})",
            )
            return result, model
        except Exception as exc:
            kind = classify_error(exc)
            if kind in FALLBACK_KINDS:
                last_exc, last_kind = exc, kind
                logger.warning("%s: model %s failed (%s); trying the next candidate.", label, model, kind)
                continue
            raise GeminiError(kind, f"{friendly_message(kind)} [{label}, model={model}]: {exc}", model) from exc
    raise GeminiError(
        last_kind,
        f"{friendly_message(last_kind)} No candidate model worked for {label}. Last error: {last_exc}",
    ) from last_exc
