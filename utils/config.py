"""
utils/config.py

Configuration settings and helper functions for the RAG-Based AI Learning Assistant.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file if available
load_dotenv()

# --- RAG Default Pipeline Configuration ---
DEFAULT_TOP_K: int = 4               # Number of relevant chunks retrieved from FAISS


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {value!r}.") from exc


# --- Sliding-window chunking ---
# Window size and overlap in approximate tokens (see services/chunking.py). Changing them needs a re-index (Replace).
DEFAULT_WINDOW_TOKENS: int = _env_int("RAG_WINDOW_TOKENS", 256)
DEFAULT_WINDOW_OVERLAP_TOKENS: int = _env_int("RAG_WINDOW_OVERLAP_TOKENS", 64)

# --- Gemini Model Configuration ---
# Checked against the Gemini API model list (November 2026). Every name can be overridden with an environment
# variable, so a model change never needs a code edit.
#
# Embeddings: gemini-embedding-001 (text, 2,048 input tokens, 3,072 dimensions by default). gemini-embedding-2 is a
# different, incompatible embedding space; switching models means re-indexing (the index records its model).
DEFAULT_EMBEDDING_MODEL: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()

# Text and multimodal generation. gemini-3.5-flash is deprecated (Google routes it to gemini-3.6-flash), so the
# default is the stable gemini-3.6-flash. Fallbacks are tried only for errors another model can fix (unknown model,
# overload, per-minute rate limit, timeout), never for invalid keys, exhausted quota or invalid requests.
DEFAULT_LLM_MODEL: str = os.getenv("GEMINI_LLM_MODEL", "gemini-3.6-flash").strip()
LLM_FALLBACK_MODELS = [m.strip() for m in os.getenv(
    "GEMINI_LLM_FALLBACKS", "gemini-3.8-flash,gemini-3.5-flash-lite,gemini-flash-latest").split(",") if m.strip()]
FALLBACK_LLM_MODEL: str = LLM_FALLBACK_MODELS[0] if LLM_FALLBACK_MODELS else DEFAULT_LLM_MODEL


def _optional_float(name: str):
    value = os.getenv(name, "").strip()
    return float(value) if value else None


# --- Generation settings (one place, so runs are reproducible) ---
# Sampling: Gemini 3 models are tuned for the default temperature (1.0); Google warns that lower values can cause
# looping or degraded output, and the newest models ignore sampling parameters. So no temperature is sent unless
# GEMINI_TEMPERATURE is set (useful only for older models).
LLM_TEMPERATURE = _optional_float("GEMINI_TEMPERATURE")
LLM_DETERMINISTIC_TEMPERATURE = LLM_TEMPERATURE
# Thinking tokens count toward max_output_tokens on thinking models, so the cap must leave room for reasoning.
LLM_MAX_OUTPUT_TOKENS: int = 16384
# Short, mechanical calls (query rewriting, JSON extraction, LLM judges) ask for little thinking. Sent only to
# models that support thinking_level (Gemini 3 and later); see services/llm_service.py.
LIGHT_THINKING_LEVEL: str = "low"
LLM_TIMEOUT_SECONDS: float = 180.0

# --- Retrieval settings ---
MAX_CONTEXT_CHARS: int = 12000        # about 3,000 tokens of retrieved context sent to the model


def get_api_key() -> str:
    """
    Retrieve the Gemini API Key from environment variables.
    
    Returns:
        str: API Key string if found, otherwise an empty string.
    """
    return os.getenv("GEMINI_API_KEY", "").strip()
