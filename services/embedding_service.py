"""
services/embedding_service.py

Generates vector embeddings for document chunks and user queries with the Gemini API
(google-genai SDK) and L2-normalizes them for cosine similarity search.

  * Real batching: one API request carries a whole batch of texts and returns one embedding per text.
  * Task types: chunks use RETRIEVAL_DOCUMENT and queries use RETRIEVAL_QUERY where the model supports them.
  * Validation: non-empty inputs, one embedding per input, consistent dimensions, finite values,
    non-zero norms.
  * Errors: classified (see utils/gemini_client.py); an invalid request no longer triggers model fallback.
  * Embedding-space identity: embeddings from different models (for example gemini-embedding-001 and
    gemini-embedding-2) live in incompatible spaces even when their sizes match. Once a model has produced an
    embedding, this service never switches to another one, and identity() describes the model and settings so the
    vector store can record them. EmbeddingService.from_identity() rebuilds a query embedder for a saved index
    that can only use that exact model.
  * gemini-embedding-2 has no task_type parameter for text; Google recommends task prefixes instead, so queries are
    sent as "task: search result | query: ..." and documents as "title: none | text: ...".
"""

import logging
from typing import Any, List, Optional

import numpy as np
from google.genai import types

from utils import gemini_client
from utils.gemini_client import (
    INVALID,
    call_with_retry,
    GeminiError,
    classify_error,
    friendly_message,
    get_client,
    run_with_model_fallback,
)

logger = logging.getLogger("rag.embeddings")

DOCUMENT_TASK = "RETRIEVAL_DOCUMENT"
QUERY_TASK = "RETRIEVAL_QUERY"
MAX_BATCH_CHARS = 60000       # combined characters per request (about 15k tokens), a guard on top of the count limit
MAX_TEXT_CHARS = 8000         # about 2,000 tokens, the input limit of gemini-embedding-001; longer texts are rejected
MAX_BATCH_SIZE = 100          # the Gemini embedding endpoint accepts at most 100 inputs per request
# Embedding limits are counted per text per minute (free tier: 100). A server retry hint can be 0 to 9 s, so three
# quick retries could all land in the same minute; batch retries therefore wait at least this long, and get more
# attempts, so an index larger than one minute's quota can still be built.
EMBED_RETRY_MIN_WAIT = 20.0
EMBED_MAX_ATTEMPTS = 5


def _embed_retry_sleep(delay: float) -> None:
    # resolved through the module at call time, so tests that patch gemini_client.time.sleep still apply
    gemini_client.time.sleep(max(delay, EMBED_RETRY_MIN_WAIT))


class EmbeddingService:
    """Embedding generation through the Gemini API."""

    # Candidate model names tried in order when the preferred one is not available
    EMBEDDING_MODEL_CANDIDATES = [
        "gemini-embedding-001",
        "gemini-embedding-2",
    ]

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-embedding-001",
        client: Optional[Any] = None,
        use_task_types: bool = True,
        output_dimensionality: Optional[int] = None,
        strict_model: bool = False,
    ):
        """
        Args:
            api_key: Google Gemini API key.
            model_name: Preferred embedding model (no 'models/' prefix needed).
            client: Optional client object (used by tests). By default the shared cached client is used.
            use_task_types: Send RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY task types where supported.
            output_dimensionality: Optional smaller vector size for models that support it.
            strict_model: Use only model_name, never a fallback model (used for an existing index).
        """
        if not api_key:
            raise ValueError("Gemini API key is required to generate embeddings.")
        if output_dimensionality is not None and (isinstance(output_dimensionality, bool)
                                                  or not isinstance(output_dimensionality, int)
                                                  or not 1 <= output_dimensionality <= 3072):
            raise ValueError(f"output_dimensionality must be an integer from 1 to 3072, got {output_dimensionality!r}.")
        self.api_key = api_key
        clean = model_name.replace("models/", "").strip()
        self._model_candidates = [clean] if strict_model else [clean] + [m for m in self.EMBEDDING_MODEL_CANDIDATES if m != clean]
        self.strict_model = strict_model
        self._resolved_model: Optional[str] = None
        self._client = client
        self._use_task_types = use_task_types
        self._output_dimensionality = output_dimensionality
        self.request_count = 0        # number of embed_content API requests made (useful for tests and cost checks)
        self._produced = False        # True once any embedding has been returned; settings are frozen from then on

    # ------------------------------------------------------------------
    # Embedding-space identity
    # ------------------------------------------------------------------

    def _task_mode(self, model: str) -> str:
        if not self._use_task_types:
            return "none"
        return "prefix" if "embedding-2" in model else "task_type"

    def identity(self) -> Optional[dict]:
        """Model and settings that define the embedding space; None until the first embedding was produced."""
        if not self._resolved_model:
            return None
        return {
            "embedding_model": self._resolved_model,
            "output_dimensionality": self._output_dimensionality,
            "task_mode": self._task_mode(self._resolved_model),
            "format_version": 1,
        }

    @classmethod
    def from_identity(cls, api_key: str, identity: dict, client: Optional[Any] = None) -> "EmbeddingService":
        """An embedder locked to the exact model and settings recorded for an index."""
        if not identity or not identity.get("embedding_model"):
            raise ValueError("The index has no recorded embedding model; re-index the documents.")
        svc = cls(api_key, model_name=identity["embedding_model"], client=client,
                  use_task_types=identity.get("task_mode", "task_type") != "none",
                  output_dimensionality=identity.get("output_dimensionality"), strict_model=True)
        svc._resolved_model = identity["embedding_model"]
        svc._produced = True          # settings are fixed by the index: never drop task types or switch models
        return svc

    @staticmethod
    def same_space(a: Optional[dict], b: Optional[dict]) -> bool:
        """True when two identities describe the same embedding space."""
        if not a or not b:
            return False
        keys = ("embedding_model", "output_dimensionality", "task_mode")
        return all(a.get(k) == b.get(k) for k in keys)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def generate_embeddings(self, texts: List[str], batch_size: int = 50) -> np.ndarray:
        """
        Generates L2-normalized embeddings for document chunks.

        Args:
            texts: Chunk texts. Every text must be a non-empty string.
            batch_size: Texts per API request (1 to 100).

        Returns:
            float32 array of shape (len(texts), dimension).
        """
        if isinstance(texts, (str, bytes)):
            raise ValueError("Pass a list of texts, not a single string (a string would be split into characters).")
        if not texts:
            raise ValueError("Texts list cannot be empty.")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        batch_size = min(batch_size, MAX_BATCH_SIZE)
        cleaned = self._validate_texts(texts)

        rows: List[List[float]] = []
        for batch in self._make_batches(cleaned, batch_size):
            rows.extend(self._embed_adaptive(batch, DOCUMENT_TASK))
        return self._finish(rows, len(cleaned))

    @staticmethod
    def _make_batches(texts: List[str], batch_size: int, max_chars: int = MAX_BATCH_CHARS) -> List[List[str]]:
        """Groups texts by count AND total characters, so a few very long chunks cannot make an oversized request."""
        batches, current, size = [], [], 0
        for text in texts:
            if current and (len(current) >= batch_size or size + len(text) > max_chars):
                batches.append(current)
                current, size = [], 0
            current.append(text)
            size += len(text)
        if current:
            batches.append(current)
        return batches

    def _embed_adaptive(self, batch: List[str], task_type: str) -> List[List[float]]:
        """Embeds a batch; if the API rejects it as invalid (for example too large) and it holds several texts, halves it."""
        try:
            return self._embed_batch(batch, task_type)
        except GeminiError as exc:
            if exc.kind == INVALID and len(batch) > 1:
                mid = len(batch) // 2
                logger.warning("Batch of %d texts rejected (%s); splitting.", len(batch), exc)
                return self._embed_adaptive(batch[:mid], task_type) + self._embed_adaptive(batch[mid:], task_type)
            raise

    def generate_query_embedding(self, query: str) -> np.ndarray:
        """Generates a normalized embedding of shape (1, dimension) for one search query."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query string cannot be empty.")
        query = self._validate_texts([query])[0]
        rows = self._embed_batch([query], QUERY_TASK)
        return self._finish(rows, 1)

    # ------------------------------------------------------------------
    # Validation and normalization
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_texts(texts: List[str]) -> List[str]:
        bad = [i for i, t in enumerate(texts) if not isinstance(t, str) or not t.strip()]
        if bad:
            shown = ", ".join(str(i) for i in bad[:10])
            raise ValueError(f"{len(bad)} text(s) are empty or not strings (positions: {shown}). Empty text cannot be embedded.")
        long_ = [i for i, t in enumerate(texts) if len(t.strip()) > MAX_TEXT_CHARS]
        if long_:
            shown = ", ".join(str(i) for i in long_[:10])
            raise ValueError(f"{len(long_)} text(s) are longer than {MAX_TEXT_CHARS} characters (positions: {shown}); "
                             "the embedding model would truncate them. Use a smaller chunk size.")
        return [t.strip() for t in texts]

    def _finish(self, rows: List[List[float]], expected: int) -> np.ndarray:
        if len(rows) != expected:
            raise ValueError(f"Expected {expected} embeddings but received {len(rows)}.")
        dims = {len(r) for r in rows}
        if len(dims) != 1 or 0 in dims:
            raise ValueError(f"Embeddings have inconsistent or zero dimensions: {sorted(dims)}.")
        array = np.asarray(rows, dtype=np.float32)
        if array.ndim != 2:
            raise ValueError(f"Embeddings must form a 2-D array, got shape {array.shape}.")
        return self._normalize(array)

    @staticmethod
    def _normalize(embeddings: np.ndarray) -> np.ndarray:
        """L2-normalizes rows so that inner product equals cosine similarity. Rejects NaN, infinity and zero vectors."""
        if not np.all(np.isfinite(embeddings)):
            raise ValueError("Embeddings contain NaN or infinite values.")
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms)) or np.any(norms == 0):
            raise ValueError("An embedding has zero or non-finite norm and cannot be normalized.")
        return (embeddings / norms).astype(np.float32)

    # ------------------------------------------------------------------
    # API calls
    # ------------------------------------------------------------------

    def _get_client(self):
        if self._client is None:
            self._client = get_client(self.api_key, 60.0)
        return self._client

    def _supports_task_type(self, model: str) -> bool:
        # gemini-embedding-2 expresses the task inside the text instead of through task_type
        return self._use_task_types and "embedding-2" not in model

    def _embed_batch(self, batch: List[str], task_type: str) -> List[List[float]]:
        """Embeds one batch with one API request, trying model candidates only when another model can help."""
        if self._resolved_model:
            # same protection as the first batch: bounded retries, and a fresh model search if the model vanishes
            model = self._resolved_model
            # same retry protection as the first batch. The model is NEVER switched once chosen: vectors from
            # another model would be in a different space and silently corrupt the index.
            try:
                rows = call_with_retry(lambda: self._call_api(model, batch, task_type), label="embedding",
                                       max_attempts=EMBED_MAX_ATTEMPTS, sleep=_embed_retry_sleep)
            except Exception as exc:
                kind = classify_error(exc)
                raise GeminiError(kind, f"{friendly_message(kind)} [embedding, model={model}]: {exc}", model) from exc
            self._produced = True
            return rows

        def call(model: str) -> List[List[float]]:
            return self._call_api(model, batch, task_type)

        try:
            rows, model = run_with_model_fallback(self._model_candidates, call, label="embedding",
                                                  max_attempts=EMBED_MAX_ATTEMPTS, sleep=_embed_retry_sleep)
        except GeminiError:
            raise
        self._resolved_model = model
        self._produced = True
        return rows

    def _config(self, model: str, task_type: str, with_task: bool):
        kwargs = {}
        if with_task and self._supports_task_type(model):
            kwargs["task_type"] = task_type
        if self._output_dimensionality:
            kwargs["output_dimensionality"] = self._output_dimensionality
        return types.EmbedContentConfig(**kwargs) if kwargs else None

    def _call_api(self, model: str, texts: List[str], task_type: str) -> List[List[float]]:
        """One embed_content request for the whole list; falls back to per-text requests if the API aggregates."""
        client = self._get_client()
        if "embedding-2" in model and self._use_task_types:
            # Google's recommended asymmetric retrieval format for gemini-embedding-2 text
            if task_type == QUERY_TASK:
                texts = [f"task: search result | query: {t}" for t in texts]
            else:
                texts = [f"title: none | text: {t}" for t in texts]
        # gemini-embedding-2 aggregates plain strings into one vector; separate Content objects keep them apart
        if "embedding-2" in model:
            contents: Any = [types.Content(parts=[types.Part(text=t)]) for t in texts]
        else:
            contents = list(texts)

        def request(with_task: bool):
            self.request_count += 1
            return client.models.embed_content(model=model, contents=contents, config=self._config(model, task_type, with_task))

        try:
            response = request(True)
        except Exception as exc:
            if classify_error(exc) == INVALID and self._supports_task_type(model) and not self._produced:
                # only allowed before any embedding exists, otherwise the index would mix two settings
                # the endpoint (or a proxy) rejected task_type: stop sending it and retry once
                logger.warning("task_type rejected (%s); continuing without task types.", exc)
                self._use_task_types = False
                response = request(False)
            else:
                raise

        rows = self._extract_rows(response)
        if len(rows) == len(texts):
            return rows

        logger.warning("Batch of %d texts returned %d embeddings; falling back to one request per text.", len(texts), len(rows))
        rows = []
        for text in texts:
            single = text if "embedding-2" not in model else types.Content(parts=[types.Part(text=text)])
            resp = call_with_retry(
                lambda single=single: self._single_request(client, model, single, task_type), label="embedding (single text)")
            got = self._extract_rows(resp)
            if len(got) != 1:
                raise ValueError(f"Model '{model}' returned {len(got)} embeddings for one text.")
            rows.append(got[0])
        return rows

    def _single_request(self, client: Any, model: str, single: Any, task_type: str):
        self.request_count += 1
        return client.models.embed_content(model=model, contents=[single], config=self._config(model, task_type, self._use_task_types))

    @staticmethod
    def _extract_rows(response: Any) -> List[List[float]]:
        embeddings = getattr(response, "embeddings", None)
        if embeddings:
            return [list(e.values) for e in embeddings]
        single = getattr(response, "embedding", None)
        if single:
            return [list(single.values if hasattr(single, "values") else single)]
        raise ValueError(f"Unrecognized embedding response format: {response}")
