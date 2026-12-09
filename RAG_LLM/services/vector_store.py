"""
services/vector_store.py

FAISS vector store for chunk embeddings.

  * IndexFlatIP over L2-normalized vectors = exact cosine-similarity search (exact search is fine up to roughly a
    few hundred thousand chunks).
  * Inputs are validated: 2-D finite float matrices, one embedding per chunk, non-empty chunk text,
    consistent dimension, unit-length vectors (re-normalized if they are not).
  * Document lifecycle: add_documents(), remove_document(), document_ids(). Embeddings are kept next to
    the index so a removal rebuilds the index without calling the embedding API again.
  * Persistence uses JSON for chunk metadata and .npy for embeddings. Pickle is deliberately not used,
    because unpickling an untrusted file can execute arbitrary code.
  * Saving is transactional: every save writes a complete new generation directory (chunks, embeddings,
    metadata with SHA-256 checksums, and optional extra JSON files such as reports), reads it back to verify it,
    and only then atomically repoints the CURRENT file. A crash leaves the previous generation in use; the
    previous generation is kept as a fallback.
  * embedding_info records the embedding model and settings that produced the vectors. Vectors from another
    model live in an incompatible space even when the dimension matches, so add_documents() refuses them.
"""

import hashlib
import json
import logging
import os
import shutil
import time
from typing import Any, Dict, List, Optional

import faiss
import numpy as np

logger = logging.getLogger("rag.vectorstore")

INDEX_TYPES = ("flat",)          # faiss.IndexFlatIP; the only index type
CURRENT_FILE = "CURRENT"
GENERATIONS_DIR = "generations"
KEEP_GENERATIONS = 2
ALLOWED_EXTRAS = {"reports", "pages"}
SUPPORTED_SAVE_FORMATS = (2,)                    # generation layout written by save()           # the only extra files a generation may contain


TASK_MODES = ("task_type", "prefix", "none")
IDENTITY_FORMAT_VERSIONS = (1,)


def validate_embedding_info(info: Any, dimension: Optional[int] = None) -> Dict[str, Any]:
    """
    Checks an embedding identity record and returns a normalised copy; raises ValueError when it is malformed.
      embedding_model        non-empty string
      task_mode              one of TASK_MODES
      output_dimensionality  None, or a positive int that must equal the vector size when the size is known
      format_version         1 (a record without it was written before versioning and is read as version 1)
    """
    if not isinstance(info, dict):
        raise ValueError("The embedding identity record must be an object.")
    model = info.get("embedding_model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("The embedding identity has no model name.")
    mode = info.get("task_mode", "task_type")
    if mode not in TASK_MODES:
        raise ValueError(f"The embedding identity has an unknown task_mode {mode!r}; expected one of {TASK_MODES}.")
    dim = info.get("output_dimensionality")
    if dim is not None and (isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0):
        raise ValueError(f"The embedding identity has an invalid output_dimensionality {dim!r}.")
    if dim is not None and dimension is not None and dim != dimension:
        raise ValueError(f"The embedding identity says {dim}-dimensional vectors, but the saved vectors have "
                         f"{dimension} dimensions.")
    if "embedding-2" in model and mode == "task_type":
        raise ValueError(f"{model} does not accept task_type; its identity must use task_mode 'prefix' or 'none'.")
    if "embedding-2" not in model and mode == "prefix":
        raise ValueError(f"{model} uses task_type, not text prefixes; its identity must use 'task_type' or 'none'.")
    version = info.get("format_version", 1)
    if type(version) is not int or version not in IDENTITY_FORMAT_VERSIONS:
        raise ValueError(f"Unsupported embedding identity format_version {version!r}; re-index the documents.")
    return {"embedding_model": model.strip(), "task_mode": mode, "output_dimensionality": dim, "format_version": version}


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_default(obj: Any):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, tuple)):
        return list(obj)
    raise TypeError(f"Cannot serialise {type(obj).__name__}")


class FAISSVectorStore:
    """Manages vector indexing and retrieval with FAISS."""

    _LEGACY_NAMES = ("document_index_chunks.json", "document_index_embeddings.npy", "document_index_meta.json",
                     "reports.json", "pages.json")

    def __init__(self, index_type: str = "flat"):
        if index_type not in INDEX_TYPES:
            raise ValueError(f"index_type must be one of {INDEX_TYPES}.")
        self.index_type = index_type
        self.index: Optional[faiss.Index] = None
        self.chunks: List[Dict[str, Any]] = []
        self.embeddings: Optional[np.ndarray] = None
        self.dimension: int = 0
        self.index_version: int = 0
        self.embedding_info: Optional[Dict[str, Any]] = None   # model and settings that produced the vectors
        self.loaded_generation: Optional[str] = None           # generation directory restored by load(), if any
        # True when the index was RESTORED without a record of its embedding model (saved by an old version). Queries
        # are then refused unless allow_unverified_queries is set explicitly, because the default model may not be
        # the one that built the vectors.
        self.identity_unknown: bool = False
        self.allow_unverified_queries: bool = False      # increases whenever the indexed content changes (cache key for IDF)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _check_embeddings(embeddings: Any, chunks: List[Dict[str, Any]]) -> np.ndarray:
        if embeddings is None or len(embeddings) == 0 or not chunks:
            raise ValueError("Embeddings and chunks lists cannot be empty.")
        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError(f"Embeddings must be a 2-D array, got {matrix.ndim}-D.")
        if matrix.shape[1] <= 0:
            raise ValueError("Embedding dimension must be positive.")
        if matrix.shape[0] != len(chunks):
            raise ValueError(f"Mismatch between embeddings count ({matrix.shape[0]}) and chunks count ({len(chunks)}).")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Embeddings contain NaN or infinite values.")
        for i, chunk in enumerate(chunks):
            text = chunk.get("text") if isinstance(chunk, dict) else None
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Chunk {i} has empty text; empty chunks must not be indexed.")
        norms = np.linalg.norm(matrix, axis=1)
        if np.any(norms == 0):
            raise ValueError("An embedding has zero norm.")
        if not np.allclose(norms, 1.0, atol=1e-3):
            logger.warning("Embeddings were not unit length; normalizing so inner product equals cosine similarity.")
            matrix = matrix / norms[:, None]
        return np.ascontiguousarray(matrix, dtype=np.float32)

    def _new_index(self, dimension: int) -> faiss.Index:
        return faiss.IndexFlatIP(dimension)        # exact inner product = cosine on unit vectors

    # ------------------------------------------------------------------
    # Building and changing the index
    # ------------------------------------------------------------------

    def build_index(self, embeddings: np.ndarray, chunks: List[Dict[str, Any]],
                    embedding_info: Optional[Dict[str, Any]] = None, allow_unverified: bool = False) -> None:
        """
        Builds a new index from normalized embeddings and the chunks they belong to (replaces any old index).

        embedding_info (the model and settings that produced the vectors) is required: without it nobody can later
        prove which query embedder matches the index. allow_unverified=True is an explicit opt-in for synthetic test
        vectors; such an index is marked identity_unknown and queries are allowed only because the caller asked for it.
        """
        matrix = self._check_embeddings(embeddings, chunks)
        if embedding_info is None and not allow_unverified:
            raise ValueError("An index needs embedding_info (the embedding model and settings that produced the "
                             "vectors). Pass allow_unverified=True only for synthetic test vectors.")
        if embedding_info is not None:
            embedding_info = validate_embedding_info(embedding_info, matrix.shape[1])
        self.embedding_info = dict(embedding_info) if embedding_info else None
        # a rebuilt index starts a new life: its identity flag follows the new vectors, no link to a saved generation
        # (load() and _apply_loaded() set these again for a restored index)
        self.identity_unknown = embedding_info is None
        self.allow_unverified_queries = embedding_info is None and allow_unverified
        self.loaded_generation = None
        self._fingerprint_cache = None
        self.dimension = matrix.shape[1]
        self.index = self._new_index(self.dimension)
        self.index.add(matrix)
        self.embeddings = matrix
        self.chunks = list(chunks)
        self.index_version += 1

    def add_documents(self, embeddings: np.ndarray, chunks: List[Dict[str, Any]],
                      embedding_info: Optional[Dict[str, Any]] = None, allow_unverified: bool = False) -> None:
        """
        Adds chunks to the existing index (or builds it if the store is empty).

        Both the index and the new vectors must record their embedding identity, and the model, task mode and output
        dimensionality must match exactly. If either side is unknown (for example an index saved by version 6), the
        vectors cannot be proven to share one space and the call is refused: re-index everything instead.
        allow_unverified=True skips this check and is meant only for tests with synthetic vectors.
        All checks run before the index is modified.
        """
        if self.index is None:
            self.build_index(embeddings, chunks, embedding_info, allow_unverified=allow_unverified)
            return
        if not allow_unverified:
            if not self.embedding_info:
                raise ValueError("The current index does not record which embedding model built it, so new documents "
                                 "cannot safely be added. Use Replace and re-index all documents.")
            if not embedding_info:
                raise ValueError("The new vectors do not record which embedding model produced them; they cannot be "
                                 "added to an index whose model is known.")
            keys = ("embedding_model", "output_dimensionality", "task_mode")
            if any(self.embedding_info.get(k) != embedding_info.get(k) for k in keys):
                raise ValueError(
                    f"Embedding space mismatch: the index was built with {self.embedding_info}, the new vectors come from "
                    f"{embedding_info}. Re-index all documents with one model.")
        matrix = self._check_embeddings(embeddings, chunks)
        if embedding_info is not None:
            embedding_info = validate_embedding_info(embedding_info, matrix.shape[1])
        if matrix.shape[1] != self.dimension:
            raise ValueError(f"Embedding dimension mismatch: index has {self.dimension}, new vectors have {matrix.shape[1]}.")
        self.index.add(matrix)
        self.embeddings = np.vstack([self.embeddings, matrix])
        self.chunks.extend(chunks)
        self.index_version += 1

    def copy(self) -> "FAISSVectorStore":
        """
        An independent copy (used to build changes on the side and swap them in only on success). The FAISS index is
        rebuilt from the stored vectors instead of being deep-copied: copy.deepcopy of a FAISS index goes through
        FAISS's own serializer, which fails on some FAISS versions.
        """
        twin = FAISSVectorStore(self.index_type)
        twin.embedding_info = dict(self.embedding_info) if self.embedding_info else None
        twin.identity_unknown = self.identity_unknown
        twin.allow_unverified_queries = self.allow_unverified_queries
        twin.index_version = self.index_version
        twin.loaded_generation = None
        twin._fingerprint_cache = None
        if self.index is not None:
            twin.dimension = self.dimension
            twin.embeddings = np.array(self.embeddings, dtype=np.float32, copy=True)
            twin.chunks = [dict(c) for c in self.chunks]
            twin.index = twin._new_index(twin.dimension)
            twin.index.add(twin.embeddings)
        return twin

    def collection_fingerprint(self) -> str:
        """
        Identifies exactly what is indexed: every chunk's document id, source name and a hash of its text, sorted so
        that order does not matter. It therefore changes when a document is added, removed or replaced (even under
        the same file name and without an id) and when the chunking changes (different chunk boundaries give
        different chunk texts). Cached per index_version.
        """
        cached = getattr(self, "_fingerprint_cache", None)
        if cached and cached[0] == self.index_version:
            return cached[1]
        entries = sorted(
            "|".join([str(c.get("document_id") or ""), str(c.get("source") or ""),
                      hashlib.sha256(str(c.get("text", "")).encode("utf-8")).hexdigest()])
            for c in self.chunks)
        value = hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()[:24]
        self._fingerprint_cache = (self.index_version, value)
        return value

    def document_ids(self) -> List[str]:
        """Distinct document_id values in the index, in order of first appearance."""
        seen: List[str] = []
        for c in self.chunks:
            doc_id = c.get("document_id")
            if doc_id and doc_id not in seen:
                seen.append(doc_id)
        return seen

    def remove_document(self, document_id: str) -> int:
        """
        Removes every chunk of one document and rebuilds the index from the stored embeddings. Returns the count
        removed. document_id must be a non-empty string: None would match every chunk that has no id at all.
        """
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("A document can only be removed by a non-empty document_id.")
        if self.index is None:
            return 0
        keep = [i for i, c in enumerate(self.chunks) if c.get("document_id") != document_id]
        removed = len(self.chunks) - len(keep)
        if removed == 0:
            return 0
        if not keep:
            self.index, self.chunks, self.embeddings, self.dimension = None, [], None, 0
            self._reset_identity()
            self.index_version += 1
            return removed
        self.embeddings = np.ascontiguousarray(self.embeddings[keep])
        self.chunks = [self.chunks[i] for i in keep]
        self.index = self._new_index(self.dimension)
        self.index.add(self.embeddings)
        self.index_version += 1
        return removed

    def clear(self) -> None:
        self.index, self.chunks, self.embeddings, self.dimension = None, [], None, 0
        self._reset_identity()
        self.index_version += 1

    def _reset_identity(self) -> None:
        self.embedding_info = None
        self.identity_unknown = False
        self.allow_unverified_queries = False
        self.loaded_generation = None

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> List[Dict[str, Any]]:
        """
        Finds the top_k most similar chunks.

        Args:
            query_embedding: Normalized query vector of shape (1, dimension).
            top_k: Number of chunks to return (must be positive).

        Returns:
            Chunk copies with a 'similarity_score' (cosine similarity), best first.
        """
        if self.index is None or len(self.chunks) == 0:
            raise ValueError("FAISS index is not built. Please upload and index a document first.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        query = np.asarray(query_embedding, dtype=np.float32)
        if query.ndim != 2:
            raise ValueError("Query embedding must be 2D with shape (1, dimension).")
        if query.shape[0] != 1:
            raise ValueError("Query embedding must contain exactly one vector.")
        if query.shape[1] != self.dimension:
            raise ValueError(f"Embedding dimension mismatch: index has {self.dimension}, query has {query.shape[1]}.")
        if not np.all(np.isfinite(query)):
            raise ValueError("Query embedding contains NaN or infinite values.")
        norm = float(np.linalg.norm(query))
        if norm == 0:
            raise ValueError("Query embedding has zero norm.")
        if abs(norm - 1.0) > 1e-3:
            query = query / norm

        effective_k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(np.ascontiguousarray(query), effective_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1 and idx < len(self.chunks):
                chunk_copy = dict(self.chunks[idx])
                chunk_copy["similarity_score"] = float(score)
                results.append(chunk_copy)
        return results

    # ------------------------------------------------------------------
    # Persistence (JSON + npy, no pickle)
    # ------------------------------------------------------------------

    def save(self, directory: str, extras: Optional[Dict[str, Any]] = None) -> str:
        """
        Saves the store as a new generation and makes it current. extras maps a name to JSON-serialisable data
        stored in the same generation (for example {"reports": [...], "pages": [...]}).
        Returns the generation directory.
        """
        if self.index is None:
            raise ValueError("Nothing to save: the index is not built.")
        gen_root = os.path.join(directory, GENERATIONS_DIR)
        os.makedirs(gen_root, exist_ok=True)
        name = f"gen_{max(time.time_ns(), self._last_generation_ns(gen_root) + 1):020d}"   # sortable and strictly increasing
        tmp_dir = os.path.join(gen_root, name + ".partial")
        os.makedirs(tmp_dir)
        try:
            with open(os.path.join(tmp_dir, "chunks.json"), "w", encoding="utf-8") as fh:
                json.dump(self.chunks, fh, default=_json_default, ensure_ascii=False)
            with open(os.path.join(tmp_dir, "embeddings.npy"), "wb") as fh:
                np.save(fh, self.embeddings, allow_pickle=False)
            extra_names = []
            for key, value in (extras or {}).items():
                if not key.isidentifier() or key not in ALLOWED_EXTRAS:
                    raise ValueError(f"Invalid extra name {key!r}; allowed: {sorted(ALLOWED_EXTRAS)}.")
                with open(os.path.join(tmp_dir, f"extra_{key}.json"), "w", encoding="utf-8") as fh:
                    json.dump(value, fh, default=_json_default, ensure_ascii=False)
                extra_names.append(key)
            meta = {
                "format": 2, "index_type": self.index_type, "dimension": self.dimension, "count": len(self.chunks),
                "embedding_info": self.embedding_info, "extras": extra_names,
                "sha256": {f: _sha256(os.path.join(tmp_dir, f))
                           for f in ["chunks.json", "embeddings.npy"] + [f"extra_{k}.json" for k in extra_names]},
            }
            with open(os.path.join(tmp_dir, "metadata.json"), "w", encoding="utf-8") as fh:
                json.dump(meta, fh)
            FAISSVectorStore()._load_generation(tmp_dir)          # verify before publishing
            final_dir = os.path.join(gen_root, name)
            os.replace(tmp_dir, final_dir)
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        pointer_tmp = os.path.join(directory, CURRENT_FILE + ".tmp")
        with open(pointer_tmp, "w", encoding="utf-8") as fh:
            fh.write(name)
        os.replace(pointer_tmp, os.path.join(directory, CURRENT_FILE))    # the single atomic switch
        self._prune(gen_root, keep=name)
        self._retire_legacy(directory)      # the flat-file index is now obsolete and must never be restored again
        self.loaded_generation = final_dir   # sidecars are read from the generation that is now current
        return final_dir

    @staticmethod
    def _last_generation_ns(gen_root: str) -> int:
        stamps = [int(n[4:24]) for n in os.listdir(gen_root) if n.startswith("gen_") and n[4:24].isdigit()]
        return max(stamps, default=0)

    @staticmethod
    def _prune(gen_root: str, keep: str) -> None:
        """Keeps the current generation and the newest older one; removes the rest and abandoned partial saves."""
        names = sorted(n for n in os.listdir(gen_root) if n.startswith("gen_"))
        complete = [n for n in names if not n.endswith(".partial")]
        older = [n for n in complete if n != keep][-(KEEP_GENERATIONS - 1):] if KEEP_GENERATIONS > 1 else []
        for n in names:
            if n != keep and n not in older:
                shutil.rmtree(os.path.join(gen_root, n), ignore_errors=True)

    @staticmethod
    def current_generation(directory: str) -> Optional[str]:
        """Path of the current generation directory, or None."""
        pointer = os.path.join(directory, CURRENT_FILE)
        if not os.path.exists(pointer):
            return None
        with open(pointer, encoding="utf-8") as fh:
            name = fh.read().strip()
        if not name.startswith("gen_") or os.sep in name or "/" in name or ".." in name:
            raise ValueError("The CURRENT pointer of the saved index is invalid.")
        path = os.path.join(directory, GENERATIONS_DIR, name)
        return path if os.path.isdir(path) else None

    def _load_generation(self, gen_dir: str) -> None:
        with open(os.path.join(gen_dir, "metadata.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
        if not isinstance(meta, dict):
            raise ValueError("The saved index metadata is malformed.")
        if type(meta.get("format")) is not int or meta.get("format") not in SUPPORTED_SAVE_FORMATS:
            raise ValueError(f"The saved index uses an unsupported format {meta.get('format')!r}.")
        self._verify_manifest(gen_dir, meta)
        with open(os.path.join(gen_dir, "chunks.json"), encoding="utf-8") as fh:
            chunks = json.load(fh)
        embeddings = np.load(os.path.join(gen_dir, "embeddings.npy"), allow_pickle=False)
        self._apply_loaded(chunks, embeddings, meta)

    @staticmethod
    def _verify_manifest(gen_dir: str, meta: Dict[str, Any]) -> None:
        """
        Every data file of a generation (chunks, embeddings and each listed extra) must have a SHA-256 entry, exist,
        and match it. An incomplete or invalid manifest rejects the whole generation.
        """
        manifest = meta.get("sha256")
        extras = meta.get("extras", [])
        if not isinstance(manifest, dict) or not isinstance(extras, list) or not all(isinstance(e, str) for e in extras):
            raise ValueError("The saved index manifest is missing or malformed.")
        bad = [e for e in extras if not e.isidentifier() or e not in ALLOWED_EXTRAS]   # same rule as save()
        if bad or len(set(extras)) != len(extras):
            raise ValueError(f"The saved index manifest lists invalid extra names: {bad or extras}.")
        root = os.path.realpath(gen_dir)
        for e in extras:                                           # belt and braces: paths must stay inside
            if os.path.dirname(os.path.realpath(os.path.join(gen_dir, f"extra_{e}.json"))) != root:
                raise ValueError(f"The saved index extra '{e}' points outside its generation directory.")
        required = ["chunks.json", "embeddings.npy"] + [f"extra_{e}.json" for e in extras]
        missing = [f for f in required if not isinstance(manifest.get(f), str)]
        if missing:
            raise ValueError(f"The saved index manifest has no checksum for {missing}.")
        for fname in required:
            path = os.path.join(gen_dir, fname)
            if not os.path.isfile(path):
                raise ValueError(f"The saved index file {fname} is missing.")
            if _sha256(path) != manifest[fname]:
                raise ValueError(f"The saved index file {fname} does not match its checksum (mixed or damaged save).")

    def _apply_loaded(self, chunks: Any, embeddings: np.ndarray, meta: Dict[str, Any]) -> None:
        if not isinstance(chunks, list) or embeddings.ndim != 2:
            raise ValueError("The saved index is malformed.")
        for i, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                raise ValueError(f"The saved index is malformed: chunk {i} is not an object.")
            for key in ("document_id", "legacy_document_id", "source", "modality"):
                if chunk.get(key) is not None and not isinstance(chunk.get(key), str):
                    raise ValueError(f"The saved index is malformed: chunk {i} has a non-text '{key}'.")
        if meta.get("count") != len(chunks) or len(chunks) != embeddings.shape[0]:
            raise ValueError(
                f"The saved index is inconsistent: metadata says {meta.get('count')} chunks, the chunk file has "
                f"{len(chunks)} and the embedding file has {embeddings.shape[0]}.")
        if meta.get("dimension") != embeddings.shape[1]:
            raise ValueError(
                f"The saved index is inconsistent: metadata dimension {meta.get('dimension')} but embeddings have {embeddings.shape[1]}.")
        index_type = meta.get("index_type", "flat")
        if index_type not in INDEX_TYPES:
            raise ValueError(f"The saved index has an unsupported index_type {index_type!r}.")
        self.index_type = index_type
        info = meta.get("embedding_info")
        if info is not None:
            # a recorded identity must be well formed and agree with the saved vectors; malformed metadata rejects
            # this saved index (load() then tries an older generation) instead of being trusted or ignored
            info = validate_embedding_info(info, embeddings.shape[1])
        self.build_index(embeddings, chunks, info, allow_unverified=info is None)
        self.identity_unknown = info is None
        self.allow_unverified_queries = False      # a restored index without identity needs an explicit override

    @staticmethod
    def _complete_generations(directory: str) -> List[str]:
        """Complete generation directories, newest first."""
        gen_root = os.path.join(directory, GENERATIONS_DIR)
        if not os.path.isdir(gen_root):
            return []
        names = sorted((n for n in os.listdir(gen_root) if n.startswith("gen_") and not n.endswith(".partial")), reverse=True)
        return [os.path.join(gen_root, n) for n in names if os.path.isdir(os.path.join(gen_root, n))]

    @staticmethod
    def _point_current_to(directory: str, gen_dir: str) -> None:
        pointer_tmp = os.path.join(directory, CURRENT_FILE + ".tmp")
        with open(pointer_tmp, "w", encoding="utf-8") as fh:
            fh.write(os.path.basename(gen_dir))
        os.replace(pointer_tmp, os.path.join(directory, CURRENT_FILE))

    def load(self, directory: str, filename_prefix: str = "document_index") -> bool:
        """
        Restores a saved index. Order: the generation named by CURRENT, then every other complete generation, newest
        first (this also covers a missing or invalid CURRENT), then the version 6 flat file layout.
        The generation actually restored is stored in self.loaded_generation; read its reports and pages with
        load_extra(..., generation=store.loaded_generation) so they always come from the same save. When a fallback
        generation was used, CURRENT is repaired to point at it.
        Returns False when nothing is saved; raises ValueError when saved data exists but none is usable.
        """
        self.loaded_generation = None
        try:
            current = self.current_generation(directory)
        except ValueError as exc:
            logger.warning("%s Searching the saved generations instead.", exc)
            current = None
        candidates = ([current] if current else []) + [g for g in self._complete_generations(directory) if g != current]
        errors = []
        for gen_dir in candidates:
            try:
                self._load_generation(gen_dir)
            except Exception as exc:
                errors.append(f"{os.path.basename(gen_dir)}: {exc}")
                logger.warning("Index generation %s is unusable (%s).", os.path.basename(gen_dir), exc)
                continue
            self.loaded_generation = gen_dir
            if gen_dir != current:
                try:
                    self._point_current_to(directory, gen_dir)
                    logger.warning("Recovered the index from %s and repaired the CURRENT pointer.", os.path.basename(gen_dir))
                except OSError as exc:
                    logger.warning("Recovered the index but could not repair CURRENT: %s", exc)
            return True
        if candidates:
            # Generations exist but none is usable. The flat-file index is never used as a fallback here: it is older
            # than every generation, so restoring it could bring back documents that were removed since.
            raise ValueError("The saved index could not be loaded and must be rebuilt (re-index the documents): "
                             + "; ".join(errors[:3]))

        # legacy flat layout (version 6 and earlier): used only when no generation has ever been saved
        base = os.path.join(directory, filename_prefix)
        paths = [f"{base}_chunks.json", f"{base}_embeddings.npy", f"{base}_meta.json"]
        if not all(os.path.exists(p) for p in paths):
            if os.path.exists(f"{base}_chunks.pkl"):
                logger.warning("Found a legacy pickle index; it is not loaded for safety. Re-index the documents.")
            return False
        try:
            with open(paths[0], encoding="utf-8") as f:
                chunks = json.load(f)
            embeddings = np.load(paths[1], allow_pickle=False)
            with open(paths[2], encoding="utf-8") as f:
                meta = json.load(f)
            if not isinstance(meta, dict):
                raise ValueError("legacy metadata is malformed")
            self._apply_loaded(chunks, embeddings, meta)
        except Exception as exc:
            raise ValueError(f"The saved index could not be loaded: legacy flat index: {exc}") from exc
        return True

    @classmethod
    def load_extra(cls, directory: str, name: str, generation: Optional[str] = None) -> Any:
        """
        Data saved under `name` in the given generation directory (default: the one named by CURRENT), or None when
        missing or unreadable. Pass store.loaded_generation to read the generation that was actually restored.
        """
        if name not in ALLOWED_EXTRAS:
            raise ValueError(f"Unknown extra {name!r}; allowed: {sorted(ALLOWED_EXTRAS)}.")
        try:
            gen_dir = generation or cls.current_generation(directory)
            if not gen_dir:
                return None
            with open(os.path.join(gen_dir, f"extra_{name}.json"), encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    @staticmethod
    def delete_saved(directory: str) -> None:
        """
        Removes everything a later load() could restore: every generation, the pointer, and the older flat-file
        index with its sidecars. Otherwise deleting the last document could bring an old index back on restart.
        """
        pointer = os.path.join(directory, CURRENT_FILE)
        if os.path.exists(pointer):
            os.remove(pointer)
        gen_root = os.path.join(directory, GENERATIONS_DIR)
        if os.path.exists(gen_root):
            shutil.rmtree(gen_root)          # errors are raised, not hidden: a leftover generation could be restored
        FAISSVectorStore._retire_legacy(directory, strict=True)
        leftovers = [p for p in (pointer, gen_root) if os.path.exists(p)]
        leftovers += [n for n in FAISSVectorStore._LEGACY_NAMES if os.path.exists(os.path.join(directory, n))]
        if leftovers:
            raise OSError(f"The saved index could not be fully deleted; these remain and could be restored: {leftovers}")

    @staticmethod
    def _retire_legacy(directory: str, strict: bool = False) -> None:
        """
        Deletes the version 6 flat-file index and its sidecars (they are obsolete once a generation exists).
        strict=True raises when a file cannot be removed; otherwise the failure is logged.
        """
        for name in FAISSVectorStore._LEGACY_NAMES + tuple(n + ".tmp" for n in FAISSVectorStore._LEGACY_NAMES):
            path = os.path.join(directory, name)
            if os.path.isfile(path):
                try:
                    os.remove(path)
                except OSError as exc:
                    if strict:
                        raise
                    logger.warning("Could not remove the obsolete index file %s: %s", path, exc)
