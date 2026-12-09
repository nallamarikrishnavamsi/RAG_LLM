"""
services/reranker_service.py

Second-stage reranking of the candidates returned by FAISS.

RerankerService is a hand-weighted hybrid heuristic, NOT a learned reranker and not a cross-encoder.
Before scoring, repeated candidates are dropped (dedupe_candidates). Equal scores are ordered by dense similarity
and then by FAISS rank, so the ranking is deterministic.

Final score = w_dense * dense + w_cov * coverage + w_bm25 * bm25 + w_phrase * phrase, where

  dense     FAISS cosine similarity, clipped to [0, 1] so it lives on the same scale as the lexical features
  coverage  IDF-weighted share of the query terms that occur in the chunk (rare terms count more)
  bm25      BM25-style term score with term-frequency saturation (repeating a word helps less and less)
  phrase    share of adjacent query word pairs found in the chunk, or 1.0 if the whole query occurs

Terms are lower-cased, stop words removed and lightly stemmed (plural and common verb endings), so
"embeddings" matches "embedding". IDF comes from the whole indexed collection when it is supplied
(build_idf), otherwise from the candidate pool. The default weights (0.5, 0.3, 0.1, 0.1) are an
untuned starting point.
"""

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

STOP_WORDS = {
    "a", "an", "the", "in", "on", "of", "to", "for", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did", "and", "or",
    "but", "what", "which", "who", "whom", "this", "that", "these", "those", "how",
    "why", "can", "could", "would", "should", "it", "its", "with", "as", "by", "at",
    "from", "into", "about", "than", "then", "there", "their", "they", "them", "also",
}

DEFAULT_WEIGHTS = {"dense": 0.5, "coverage": 0.3, "bm25": 0.1, "phrase": 0.1}
_BM25_K1 = 1.5
_BM25_B = 0.75


def stem(token: str) -> str:
    """A small suffix stripper (plural s/es, -ing, -ed, -ly). Good enough for matching, not a linguistic stemmer."""
    if len(token) <= 3 or token.isdigit():
        return token
    for suffix, minimum in (("ies", 3), ("sses", 2), ("ing", 4), ("ed", 4), ("ly", 4), ("es", 4), ("s", 3)):
        if token.endswith(suffix) and len(token) - len(suffix) >= minimum:
            base = token[: -len(suffix)]
            if suffix == "ies":
                return base + "y"
            if suffix == "sses":
                return base + "ss"
            if token.endswith("ss"):
                return token
            if suffix in ("ing", "ed") and len(base) > 3 and base[-1] == base[-2] and base[-1] not in "aeiouslz":
                return base[:-1]          # running -> run, stopped -> stop
            return base
    return token


def _text_of(chunk: Dict[str, Any]) -> str:
    """The chunk text, or "" when it is missing or not a string (such a chunk then scores on dense similarity only)."""
    text = chunk.get("text") if isinstance(chunk, dict) else None
    return text if isinstance(text, str) else ""


def _identity(chunk: Dict[str, Any]) -> Optional[tuple]:
    doc = chunk.get("document_id") or chunk.get("source")
    key = chunk.get("chunk_key")
    if key:
        return ("key", doc, key)
    if chunk.get("chunk_id") is not None:
        return ("id", doc, chunk.get("chunk_id"))
    return None


def dedupe_candidates(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Drops repeated candidates and keeps the first (best dense-ranked) occurrence of each. Two candidates are the same
    when they are the same chunk (same document and chunk_key, or chunk_id) or have identical text after collapsing
    whitespace and case. Applied to the candidate pool of BOTH the dense-only and the reranked pipeline (see
    RAGService.retrieve), so neither wastes a final slot on a copy and the comparison stays fair.
    """
    seen_ids, seen_texts, out = set(), set(), []
    for chunk in candidates:
        ident = _identity(chunk)
        norm = " ".join(_text_of(chunk).lower().split())
        if (ident is not None and ident in seen_ids) or (norm and norm in seen_texts):
            continue
        if ident is not None:
            seen_ids.add(ident)
        if norm:
            seen_texts.add(norm)
        out.append(chunk)
    return out


def _sort_scored(scored: List[Dict[str, Any]]) -> None:
    """Best first. Ties are broken by dense similarity, then by the original candidate position: fully deterministic."""
    order = sorted(range(len(scored)), key=lambda i: (-scored[i]["rerank_score"],
                                                      -float(scored[i].get("similarity_score", 0.0) or 0.0), i))
    scored[:] = [scored[i] for i in order]


def _terms(text: str, drop_stop: bool = True) -> List[str]:
    tokens = re.findall(r"\b\w+\b", text.lower())
    if drop_stop:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    return [stem(t) for t in tokens]


class RerankerService:
    """Hybrid lexical plus dense reranker for candidate chunks."""

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights:
            unknown = set(weights) - set(DEFAULT_WEIGHTS)
            if unknown:
                raise ValueError(f"Unknown weight(s): {sorted(unknown)}")
            for name, value in weights.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"Weight '{name}' must be a finite number, got {value!r}.")
            self.weights.update({k: float(v) for k, v in weights.items()})
        if any(w < 0 for w in self.weights.values()):
            raise ValueError("Weights must not be negative.")
        total = sum(self.weights.values())
        if total <= 0:
            raise ValueError("At least one weight must be positive.")
        if abs(total - 1.0) > 1e-9:
            # custom weights are rescaled so the final score keeps the same 0 to 1 scale
            self.weights = {k: v / total for k, v in self.weights.items()}

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Lowercase alphanumeric words."""
        return re.findall(r"\b\w+\b", text.lower())

    @staticmethod
    def average_length(texts: Sequence[str]) -> Optional[float]:
        """Mean number of (stemmed, stop-word-free) terms per text; None when there is no text."""
        if not texts:
            return None
        return (sum(len(_terms(t)) for t in texts) / len(texts)) or None

    @staticmethod
    def build_idf(texts: Sequence[str]) -> Dict[str, float]:
        """BM25-style inverse document frequency for every (stemmed) term of a collection of texts."""
        n = len(texts)
        df: Counter = Counter()
        for text in texts:
            df.update(set(_terms(text)))
        return {t: math.log(1.0 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    @staticmethod
    def _check_idf(idf: Any) -> None:
        if idf is None:
            return
        if not isinstance(idf, dict):
            raise ValueError("idf must be a dict of term weights.")
        for term, value in idf.items():
            if not isinstance(term, str) or isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid idf entry {term!r}: {value!r} (keys must be strings, values finite and >= 0).")

    def score_chunk(
        self,
        query: str,
        chunk_text: str,
        initial_score: float,
        idf: Optional[Dict[str, float]] = None,
        avg_len: Optional[float] = None,
    ) -> float:
        """Reranking score of one (query, chunk) pair; higher is more relevant."""
        if isinstance(initial_score, bool) or not isinstance(initial_score, (int, float)) or not math.isfinite(initial_score):
            raise ValueError(f"initial_score must be a finite number, got {initial_score!r}.")
        if avg_len is not None and (isinstance(avg_len, bool) or not isinstance(avg_len, (int, float))
                                    or not math.isfinite(avg_len) or avg_len <= 0):
            raise ValueError(f"avg_len must be a positive finite number, got {avg_len!r}.")
        if not -1.0 - 1e-6 <= initial_score <= 1.0 + 1e-6:
            raise ValueError(f"initial_score must be a cosine similarity in [-1, 1], got {initial_score}.")
        if not isinstance(query, str) or not isinstance(chunk_text, str):
            raise ValueError("query and chunk_text must be strings.")
        self._check_idf(idf)
        return self._score(query, chunk_text, initial_score, idf, avg_len)

    def _score(self, query: str, chunk_text: str, initial_score: float, idf: Optional[Dict[str, float]],
               avg_len: Optional[float]) -> float:
        """The scoring itself, without input checks (rerank() validates its inputs once for all candidates)."""
        dense = min(1.0, max(0.0, float(initial_score)))
        q_terms = _terms(query)
        c_all = _terms(chunk_text, drop_stop=False)
        if not q_terms or not c_all:
            return self.weights["dense"] * dense

        c_terms = [t for t in c_all if t not in STOP_WORDS]
        c_set = set(c_terms)
        q_set = list(dict.fromkeys(q_terms))

        def weight(term: str) -> float:
            return idf.get(term, 1.0) if idf else 1.0

        total_w = sum(weight(t) for t in q_set) or 1.0
        coverage = sum(weight(t) for t in q_set if t in c_set) / total_w

        tf = Counter(c_terms)
        length = max(1, len(c_terms))
        avg = avg_len or length
        norm = _BM25_K1 * (1 - _BM25_B + _BM25_B * length / avg)
        bm25_raw = sum(weight(t) * tf[t] * (_BM25_K1 + 1) / (tf[t] + norm) for t in q_set if tf[t])
        bm25 = min(1.0, bm25_raw / (total_w * (_BM25_K1 + 1)) * 2.0)

        phrase = 0.0
        q_seq = [stem(t) for t in re.findall(r"\b\w+\b", query.lower())]
        c_seq = [stem(t) for t in re.findall(r"\b\w+\b", chunk_text.lower())]
        c_pairs = set(zip(c_seq, c_seq[1:]))
        q_pairs = [p for p in zip(q_seq, q_seq[1:]) if not (p[0] in STOP_WORDS and p[1] in STOP_WORDS)]
        if q_pairs:
            phrase = sum(1 for p in q_pairs if p in c_pairs) / len(q_pairs)
        if len(q_seq) >= 2 and self._contains_sequence(c_seq, q_seq):
            phrase = 1.0

        w = self.weights
        return float(w["dense"] * dense + w["coverage"] * coverage + w["bm25"] * bm25 + w["phrase"] * phrase)

    @staticmethod
    def _contains_sequence(haystack: List[str], needle: List[str]) -> bool:
        n = len(needle)
        return any(haystack[i: i + n] == needle for i in range(len(haystack) - n + 1))

    def rerank(
        self,
        query: str,
        candidate_chunks: List[Dict[str, Any]],
        final_k: int = 4,
        idf: Optional[Dict[str, float]] = None,
        avg_len: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Reranks candidates and returns the best final_k with a 'rerank_score' field.

        Args:
            query: The (rewritten) search query.
            candidate_chunks: Candidates from FAISS, each with 'similarity_score'.
            final_k: Number of chunks to keep.
            idf: Optional term weights for the whole collection (see build_idf). Defaults to the candidate pool.
            avg_len: Optional average chunk length (in terms) of the whole collection, for BM25 length normalisation
                (see average_length). Defaults to the candidate pool, which is only a rough stand-in.
        """
        if not candidate_chunks:
            return []
        if not isinstance(final_k, int) or isinstance(final_k, bool) or final_k <= 0:
            raise ValueError("final_k must be a positive integer.")
        candidate_chunks = dedupe_candidates(candidate_chunks)
        if idf is None:
            idf = self.build_idf([_text_of(c) for c in candidate_chunks])
        self._check_idf(idf)
        for i, chunk in enumerate(candidate_chunks):
            score = chunk.get("similarity_score", 0.0)
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
                raise ValueError(f"Candidate {i} has an invalid similarity_score {score!r}.")
        if avg_len is None:
            avg_len = self.average_length([_text_of(c) for c in candidate_chunks])
        elif isinstance(avg_len, bool) or not isinstance(avg_len, (int, float)) or not math.isfinite(avg_len) or avg_len <= 0:
            raise ValueError(f"avg_len must be a positive finite number, got {avg_len!r}.")

        scored = []
        for chunk in candidate_chunks:
            copy = dict(chunk)
            copy["rerank_score"] = self._score(query, _text_of(copy), copy.get("similarity_score", 0.0), idf, avg_len)
            scored.append(copy)
        _sort_scored(scored)
        return scored[: min(final_k, len(scored))]
