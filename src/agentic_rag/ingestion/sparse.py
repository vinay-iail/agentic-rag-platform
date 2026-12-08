"""BM25 Sparse Vector encoders for Qdrant hybrid search.

Why BM25 sparse vectors in Qdrant?
Qdrant stores a named sparse vector ("bm25") with `Modifier.IDF` alongside the
named dense vector ("dense"). That means one database handles:
  1. Semantic vector similarity (Dense)
  2. Exact keyword/code BM25 scoring (Sparse + IDF)
  3. Structured metadata pre-filtering
  4. Native server-side Reciprocal Rank Fusion (RRF)
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Protocol

from qdrant_client import models

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
        "have", "in", "is", "it", "of", "on", "or", "that", "the", "to", "was",
        "were", "will", "with",
    }
)


class BaseSparseEncoder(Protocol):
    """Protocol for any BM25/sparse text encoder producing Qdrant SparseVectors."""

    def encode_documents(self, texts: list[str]) -> list[models.SparseVector]: ...

    def encode_query(self, query: str) -> models.SparseVector: ...


class FastEmbedBM25Encoder:
    """Production BM25 sparse encoder backed by `fastembed` (`Qdrant/bm25`)."""

    def __init__(self, model_name: str = "Qdrant/bm25") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from fastembed import SparseTextEmbedding

            self._model = SparseTextEmbedding(model_name=self.model_name)
        return self._model

    def encode_documents(self, texts: list[str]) -> list[models.SparseVector]:
        model = self._get_model()
        vectors: list[models.SparseVector] = []
        for emb in model.embed(texts):
            vectors.append(
                models.SparseVector(
                    indices=emb.indices.tolist(),
                    values=emb.values.tolist(),
                )
            )
        return vectors

    def encode_query(self, query: str) -> models.SparseVector:
        model = self._get_model()
        emb = next(model.query_embed(query))
        return models.SparseVector(
            indices=emb.indices.tolist(),
            values=emb.values.tolist(),
        )


class LexicalHashBM25Encoder:
    """Zero-download deterministic BM25-TF sparse encoder for fast offline unit tests.

    Preserves exact hyphenated enterprise codes (e.g. `ERR-SLA-MAINT`, `FIN-204`)
    as single tokens AND individual sub-tokens, then lets Qdrant's `Modifier.IDF`
    apply corpus-wide Inverse Document Frequency weighting automatically.
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75, avg_dl: float = 80.0) -> None:
        self.k1 = k1
        self.b = b
        self.avg_dl = avg_dl

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        tokens: list[str] = []
        for match in TOKEN_RE.findall(text.lower()):
            if match in STOPWORDS:
                continue
            tokens.append(match)
            # Also emit sub-tokens for hyphenated codes (e.g. "err-sla-maint" -> "err", "sla", "maint")
            if "-" in match:
                for part in match.split("-"):
                    if part and part not in STOPWORDS:
                        tokens.append(part)
        return tokens

    @staticmethod
    def _token_to_id(token: str) -> int:
        # Deterministic 31-bit positive integer index
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
        return int.from_bytes(digest, "big") & 0x7FFFFFFF

    def _encode_tf(self, text: str, *, is_query: bool) -> models.SparseVector:
        tokens = self._tokenize(text)
        if not tokens:
            return models.SparseVector(indices=[], values=[])

        counts = Counter(tokens)
        dl = len(tokens)
        index_to_weight: dict[int, float] = {}

        for tok, tf in counts.items():
            idx = self._token_to_id(tok)
            if is_query:
                weight = 1.0 + math.log(1.0 + tf)
            else:
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                weight = (tf * (self.k1 + 1.0)) / denom
            # Keep max weight on rare hash collision
            index_to_weight[idx] = max(index_to_weight.get(idx, 0.0), float(weight))

        sorted_items = sorted(index_to_weight.items())
        return models.SparseVector(
            indices=[i for i, _ in sorted_items],
            values=[w for _, w in sorted_items],
        )

    def encode_documents(self, texts: list[str]) -> list[models.SparseVector]:
        return [self._encode_tf(t, is_query=False) for t in texts]

    def encode_query(self, query: str) -> models.SparseVector:
        return self._encode_tf(query, is_query=True)
