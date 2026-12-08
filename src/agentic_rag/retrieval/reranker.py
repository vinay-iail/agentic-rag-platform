"""Stage 2 Cross-Encoder Reranker using ONNX (`fastembed.TextCrossEncoder`).

Why Stage 2 Reranking?
Stage 1 (Dense + BM25 + RRF) optimizes for RECALL across thousands of chunks in ~15ms.
Stage 2 reads each (query, chunk) pair jointly through cross-attention layers to
optimize for PRECISION, lifting the truly answer-bearing passage into the top 4-5.
"""

from __future__ import annotations

from typing import Protocol

from agentic_rag.config import get_settings
from agentic_rag.retrieval.schemas import RetrievedChunk


class BaseReranker(Protocol):
    """Protocol for any second-stage reranker."""

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_n: int = 5,
    ) -> list[RetrievedChunk]: ...


class CrossEncoderReranker:
    """ONNX Cross-Encoder reranker (`Xenova/ms-marco-MiniLM-L-6-v2` by default)."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or get_settings().reranker_model
        self._model = None

    def _get_model(self):
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(model_name=self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_n: int = 5,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []

        model = self._get_model()
        documents = [c.text for c in chunks]
        scores = list(model.rerank(query=query, documents=documents))

        scored_chunks = [
            chunk.model_copy(
                update={
                    "rerank_score": float(score),
                    "retrieval_mode": "hybrid_rerank",
                }
            )
            for chunk, score in zip(chunks, scores, strict=True)
        ]
        scored_chunks.sort(key=lambda c: c.rerank_score or float("-inf"), reverse=True)
        return scored_chunks[:top_n]
