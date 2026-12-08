"""2-Stage Hybrid Retriever: Metadata Pre-Filter -> Dense + BM25 + RRF -> Cross-Encoder Rerank."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient, models

from agentic_rag.config import get_settings
from agentic_rag.ingestion.indexer import DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME
from agentic_rag.ingestion.sparse import BaseSparseEncoder, FastEmbedBM25Encoder
from agentic_rag.retrieval.reranker import BaseReranker, CrossEncoderReranker
from agentic_rag.retrieval.schemas import MetadataFilter, RetrievalMode, RetrievedChunk


class HybridRetriever:
    """Executes Dense, BM25, Hybrid (RRF), or full 2-stage Hybrid + Cross-Encoder retrieval."""

    def __init__(
        self,
        *,
        client: QdrantClient,
        dense_embeddings: Embeddings,
        sparse_encoder: BaseSparseEncoder | None = None,
        reranker: BaseReranker | None = None,
        collection_name: str | None = None,
    ) -> None:
        cfg = get_settings()
        self.client = client
        self.dense_embeddings = dense_embeddings
        self.sparse_encoder = sparse_encoder or FastEmbedBM25Encoder()
        self.reranker = reranker or CrossEncoderReranker(model_name=cfg.reranker_model)
        self.collection_name = collection_name or cfg.qdrant_collection

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rerank",
        metadata_filter: MetadataFilter | None = None,
        top_k: int | None = None,
        top_n: int | None = None,
    ) -> list[RetrievedChunk]:
        """Run the configured retrieval pipeline and return citation-ready chunks.

        - `top_k`: Stage 1 candidate pool size (default: settings.retrieval_top_k = 20)
        - `top_n`: Stage 2 final chunks returned after reranking (default: settings.rerank_top_n = 5)
        """
        cfg = get_settings()
        stage1_limit = top_k or cfg.retrieval_top_k
        final_limit = top_n or cfg.rerank_top_n
        qdrant_filter = metadata_filter.to_qdrant_filter() if metadata_filter else None

        if mode == "dense":
            dense_vec = self.dense_embeddings.embed_query(query)
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=dense_vec,
                using=DENSE_VECTOR_NAME,
                query_filter=qdrant_filter,
                limit=final_limit,
                with_payload=True,
            )
            return self._points_to_chunks(response.points, mode="dense")

        if mode == "bm25":
            sparse_vec = self.sparse_encoder.encode_query(query)
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=sparse_vec,
                using=SPARSE_VECTOR_NAME,
                query_filter=qdrant_filter,
                limit=final_limit,
                with_payload=True,
            )
            return self._points_to_chunks(response.points, mode="bm25")

        # Stage 1 Hybrid: Dense + BM25 executed in parallel and fused via Reciprocal Rank Fusion
        dense_vec = self.dense_embeddings.embed_query(query)
        sparse_vec = self.sparse_encoder.encode_query(query)

        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_vec,
                    using=DENSE_VECTOR_NAME,
                    filter=qdrant_filter,
                    limit=stage1_limit,
                ),
                models.Prefetch(
                    query=sparse_vec,
                    using=SPARSE_VECTOR_NAME,
                    filter=qdrant_filter,
                    limit=stage1_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=stage1_limit if mode == "hybrid_rerank" else final_limit,
            with_payload=True,
        )

        stage1_chunks = self._points_to_chunks(response.points, mode="hybrid")
        if mode == "hybrid" or not stage1_chunks:
            return stage1_chunks[:final_limit]

        # Stage 2: Cross-Encoder reranking over Stage 1 top-K candidates
        return self.reranker.rerank(query, stage1_chunks, top_n=final_limit)

    @staticmethod
    def _points_to_chunks(
        points: list[models.ScoredPoint],
        *,
        mode: RetrievalMode,
    ) -> list[RetrievedChunk]:
        chunks: list[RetrievedChunk] = []
        for point in points:
            payload = point.payload or {}
            source = str(payload.get("source", "unknown"))
            page = int(payload.get("page", 1))
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(payload.get("chunk_id", point.id)),
                    text=str(payload.get("text", "")),
                    source=source,
                    doc_id=str(payload.get("doc_id", "UNKNOWN")),
                    department=str(payload.get("department", "general")),
                    doc_type=str(payload.get("doc_type", "document")),
                    page=page,
                    section=payload.get("section"),
                    citation=str(payload.get("citation", f"[{source}, p. {page}]")),
                    stage1_score=float(point.score),
                    retrieval_mode=mode,
                    metadata={
                        k: v
                        for k, v in payload.items()
                        if k not in {"text", "chunk_id"}
                    },
                )
            )
        return chunks


def format_context_with_citations(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into numbered, citation-tagged blocks for LLM synthesis."""
    if not chunks:
        return "No relevant documents found."

    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        section_note = f" | {chunk.section}" if chunk.section else ""
        header = f"[{idx}] {chunk.citation} ({chunk.doc_id} | dept={chunk.department}{section_note})"
        blocks.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(blocks)
