"""Qdrant Hybrid Indexer: stores Dense + BM25 Sparse vectors + Indexed Metadata together."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient, models

from agentic_rag.config import Settings, get_settings
from agentic_rag.ingestion.schemas import DocumentChunk
from agentic_rag.ingestion.sparse import BaseSparseEncoder, FastEmbedBM25Encoder

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"

INDEXED_KEYWORD_FIELDS = ("department", "doc_type", "doc_id", "source")
INDEXED_INTEGER_FIELDS = ("effective_year", "page")


def create_qdrant_client(
    *,
    settings: Settings | None = None,
    in_memory: bool = False,
) -> QdrantClient:
    """Create a QdrantClient connected to Docker/cloud Qdrant or in-memory for tests."""
    if in_memory:
        return QdrantClient(":memory:")
    cfg = settings or get_settings()
    return QdrantClient(url=cfg.qdrant_url, api_key=cfg.qdrant_api_key or None)


class HybridIndexer:
    """Indexes `DocumentChunk` records into Qdrant with dense + BM25 sparse vectors."""

    def __init__(
        self,
        *,
        client: QdrantClient,
        dense_embeddings: Embeddings,
        sparse_encoder: BaseSparseEncoder | None = None,
        collection_name: str | None = None,
    ) -> None:
        self.client = client
        self.dense_embeddings = dense_embeddings
        self.sparse_encoder = sparse_encoder or FastEmbedBM25Encoder()
        self.collection_name = collection_name or get_settings().qdrant_collection

    def ensure_collection(self, dense_dim: int, *, recreate: bool = False) -> None:
        """Create the hybrid Qdrant collection and metadata payload indexes if needed."""
        exists = self.client.collection_exists(self.collection_name)
        if exists and recreate:
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(
                        size=dense_dim,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
            )

            # Create payload indexes for fast metadata pre-filtering on remote Qdrant servers
            if not getattr(self.client, "_client", None).__class__.__name__.startswith("QdrantLocal"):
                for field in INDEXED_KEYWORD_FIELDS:
                    self._try_create_payload_index(field, models.PayloadSchemaType.KEYWORD)
                for field in INDEXED_INTEGER_FIELDS:
                    self._try_create_payload_index(field, models.PayloadSchemaType.INTEGER)

    def _try_create_payload_index(
        self, field_name: str, field_schema: models.PayloadSchemaType
    ) -> None:
        try:
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=field_schema,
            )
        except Exception:
            # In-memory Qdrant evaluates payload filters directly without server-side schema indexes
            pass

    def index_chunks(
        self,
        chunks: list[DocumentChunk],
        *,
        batch_size: int = 32,
        recreate_collection: bool = False,
    ) -> int:
        """Compute dense + BM25 sparse embeddings and upsert all chunks into Qdrant."""
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        dense_vectors = self.dense_embeddings.embed_documents(texts)
        sparse_vectors = self.sparse_encoder.encode_documents(texts)

        dense_dim = len(dense_vectors[0])
        self.ensure_collection(dense_dim=dense_dim, recreate=recreate_collection)

        points = [
            models.PointStruct(
                id=chunk.chunk_id,
                vector={
                    DENSE_VECTOR_NAME: dense_vec,
                    SPARSE_VECTOR_NAME: sparse_vec,
                },
                payload=chunk.to_payload(),
            )
            for chunk, dense_vec, sparse_vec in zip(
                chunks, dense_vectors, sparse_vectors, strict=True
            )
        ]

        for start in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[start : start + batch_size],
                wait=True,
            )

        return len(points)
