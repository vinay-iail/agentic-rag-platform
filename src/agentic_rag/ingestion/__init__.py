"""Phase 2 Ingestion Pipeline: PDF parsing, chunking, BM25 encoding, and Qdrant hybrid indexing."""

from agentic_rag.ingestion.indexer import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    HybridIndexer,
    create_qdrant_client,
)
from agentic_rag.ingestion.pdf_loader import (
    clean_page_text,
    load_directory_chunks,
    load_pdf_chunks,
    split_text_recursive,
)
from agentic_rag.ingestion.s3_loader import S3DocumentLoader
from agentic_rag.ingestion.schemas import DocumentChunk, make_chunk_id
from agentic_rag.ingestion.sparse import (
    BaseSparseEncoder,
    FastEmbedBM25Encoder,
    LexicalHashBM25Encoder,
)

__all__ = [
    "BaseSparseEncoder",
    "DENSE_VECTOR_NAME",
    "DocumentChunk",
    "FastEmbedBM25Encoder",
    "HybridIndexer",
    "LexicalHashBM25Encoder",
    "S3DocumentLoader",
    "SPARSE_VECTOR_NAME",
    "clean_page_text",
    "create_qdrant_client",
    "load_directory_chunks",
    "load_pdf_chunks",
    "make_chunk_id",
    "split_text_recursive",
]
