"""Interactive Phase 2 Demo: Watch Dense vs BM25 vs Hybrid+Rerank side-by-side!

Run with:
    python scripts/ingest_and_query_demo.py --in-memory --provider fastembed
Or once Docker Qdrant + Ollama are running:
    python scripts/ingest_and_query_demo.py
"""

from __future__ import annotations

import argparse

from agentic_rag.config import Settings, get_settings
from agentic_rag.ingestion import (
    FastEmbedBM25Encoder,
    HybridIndexer,
    create_qdrant_client,
    load_directory_chunks,
)
from agentic_rag.providers import get_embeddings
from agentic_rag.retrieval import (
    CrossEncoderReranker,
    HybridRetriever,
    MetadataFilter,
)

DEMO_QUERIES: list[tuple[str, MetadataFilter | None]] = [
    ("Can a Gold customer claim an SLA credit if the outage had error code ERR-SLA-MAINT?", None),
    ("Which form and approver are needed for a $1,800 service credit?", MetadataFilter(department="billing")),
    ("Do we get money back if servers go down during a production outage?", None),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Hybrid Retrieval + Reranking Demo")
    parser.add_argument(
        "--in-memory",
        action="store_true",
        help="Use Qdrant in-memory instead of connecting to Docker Qdrant at QDRANT_URL",
    )
    parser.add_argument(
        "--provider",
        choices=["ollama", "bedrock", "fastembed"],
        default=None,
        help="Override EMBEDDING_PROVIDER (use 'fastembed' for zero-Ollama standalone ONNX demo)",
    )
    args = parser.parse_args()

    base = get_settings()
    cfg = Settings(
        embedding_provider=args.provider or base.embedding_provider,
    )

    print(f"[1/3] Loading PDFs from {cfg.raw_docs_dir}...")
    chunks = load_directory_chunks(cfg.raw_docs_dir)
    print(f"      Extracted {len(chunks)} chunks across {len({c.source for c in chunks})} PDFs.")

    print(
        f"[2/3] Indexing into Qdrant ({'in-memory' if args.in_memory else cfg.qdrant_url}) "
        f"using dense={cfg.embedding_provider} + sparse=Qdrant/bm25..."
    )
    client = create_qdrant_client(settings=cfg, in_memory=args.in_memory)
    dense = get_embeddings(settings=cfg)
    sparse = FastEmbedBM25Encoder()

    indexer = HybridIndexer(
        client=client,
        dense_embeddings=dense,
        sparse_encoder=sparse,
        collection_name=cfg.qdrant_collection,
    )
    count = indexer.index_chunks(chunks, recreate_collection=True)
    print(f"      Indexed {count} hybrid points (dense + BM25 sparse + metadata).")

    retriever = HybridRetriever(
        client=client,
        dense_embeddings=dense,
        sparse_encoder=sparse,
        reranker=CrossEncoderReranker(model_name=cfg.reranker_model),
        collection_name=cfg.qdrant_collection,
    )

    print("\n[3/3] Comparing Retrieval Modes Side-by-Side (Top 2 results each):\n" + "=" * 78)
    for query, mfilter in DEMO_QUERIES:
        filter_desc = f" | Filter: {mfilter.model_dump(exclude_none=True)}" if mfilter else ""
        print(f"\nQUERY: {query}{filter_desc}")
        print("-" * 78)
        for mode in ("dense", "bm25", "hybrid_rerank"):
            results = retriever.retrieve(query, mode=mode, metadata_filter=mfilter, top_k=12, top_n=2)
            print(f"  Mode = {mode.upper()}")
            for rank, hit in enumerate(results, start=1):
                snippet = hit.text.replace("\n", " ")[:115]
                score_str = (
                    f"stage1={hit.stage1_score:.4f}, rerank={hit.rerank_score:.4f}"
                    if hit.rerank_score is not None
                    else f"score={hit.stage1_score:.4f}"
                )
                print(f"    #{rank} {hit.citation} ({score_str}) -> {snippet}...")


if __name__ == "__main__":
    main()
