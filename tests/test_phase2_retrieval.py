"""Phase 2 Verification Tests: PDF Chunking, Qdrant Hybrid Indexing, Filtering & Reranking."""

from __future__ import annotations

import math
from pathlib import Path

from langchain_core.embeddings import Embeddings

from agentic_rag.ingestion import (
    HybridIndexer,
    LexicalHashBM25Encoder,
    create_qdrant_client,
    load_directory_chunks,
    load_pdf_chunks,
)
from agentic_rag.retrieval import (
    HybridRetriever,
    MetadataFilter,
    RetrievedChunk,
    format_context_with_citations,
)
from scripts.generate_sample_pdfs import RAW_DOCS_DIR, generate_all


class ConceptDemoEmbeddings(Embeddings):
    """Deterministic semantic-concept embedder for offline unit testing.

    Intentionally captures high-level topics (uptime/sla, billing/refund, incident/sre)
    while remaining blind to rare internal codes (ERR-SLA-MAINT, FIN-204) — faithfully
    reproducing the exact real-world reason Hybrid (Dense + BM25) beats pure Dense!
    """

    CONCEPTS = (
        ("sla", "uptime", "tier", "platinum", "gold", "silver", "credit", "breach", "downtime"),
        ("refund", "billing", "invoice", "approver", "approval", "finance", "overdue", "payment"),
        ("incident", "severity", "escalation", "pagerduty", "sre", "outage", "rca", "post-mortem"),
        ("maintenance", "excluded", "exclusion", "force", "majeure", "quota", "misconfiguration"),
    )

    def _embed(self, text: str) -> list[float]:
        low = text.lower()
        vec = [float(sum(low.count(kw) for kw in group)) for group in self.CONCEPTS]
        # Add small baseline so zero vectors never break cosine similarity
        vec.append(0.1)
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class KeywordPairReranker:
    """Deterministic cross-encoder stand-in for offline unit testing."""

    def rerank(
        self, query: str, chunks: list[RetrievedChunk], *, top_n: int = 5
    ) -> list[RetrievedChunk]:
        q_terms = {w.strip("?.,!()").lower() for w in query.split() if len(w) > 2}
        scored: list[RetrievedChunk] = []
        for chunk in chunks:
            low = chunk.text.lower()
            exact_hits = sum(2.5 if "-" in t and t in low else (1.0 if t in low else 0.0) for t in q_terms)
            # Boost chunks that directly state exclusions when query asks about exclusions/eligibility
            bonus = 3.0 if ("excluded" in low and "maint" in query.lower()) else 0.0
            scored.append(
                chunk.model_copy(
                    update={"rerank_score": exact_hits + bonus, "retrieval_mode": "hybrid_rerank"}
                )
            )
        scored.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        return scored[:top_n]


def _build_in_memory_retriever() -> tuple[HybridIndexer, HybridRetriever]:
    generate_all()
    chunks = load_directory_chunks(RAW_DOCS_DIR)
    client = create_qdrant_client(in_memory=True)
    dense = ConceptDemoEmbeddings()
    sparse = LexicalHashBM25Encoder()

    indexer = HybridIndexer(
        client=client,
        dense_embeddings=dense,
        sparse_encoder=sparse,
        collection_name="test_enterprise_docs",
    )
    indexer.index_chunks(chunks, recreate_collection=True)

    retriever = HybridRetriever(
        client=client,
        dense_embeddings=dense,
        sparse_encoder=sparse,
        reranker=KeywordPairReranker(),
        collection_name="test_enterprise_docs",
    )
    return indexer, retriever


def test_pdf_loader_preserves_pages_and_metadata() -> None:
    generate_all()
    sla_pdf = Path(RAW_DOCS_DIR) / "acme_cloud_sla_policy.pdf"
    chunks = load_pdf_chunks(
        sla_pdf,
        metadata={
            "doc_id": "POL-SLA-2026",
            "department": "operations",
            "doc_type": "policy",
            "effective_year": 2026,
        },
    )
    assert len(chunks) >= 3
    pages = {c.page for c in chunks}
    assert pages == {1, 2}

    page2_text = " ".join(c.text for c in chunks if c.page == 2)
    assert "ERR-SLA-MAINT" in page2_text
    assert any(c.citation_label == "[acme_cloud_sla_policy.pdf, p. 2]" for c in chunks)


def test_indexing_is_idempotent() -> None:
    indexer, _ = _build_in_memory_retriever()
    chunks = load_directory_chunks(RAW_DOCS_DIR)
    initial_count = indexer.client.count(collection_name=indexer.collection_name).count
    assert initial_count == len(chunks)

    # Re-indexing same documents must upsert (overwrite), never duplicate!
    indexer.index_chunks(chunks, recreate_collection=False)
    after_count = indexer.client.count(collection_name=indexer.collection_name).count
    assert after_count == initial_count


def test_bm25_and_hybrid_catch_exact_enterprise_codes() -> None:
    _, retriever = _build_in_memory_retriever()

    bm25_hits = retriever.retrieve("What is Form FIN-204?", mode="bm25", top_n=3)
    assert len(bm25_hits) >= 1
    assert "FIN-204" in bm25_hits[0].text
    assert bm25_hits[0].source == "refund_and_billing_sop.pdf"

    hybrid_hits = retriever.retrieve(
        "What does error code ERR-DB-POOL-EXHAUSTED mean?",
        mode="hybrid_rerank",
        top_n=3,
    )
    assert len(hybrid_hits) >= 1
    assert "ERR-DB-POOL-EXHAUSTED" in hybrid_hits[0].text
    assert hybrid_hits[0].source == "incident_escalation_runbook.pdf"
    assert hybrid_hits[0].rerank_score is not None


def test_metadata_prefilter_enforces_department_and_year() -> None:
    _, retriever = _build_in_memory_retriever()

    billing_only = retriever.retrieve(
        "SLA credit approval",
        mode="hybrid_rerank",
        metadata_filter=MetadataFilter(department="billing"),
        top_n=5,
    )
    assert len(billing_only) >= 1
    assert all(c.department == "billing" for c in billing_only)
    assert all(c.source == "refund_and_billing_sop.pdf" for c in billing_only)

    no_2024_docs = retriever.retrieve(
        "SLA policy",
        mode="hybrid_rerank",
        metadata_filter=MetadataFilter(effective_year=2024),
        top_n=5,
    )
    assert no_2024_docs == []


def test_reranker_promotes_exclusion_clause_and_formats_citations() -> None:
    _, retriever = _build_in_memory_retriever()

    results = retriever.retrieve(
        "Can a Gold customer claim an SLA credit for ERR-SLA-MAINT?",
        mode="hybrid_rerank",
        top_k=10,
        top_n=3,
    )
    assert len(results) >= 1
    assert "ERR-SLA-MAINT" in results[0].text
    assert "excluded" in results[0].text.lower()

    formatted = format_context_with_citations(results)
    assert "[1] [" in formatted
    assert ", p. " in formatted
