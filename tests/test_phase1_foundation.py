"""Phase 1 Verification Tests: Config, Swappable Providers, Sample PDFs, and Seeded DB."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
from sqlalchemy import create_engine, text

from agentic_rag.config import Settings
from agentic_rag.providers import get_chat_model, get_embeddings
from scripts.generate_sample_pdfs import RAW_DOCS_DIR, generate_all
from scripts.seed_db import seed_database


def test_settings_defaults_to_ollama() -> None:
    cfg = Settings(_env_file=None)
    assert cfg.llm_provider == "ollama"
    assert cfg.embedding_provider == "ollama"
    assert cfg.retrieval_top_k == 20
    assert cfg.rerank_top_n == 5


def test_provider_factory_returns_ollama() -> None:
    cfg = Settings(_env_file=None, llm_provider="ollama", embedding_provider="ollama")
    llm = get_chat_model(settings=cfg)
    embedder = get_embeddings(settings=cfg)
    assert llm.__class__.__name__ == "ChatOllama"
    assert embedder.__class__.__name__ == "OllamaEmbeddings"


def test_provider_factory_switches_to_bedrock() -> None:
    """Verify 1-line env toggle switches cleanly to AWS Bedrock without touching app code."""
    cfg = Settings(_env_file=None, llm_provider="bedrock", embedding_provider="bedrock")
    llm = get_chat_model(settings=cfg)
    embedder = get_embeddings(settings=cfg)
    assert llm.__class__.__name__ == "ChatBedrockConverse"
    assert embedder.__class__.__name__ == "BedrockEmbeddings"


def test_sample_pdfs_generated_with_multiple_pages() -> None:
    manifest = generate_all()
    assert len(manifest) == 3

    manifest_file = RAW_DOCS_DIR / "metadata_manifest.json"
    assert manifest_file.exists()
    loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert {d["doc_id"] for d in loaded} == {"POL-SLA-2026", "SOP-FIN-2026", "RUN-ENG-2026"}

    for item in manifest:
        pdf_path = RAW_DOCS_DIR / item["filename"]
        assert pdf_path.exists()
        with pymupdf.open(pdf_path) as doc:
            assert len(doc) >= 2, f"Expected multi-page PDF for {item['filename']}"
            full_text = "\n".join(page.get_text() for page in doc)
            assert len(full_text) > 500


def test_database_seeding_and_cross_reference_integrity(tmp_path: Path) -> None:
    db_file = tmp_path / "test_ops.db"
    db_url = f"sqlite:///{db_file}"
    counts = seed_database(db_url)
    assert counts == {"customers": 4, "orders": 4, "support_tickets": 5}

    engine = create_engine(db_url, future=True)
    with engine.connect() as conn:
        row = conn.execute(
            text(
                """
                SELECT c.company_name, c.tier, c.mrr_usd, t.error_code, t.response_minutes
                FROM support_tickets t
                JOIN customers c ON c.customer_id = t.customer_id
                WHERE t.ticket_id = 'TKT-9012'
                """
            )
        ).one()
        assert row.company_name == "Acme FinTech Corp"
        assert row.tier == "Gold"
        assert row.mrr_usd == 12000.0
        assert row.error_code == "ERR-DB-POOL-EXHAUSTED"
        assert row.response_minutes == 94
    engine.dispose()
