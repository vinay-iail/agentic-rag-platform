"""Typed application configuration using Pydantic Settings.

Why Pydantic Settings?
- Single source of truth for environment variables (.env or ECS task secrets).
- Fails fast on startup if a required setting has the wrong type or invalid value.
- Makes swapping between local Ollama and AWS Bedrock a 1-line env change.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_env: Literal["development", "staging", "production"] = "development"
    log_level: str = "INFO"

    # Provider toggles (Dependency Inversion: business logic never hardcodes a vendor)
    llm_provider: Literal["ollama", "bedrock"] = "ollama"
    embedding_provider: Literal["ollama", "bedrock", "fastembed"] = "ollama"

    # Ollama (Local zero-cost dev)
    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "qwen2.5:7b"
    ollama_embed_model: str = "nomic-embed-text"

    # FastEmbed local ONNX dense embeddings (optional standalone zero-daemon mode)
    fastembed_dense_model: str = "BAAI/bge-small-en-v1.5"

    # AWS Bedrock & S3 (Production swap-in)
    aws_region: str = "us-east-1"
    bedrock_chat_model_id: str = "anthropic.claude-3-5-sonnet-20241022-v2:0"
    bedrock_embed_model_id: str = "amazon.titan-embed-text-v2:0"
    s3_documents_bucket: str = "agentic-rag-enterprise-docs"

    # Qdrant Hybrid Vector + Sparse/BM25 Store
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "enterprise_docs"

    # Cross-Encoder Reranker & Retrieval Tuning
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    retrieval_top_k: int = Field(default=20, ge=1, le=100)
    rerank_top_n: int = Field(default=5, ge=1, le=20)

    # Relational Database (PostgreSQL in Docker/AWS, SQLite fallback for local tests)
    database_url: str = f"sqlite:///{PROJECT_ROOT / 'data' / 'enterprise_ops.db'}"

    # LangFuse Observability (Phase 5)
    langfuse_enabled: bool = False
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    # Paths
    raw_docs_dir: Path = PROJECT_ROOT / "data" / "raw_docs"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
