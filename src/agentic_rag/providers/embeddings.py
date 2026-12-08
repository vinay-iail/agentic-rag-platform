"""Unified Dense Embedding factory supporting Ollama, AWS Bedrock, and FastEmbed ONNX.

Note on vector dimensions:
- Ollama `nomic-embed-text`: 768 dimensions
- AWS Bedrock `amazon.titan-embed-text-v2:0`: 1024 dimensions
- FastEmbed `BAAI/bge-small-en-v1.5`: 384 dimensions

Because dense vector size depends on the embedding model, our Qdrant indexer
dynamically detects vector size on collection creation instead of hardcoding it.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from agentic_rag.config import Settings, get_settings


class FastEmbedDenseAdapter(Embeddings):
    """LangChain Embeddings adapter around local ONNX `fastembed.TextEmbedding`."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(self._model.query_embed(text)).tolist()


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    """Instantiate the configured dense embedding model."""
    cfg = settings or get_settings()

    if cfg.embedding_provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            base_url=cfg.ollama_base_url,
            model=cfg.ollama_embed_model,
        )

    if cfg.embedding_provider == "bedrock":
        from langchain_aws import BedrockEmbeddings

        return BedrockEmbeddings(
            model_id=cfg.bedrock_embed_model_id,
            region_name=cfg.aws_region,
        )

    if cfg.embedding_provider == "fastembed":
        return FastEmbedDenseAdapter(model_name=cfg.fastembed_dense_model)

    raise ValueError(f"Unsupported embedding_provider: {cfg.embedding_provider!r}")
