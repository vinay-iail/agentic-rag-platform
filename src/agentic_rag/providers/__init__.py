"""Swappable LLM and Embedding provider factories (Ollama <-> AWS Bedrock)."""

from agentic_rag.providers.embeddings import get_embeddings
from agentic_rag.providers.llm import get_chat_model

__all__ = ["get_chat_model", "get_embeddings"]
