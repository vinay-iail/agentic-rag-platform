"""Unified Chat LLM factory supporting local Ollama and AWS Bedrock.

Why a factory?
Every LangGraph node (Router, Grader, Rewriter, SQL Agent, Synthesizer, Verifier)
depends only on LangChain's `BaseChatModel` interface. Switching from Ollama to
AWS Bedrock requires zero changes to agent or retrieval code.
"""

from langchain_core.language_models.chat_models import BaseChatModel

from agentic_rag.config import Settings, get_settings


def get_chat_model(
    *,
    temperature: float = 0.0,
    settings: Settings | None = None,
) -> BaseChatModel:
    """Instantiate the configured chat model.

    We default to temperature=0.0 for deterministic routing, grading, SQL generation,
    and grounded synthesis in enterprise RAG.
    """
    cfg = settings or get_settings()

    if cfg.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            base_url=cfg.ollama_base_url,
            model=cfg.ollama_chat_model,
            temperature=temperature,
        )

    if cfg.llm_provider == "bedrock":
        from langchain_aws import ChatBedrockConverse

        return ChatBedrockConverse(
            model=cfg.bedrock_chat_model_id,
            region_name=cfg.aws_region,
            temperature=temperature,
        )

    raise ValueError(f"Unsupported llm_provider: {cfg.llm_provider!r}")
