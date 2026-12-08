"""Dependency container wiring Providers, Qdrant, SQL/API tools, and LangGraph Orchestrator."""

from __future__ import annotations

from dataclasses import dataclass

from agentic_rag.agents import AgentOrchestrator, EnterpriseOpsAPITool, SafeReadOnlySQLTool
from agentic_rag.config import Settings, get_settings
from agentic_rag.ingestion import (
    FastEmbedBM25Encoder,
    HybridIndexer,
    create_qdrant_client,
)
from agentic_rag.providers import get_chat_model, get_embeddings
from agentic_rag.retrieval import CrossEncoderReranker, HybridRetriever


@dataclass
class PlatformContainer:
    """Holds live platform services so FastAPI endpoints stay thin and easily testable."""

    settings: Settings
    indexer: HybridIndexer
    retriever: HybridRetriever
    sql_tool: SafeReadOnlySQLTool
    orchestrator: AgentOrchestrator

    def close(self) -> None:
        self.sql_tool.dispose()


def build_default_container(
    *,
    settings: Settings | None = None,
    in_memory_qdrant: bool = False,
) -> PlatformContainer:
    """Construct the production/local container from Settings."""
    cfg = settings or get_settings()
    client = create_qdrant_client(settings=cfg, in_memory=in_memory_qdrant)
    embeddings = get_embeddings(settings=cfg)
    sparse = FastEmbedBM25Encoder()
    reranker = CrossEncoderReranker(model_name=cfg.reranker_model)

    indexer = HybridIndexer(
        client=client,
        dense_embeddings=embeddings,
        sparse_encoder=sparse,
        collection_name=cfg.qdrant_collection,
    )
    retriever = HybridRetriever(
        client=client,
        dense_embeddings=embeddings,
        sparse_encoder=sparse,
        reranker=reranker,
        collection_name=cfg.qdrant_collection,
    )
    sql_tool = SafeReadOnlySQLTool(database_url=cfg.database_url)
    llm = get_chat_model(temperature=0.0, settings=cfg)
    orchestrator = AgentOrchestrator(
        llm=llm,
        retriever=retriever,
        sql_tool=sql_tool,
        api_tool=EnterpriseOpsAPITool(),
        use_checkpointer=True,
    )

    return PlatformContainer(
        settings=cfg,
        indexer=indexer,
        retriever=retriever,
        sql_tool=sql_tool,
        orchestrator=orchestrator,
    )
