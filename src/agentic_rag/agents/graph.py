"""Stateful LangGraph Multi-Agent Workflow Compilation & Orchestrator."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agentic_rag.agents.nodes import AgentNodes
from agentic_rag.agents.state import AgentState
from agentic_rag.agents.tools import EnterpriseOpsAPITool, SafeReadOnlySQLTool
from agentic_rag.guardrails import GuardrailService
from agentic_rag.observability import get_langfuse_callbacks
from agentic_rag.retrieval import HybridRetriever


def _route_after_guardrail(state: AgentState) -> Literal["route_query", "__end__"]:
    if state.get("blocked", False):
        return END
    return "route_query"


def _route_after_router(state: AgentState) -> Literal["retrieve_docs", "run_tools"]:
    if state.get("route") == "sql_api":
        return "run_tools"
    # Both "docs" and "hybrid" start with document retrieval
    return "retrieve_docs"


def _route_after_grader(
    state: AgentState,
) -> Literal["rewrite_query", "run_tools", "synthesize_answer"]:
    graded = state.get("graded_chunks") or []
    rewrite_count = state.get("rewrite_count", 0)
    max_rewrites = state.get("max_rewrites", 2)

    if not graded and rewrite_count < max_rewrites:
        return "rewrite_query"

    if state.get("route") == "hybrid" and not state.get("tools_executed", False):
        return "run_tools"

    return "synthesize_answer"


def _route_after_verifier(state: AgentState) -> Literal["synthesize_answer", "__end__"]:
    if state.get("is_grounded", False):
        return END
    if state.get("generation_count", 1) < state.get("max_generations", 2):
        return "synthesize_answer"
    return END


def build_agent_graph(
    *,
    llm: BaseChatModel,
    retriever: HybridRetriever,
    sql_tool: SafeReadOnlySQLTool,
    api_tool: EnterpriseOpsAPITool | None = None,
    guardrails: GuardrailService | None = None,
    use_checkpointer: bool = False,
):
    """Compile the stateful cyclic LangGraph multi-agent workflow."""
    nodes = AgentNodes(
        llm=llm,
        retriever=retriever,
        sql_tool=sql_tool,
        api_tool=api_tool,
        guardrails=guardrails,
    )

    graph = StateGraph(AgentState)

    graph.add_node("input_guardrail", nodes.input_guardrail)
    graph.add_node("route_query", nodes.route_query)
    graph.add_node("retrieve_docs", nodes.retrieve_docs)
    graph.add_node("grade_documents", nodes.grade_documents)
    graph.add_node("rewrite_query", nodes.rewrite_query)
    graph.add_node("run_tools", nodes.run_tools)
    graph.add_node("synthesize_answer", nodes.synthesize_answer)
    graph.add_node("verify_hallucination", nodes.verify_hallucination)

    graph.add_edge(START, "input_guardrail")
    graph.add_conditional_edges(
        "input_guardrail",
        _route_after_guardrail,
        {"route_query": "route_query", END: END},
    )
    graph.add_conditional_edges(
        "route_query",
        _route_after_router,
        {"retrieve_docs": "retrieve_docs", "run_tools": "run_tools"},
    )

    graph.add_edge("retrieve_docs", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents",
        _route_after_grader,
        {
            "rewrite_query": "rewrite_query",
            "run_tools": "run_tools",
            "synthesize_answer": "synthesize_answer",
        },
    )
    graph.add_edge("rewrite_query", "retrieve_docs")

    graph.add_edge("run_tools", "synthesize_answer")
    graph.add_edge("synthesize_answer", "verify_hallucination")
    graph.add_conditional_edges(
        "verify_hallucination",
        _route_after_verifier,
        {"synthesize_answer": "synthesize_answer", END: END},
    )

    checkpointer = MemorySaver() if use_checkpointer else None
    return graph.compile(checkpointer=checkpointer)


class AgentOrchestrator:
    """High-level facade to execute or stream the LangGraph multi-agent workflow."""

    def __init__(
        self,
        *,
        llm: BaseChatModel,
        retriever: HybridRetriever,
        sql_tool: SafeReadOnlySQLTool,
        api_tool: EnterpriseOpsAPITool | None = None,
        use_checkpointer: bool = True,
    ) -> None:
        self.app = build_agent_graph(
            llm=llm,
            retriever=retriever,
            sql_tool=sql_tool,
            api_tool=api_tool,
            use_checkpointer=use_checkpointer,
        )

    def _build_initial_state(
        self,
        question: str,
        *,
        metadata_filter: dict[str, Any] | None = None,
        max_rewrites: int = 2,
        max_generations: int = 2,
    ) -> AgentState:
        return {
            "question": question,
            "active_query": question,
            "metadata_filter": metadata_filter,
            "rewrite_count": 0,
            "max_rewrites": max_rewrites,
            "generation_count": 0,
            "max_generations": max_generations,
            "retrieved_chunks": [],
            "graded_chunks": [],
            "tool_outputs": [],
            "tools_executed": False,
            "trace_steps": [],
            "citations": [],
            "blocked": False,
        }

    def run(
        self,
        question: str,
        *,
        thread_id: str = "default",
        metadata_filter: dict[str, Any] | None = None,
        callbacks: list[Any] | None = None,
    ) -> AgentState:
        """Execute the full multi-agent workflow synchronously and return final state."""
        state = self._build_initial_state(question, metadata_filter=metadata_filter)
        config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
        active_callbacks = callbacks if callbacks is not None else get_langfuse_callbacks(session_id=thread_id)
        if active_callbacks:
            config["callbacks"] = active_callbacks
        return self.app.invoke(state, config=config)

    async def astream_steps(
        self,
        question: str,
        *,
        thread_id: str = "default",
        metadata_filter: dict[str, Any] | None = None,
        callbacks: list[Any] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream structured per-node state updates asynchronously (for FastAPI SSE/WebSockets)."""
        state = self._build_initial_state(question, metadata_filter=metadata_filter)
        config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
        active_callbacks = callbacks if callbacks is not None else get_langfuse_callbacks(session_id=thread_id)
        if active_callbacks:
            config["callbacks"] = active_callbacks

        async for chunk in self.app.astream(state, config=config, stream_mode="updates"):
            for node_name, node_update in chunk.items():
                latest_trace = (node_update.get("trace_steps") or [{}])[-1]
                yield {
                    "event": "node_update",
                    "node": node_name,
                    "trace": latest_trace,
                    "final_answer": node_update.get("final_answer"),
                    "citations": node_update.get("citations"),
                    "is_grounded": node_update.get("is_grounded"),
                }
