"""Typed LangGraph shared state and structured LLM decision schemas."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

RouteType = Literal["docs", "sql_api", "hybrid"]


class AgentState(TypedDict, total=False):
    """Shared state passed between every node in the LangGraph workflow.

    All fields are JSON-serializable so LangGraph checkpointing and FastAPI SSE/WebSocket
    streaming work cleanly out of the box.
    """

    # Inputs
    question: str
    active_query: str
    metadata_filter: dict[str, Any] | None

    # Routing
    route: RouteType
    route_reasoning: str
    inferred_department: str | None

    # Retrieval & Corrective RAG (CRAG)
    retrieved_chunks: list[dict[str, Any]]
    graded_chunks: list[dict[str, Any]]
    rewrite_count: int
    max_rewrites: int

    # SQL & API Tooling
    tool_outputs: list[dict[str, Any]]
    tools_executed: bool

    # Generation & Self-RAG Hallucination Verification
    draft_answer: str
    final_answer: str
    citations: list[str]
    is_grounded: bool
    verification_feedback: str
    generation_count: int
    max_generations: int

    # Guardrail status (populated in Phase 5)
    blocked: bool
    block_reason: str | None

    # Live execution audit trail (streamed to clients in Phase 4)
    trace_steps: list[dict[str, Any]]


class RouteDecision(BaseModel):
    """Structured output schema for the Query Router node."""

    route: RouteType = Field(
        description=(
            "'docs' for policies/SOPs/runbooks/error-code definitions; "
            "'sql_api' for live customer/order/ticket counts, statuses, or system health; "
            "'hybrid' when answering requires BOTH live DB records AND company policy rules."
        )
    )
    department: Literal["operations", "billing", "engineering", "all"] = Field(
        default="all",
        description="Optional department filter if the question targets a single department.",
    )
    reasoning: str = Field(description="Brief one-sentence justification for the chosen route.")


class DocumentGrade(BaseModel):
    """Structured output schema for the Document Relevance Grader node."""

    relevant: bool = Field(description="True if the chunk helps answer the user's question.")
    reason: str = Field(description="Short justification for relevance or irrelevance.")


class RewrittenQuery(BaseModel):
    """Structured output schema for the Query Rewriter node."""

    rewritten_query: str = Field(
        description="Search-optimized enterprise query using precise policy/technical terms."
    )


class SQLToolPlan(BaseModel):
    """Structured output schema for the SQL/API Tool Agent."""

    sql_query: str | None = Field(
        default=None,
        description="A single read-only SELECT query against customers, orders, or support_tickets.",
    )
    check_service_status: bool = Field(
        default=False,
        description="True if the user is asking about current regional cloud uptime or status.",
    )
    region: str = Field(
        default="us-east-1",
        description="Cloud region to inspect if check_service_status is True.",
    )
    reasoning: str = Field(description="Why this SQL query or API check is needed.")


class GroundingVerdict(BaseModel):
    """Structured output schema for the Hallucination Verifier node."""

    is_grounded: bool = Field(
        description=(
            "True ONLY if every factual claim, dollar figure, policy rule, and ID in the draft "
            "answer is directly supported by the provided document chunks or tool outputs."
        )
    )
    feedback: str = Field(
        description="If not grounded, specify exactly which unsupported claim must be removed or fixed."
    )
