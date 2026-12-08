"""Phase 3 Verification Tests: LangGraph Multi-Agent Orchestration, CRAG, SQL/API Tools & Self-RAG."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from pydantic import BaseModel

from agentic_rag.agents import (
    AgentOrchestrator,
    DocumentGrade,
    EnterpriseOpsAPITool,
    GroundingVerdict,
    RewrittenQuery,
    RouteDecision,
    SafeReadOnlySQLTool,
    SQLToolPlan,
    UnsafeSQLError,
    validate_read_only_sql,
)
from scripts.seed_db import seed_database
from tests.test_phase2_retrieval import _build_in_memory_retriever


class ScriptedChatModel:
    """Deterministic test double implementing `with_structured_output` and `invoke`."""

    def __init__(self, handlers: dict[str, Any]) -> None:
        self.handlers = handlers
        self.calls: list[str] = []

    def with_structured_output(self, schema: type[BaseModel]):
        parent = self

        class _StructuredRunner:
            def invoke(self, messages: list[BaseMessage]) -> BaseModel:
                name = schema.__name__
                parent.calls.append(name)
                handler = parent.handlers[name]
                if callable(handler):
                    return handler(messages)
                return handler

        return _StructuredRunner()

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        self.calls.append("generate")
        handler = self.handlers["generate"]
        text = handler(messages) if callable(handler) else handler
        return AIMessage(content=text)


def test_read_only_sql_validator_blocks_unsafe_queries() -> None:
    safe = validate_read_only_sql("SELECT ticket_id, severity FROM support_tickets")
    assert safe.endswith("LIMIT 50")

    for bad_sql in (
        "DROP TABLE customers",
        "DELETE FROM support_tickets WHERE ticket_id = 'TKT-9012'",
        "UPDATE customers SET mrr_usd = 0",
        "INSERT INTO customers VALUES ('x', 'y', 'Gold', 1, 'current', 'a')",
        "SELECT * FROM customers; DROP TABLE orders;",
        "PRAGMA table_info(customers)",
    ):
        with pytest.raises(UnsafeSQLError):
            validate_read_only_sql(bad_sql)


def test_enterprise_ops_api_tools() -> None:
    # Qualifying Gold breach: TKT-9012 (94 min > 60 min -> 15% of $12,000 = $1,800 -> VP Finance, FIN-204)
    res_gold = EnterpriseOpsAPITool.calculate_sla_credit(
        tier="Gold",
        mrr_usd=12000.0,
        error_code="ERR-DB-POOL-EXHAUSTED",
        response_minutes=94,
    )
    assert res_gold["data"]["eligible"] is True
    assert res_gold["data"]["credit_usd"] == 1800.0
    assert res_gold["data"]["required_approver"] == "VP of Finance"
    assert res_gold["data"]["required_form"] == "FIN-204"

    # Excluded scheduled maintenance: TKT-9015 (ERR-SLA-MAINT -> $0 credit)
    res_maint = EnterpriseOpsAPITool.calculate_sla_credit(
        tier="Platinum",
        mrr_usd=40000.0,
        error_code="ERR-SLA-MAINT",
        response_minutes=25,
    )
    assert res_maint["data"]["eligible"] is False
    assert res_maint["data"]["credit_usd"] == 0.0

    # Live region health API
    health = EnterpriseOpsAPITool.get_service_health("us-east-1")
    assert health["data"]["status"] == "degraded"
    assert health["citation"] == "[API: service_health/us-east-1]"


def test_langgraph_docs_route_with_crag_rewrite_loop(tmp_path: Path) -> None:
    _, retriever = _build_in_memory_retriever()
    db_url = f"sqlite:///{tmp_path / 'ops.db'}"
    seed_database(db_url)
    sql_tool = SafeReadOnlySQLTool(database_url=db_url)

    # First grading round rejects everything to trigger `rewrite_query`; second round accepts!
    state_tracker = {"rewritten": False}

    def grade_handler(messages: list[BaseMessage]) -> DocumentGrade:
        if not state_tracker["rewritten"]:
            return DocumentGrade(relevant=False, reason="Casual query did not match formal SLA clauses.")
        return DocumentGrade(relevant=True, reason="Matches SLA service credit rules.")

    def rewrite_handler(messages: list[BaseMessage]) -> RewrittenQuery:
        state_tracker["rewritten"] = True
        return RewrittenQuery(rewritten_query="SLA service credit eligibility uptime breach")

    llm = ScriptedChatModel(
        {
            "RouteDecision": RouteDecision(
                route="docs",
                department="operations",
                reasoning="Policy question about SLA credits.",
            ),
            "DocumentGrade": grade_handler,
            "RewrittenQuery": rewrite_handler,
            "generate": (
                "Yes — qualifying availability or P1 response breaches earn an SLA Service Credit "
                "up to 30% MRR [acme_cloud_sla_policy.pdf, p. 2]."
            ),
            "GroundingVerdict": GroundingVerdict(
                is_grounded=True,
                feedback="All claims verified against SLA policy chunks.",
            ),
        }
    )

    orchestrator = AgentOrchestrator(llm=llm, retriever=retriever, sql_tool=sql_tool)
    result = orchestrator.run("Do we get money back if servers go down?")

    executed_nodes = [step["node"] for step in result["trace_steps"]]
    assert "rewrite_query" in executed_nodes
    assert result["rewrite_count"] == 1
    assert result["is_grounded"] is True
    assert "[acme_cloud_sla_policy.pdf, p. 2]" in result["final_answer"]
    sql_tool.dispose()


def test_langgraph_hybrid_route_combines_docs_sql_and_api(tmp_path: Path) -> None:
    _, retriever = _build_in_memory_retriever()
    db_url = f"sqlite:///{tmp_path / 'ops.db'}"
    seed_database(db_url)
    sql_tool = SafeReadOnlySQLTool(database_url=db_url)

    llm = ScriptedChatModel(
        {
            "RouteDecision": RouteDecision(
                route="hybrid",
                department="all",
                reasoning="Needs live TKT-9012 record from SQL plus SLA & billing approval SOPs.",
            ),
            "DocumentGrade": DocumentGrade(relevant=True, reason="Relevant SLA/Billing SOP chunk."),
            "SQLToolPlan": SQLToolPlan(
                sql_query=(
                    "SELECT t.ticket_id, c.company_name, c.tier, c.mrr_usd, "
                    "t.severity, t.error_code, t.response_minutes "
                    "FROM support_tickets t JOIN customers c ON c.customer_id = t.customer_id "
                    "WHERE t.ticket_id = 'TKT-9012'"
                ),
                check_service_status=False,
                reasoning="Look up TKT-9012 customer tier, MRR, error code, and response time.",
            ),
            "generate": (
                "Ticket TKT-9012 for Acme FinTech Corp (Gold tier, $12,000 MRR) had a 94-minute P1 "
                "response for ERR-DB-POOL-EXHAUSTED, exceeding the 60-minute Gold SLA "
                "[SQL: customers, support_tickets] [acme_cloud_sla_policy.pdf, p. 1]. "
                "It qualifies for a $1,800 credit (15% of MRR), requiring VP of Finance approval via "
                "Form FIN-204 [API: sla_credit_calculator] [refund_and_billing_sop.pdf, p. 1]."
            ),
            "GroundingVerdict": GroundingVerdict(
                is_grounded=True,
                feedback="All figures, error codes, and approval rules match evidence.",
            ),
        }
    )

    orchestrator = AgentOrchestrator(llm=llm, retriever=retriever, sql_tool=sql_tool)
    result = orchestrator.run(
        "Does ticket TKT-9012 qualify for an SLA credit and who must approve it?"
    )

    executed_nodes = [step["node"] for step in result["trace_steps"]]
    assert executed_nodes == [
        "input_guardrail",
        "route_query",
        "retrieve_docs",
        "grade_documents",
        "run_tools",
        "synthesize_answer",
        "verify_hallucination",
    ]
    assert result["is_grounded"] is True
    assert "$1,800" in result["final_answer"]
    assert any(t["tool"] == "sla_credit_calculator_api" for t in result["tool_outputs"])
    assert "[SQL: customers, support_tickets]" in result["citations"]
    assert "[API: sla_credit_calculator]" in result["citations"]
    sql_tool.dispose()


def test_langgraph_hallucination_verifier_triggers_regeneration(tmp_path: Path) -> None:
    _, retriever = _build_in_memory_retriever()
    db_url = f"sqlite:///{tmp_path / 'ops.db'}"
    seed_database(db_url)
    sql_tool = SafeReadOnlySQLTool(database_url=db_url)

    attempts = {"gen": 0, "verify": 0}

    def generate_handler(messages: list[BaseMessage]) -> str:
        attempts["gen"] += 1
        if attempts["gen"] == 1:
            return "Acme Cloud offers a Diamond tier with 50% credit."
        return "Acme Cloud only offers Platinum, Gold, and Silver tiers [acme_cloud_sla_policy.pdf, p. 1]."

    def verify_handler(messages: list[BaseMessage]) -> GroundingVerdict:
        attempts["verify"] += 1
        if attempts["verify"] == 1:
            return GroundingVerdict(
                is_grounded=False,
                feedback="Hallucinated Diamond tier — policy explicitly states no Diamond tier exists.",
            )
        return GroundingVerdict(is_grounded=True, feedback="Corrected answer is fully grounded.")

    llm = ScriptedChatModel(
        {
            "RouteDecision": RouteDecision(
                route="docs", department="operations", reasoning="SLA tier inquiry."
            ),
            "DocumentGrade": DocumentGrade(relevant=True, reason="SLA tier definitions."),
            "generate": generate_handler,
            "GroundingVerdict": verify_handler,
        }
    )

    orchestrator = AgentOrchestrator(llm=llm, retriever=retriever, sql_tool=sql_tool)
    result = orchestrator.run("Do you offer a Diamond SLA tier?")

    assert attempts["gen"] == 2
    assert attempts["verify"] == 2
    assert result["is_grounded"] is True
    assert "Platinum, Gold, and Silver" in result["final_answer"]
    sql_tool.dispose()


async def test_langgraph_async_streaming_emits_live_node_updates(tmp_path: Path) -> None:
    _, retriever = _build_in_memory_retriever()
    db_url = f"sqlite:///{tmp_path / 'ops.db'}"
    seed_database(db_url)
    sql_tool = SafeReadOnlySQLTool(database_url=db_url)

    llm = ScriptedChatModel(
        {
            "RouteDecision": RouteDecision(
                route="sql_api", department="all", reasoning="Live service health check."
            ),
            "SQLToolPlan": SQLToolPlan(
                sql_query=None,
                check_service_status=True,
                region="us-east-1",
                reasoning="Check us-east-1 live health.",
            ),
            "generate": "us-east-1 is currently degraded due to INC-2026-441 [API: service_health/us-east-1].",
            "GroundingVerdict": GroundingVerdict(is_grounded=True, feedback="Grounded."),
        }
    )

    orchestrator = AgentOrchestrator(llm=llm, retriever=retriever, sql_tool=sql_tool)
    events = [ev async for ev in orchestrator.astream_steps("What is the status of us-east-1?")]

    node_sequence = [ev["node"] for ev in events]
    assert node_sequence == [
        "input_guardrail",
        "route_query",
        "run_tools",
        "synthesize_answer",
        "verify_hallucination",
    ]
    assert events[-1]["is_grounded"] is True
    assert "INC-2026-441" in (events[-1]["final_answer"] or "")
    sql_tool.dispose()
