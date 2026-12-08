"""Phase 4 Verification Tests: FastAPI Ingestion, Sync Chat, SSE Streaming, WebSockets & UI."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from agentic_rag.agents import (
    AgentOrchestrator,
    DocumentGrade,
    EnterpriseOpsAPITool,
    GroundingVerdict,
    RouteDecision,
    SafeReadOnlySQLTool,
    SQLToolPlan,
)
from agentic_rag.api import PlatformContainer, create_app
from agentic_rag.config import Settings
from scripts.generate_sample_pdfs import RAW_DOCS_DIR, generate_all
from scripts.seed_db import seed_database
from tests.test_phase2_retrieval import _build_in_memory_retriever
from tests.test_phase3_agents import ScriptedChatModel


def _create_test_client(tmp_path: Path) -> tuple[TestClient, PlatformContainer]:
    generate_all()
    indexer, retriever = _build_in_memory_retriever()

    db_url = f"sqlite:///{tmp_path / 'api_ops.db'}"
    seed_database(db_url)
    sql_tool = SafeReadOnlySQLTool(database_url=db_url)

    llm = ScriptedChatModel(
        {
            "RouteDecision": RouteDecision(
                route="hybrid",
                department="all",
                reasoning="Hybrid lookup for TKT-9012 and SLA credit rules.",
            ),
            "DocumentGrade": DocumentGrade(relevant=True, reason="Relevant SLA/Billing policy."),
            "SQLToolPlan": SQLToolPlan(
                sql_query=(
                    "SELECT t.ticket_id, c.company_name, c.tier, c.mrr_usd, "
                    "t.severity, t.error_code, t.response_minutes "
                    "FROM support_tickets t JOIN customers c ON c.customer_id = t.customer_id "
                    "WHERE t.ticket_id = 'TKT-9012'"
                ),
                check_service_status=False,
                reasoning="Fetch TKT-9012 details.",
            ),
            "generate": (
                "TKT-9012 qualifies for a $1,800 Gold SLA credit approved by VP of Finance via "
                "Form FIN-204 [SQL: customers, support_tickets] [API: sla_credit_calculator] "
                "[refund_and_billing_sop.pdf, p. 1]."
            ),
            "GroundingVerdict": GroundingVerdict(
                is_grounded=True,
                feedback="Verified against SQL, API calculator, and SOP PDF.",
            ),
        }
    )

    orchestrator = AgentOrchestrator(
        llm=llm,
        retriever=retriever,
        sql_tool=sql_tool,
        api_tool=EnterpriseOpsAPITool(),
        use_checkpointer=True,
    )

    cfg = Settings(_env_file=None, database_url=db_url)
    container = PlatformContainer(
        settings=cfg,
        indexer=indexer,
        retriever=retriever,
        sql_tool=sql_tool,
        orchestrator=orchestrator,
    )
    app = create_app(container=container)
    return TestClient(app), container


def test_health_and_ui_endpoints(tmp_path: Path) -> None:
    client, container = _create_test_client(tmp_path)
    with client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["llm_provider"] == "ollama"

        ui = client.get("/")
        assert ui.status_code == 200
        assert "Agentic RAG &amp; Multi-Agent Platform" in ui.text
    container.close()


def test_ingest_directory_and_pdf_upload(tmp_path: Path) -> None:
    client, container = _create_test_client(tmp_path)
    with client:
        res_dir = client.post("/api/v1/ingest/directory?recreate_collection=true")
        assert res_dir.status_code == 200
        data_dir = res_dir.json()
        assert data_dir["files_processed"] == 3
        assert data_dir["chunks_indexed"] >= 6

        sample_pdf = Path(RAW_DOCS_DIR) / "acme_cloud_sla_policy.pdf"
        with sample_pdf.open("rb") as fh:
            res_up = client.post(
                "/api/v1/ingest/upload",
                files={"file": ("uploaded_sla.pdf", fh, "application/pdf")},
                data={"department": "operations", "doc_type": "policy", "effective_year": "2026"},
            )
        assert res_up.status_code == 200
        assert res_up.json()["files_processed"] == 1
        assert res_up.json()["chunks_indexed"] >= 2
    container.close()


def test_sync_chat_endpoint(tmp_path: Path) -> None:
    client, container = _create_test_client(tmp_path)
    with client:
        res = client.post(
            "/api/v1/chat",
            json={"question": "Does TKT-9012 qualify for an SLA credit?", "thread_id": "t-1"},
        )
        assert res.status_code == 200
        payload = res.json()
        assert payload["is_grounded"] is True
        assert "$1,800" in payload["answer"]
        assert payload["route"] == "hybrid"
        assert "[API: sla_credit_calculator]" in payload["citations"]
        assert len(payload["trace_steps"]) == 7
    container.close()


def test_sse_streaming_endpoint(tmp_path: Path) -> None:
    client, container = _create_test_client(tmp_path)
    with client:
        events: list[tuple[str, dict]] = []
        current_event = "message"
        with client.stream(
            "POST",
            "/api/v1/chat/stream",
            json={"question": "Does TKT-9012 qualify for an SLA credit?", "thread_id": "t-sse"},
        ) as response:
            assert response.status_code == 200
            for raw_line in response.iter_lines():
                line = raw_line.strip()
                if line.startswith("event:"):
                    current_event = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    events.append((current_event, json.loads(line.split(":", 1)[1].strip())))

        node_events = [d["node"] for ev, d in events if ev == "node_update"]
        assert node_events == [
            "input_guardrail",
            "route_query",
            "retrieve_docs",
            "grade_documents",
            "run_tools",
            "synthesize_answer",
            "verify_hallucination",
        ]
        done_events = [d for ev, d in events if ev == "done"]
        assert len(done_events) == 1
        assert done_events[0]["is_grounded"] is True
        assert "$1,800" in done_events[0]["answer"]
    container.close()


def test_websocket_streaming_endpoint(tmp_path: Path) -> None:
    client, container = _create_test_client(tmp_path)
    with client:
        with client.websocket_connect("/ws/chat") as ws:
            ws.send_json(
                {"question": "Does TKT-9012 qualify for an SLA credit?", "thread_id": "t-ws"}
            )
            frames = []
            while True:
                msg = ws.receive_json()
                frames.append(msg)
                if msg.get("event") in {"done", "error"}:
                    break

        node_frames = [f["node"] for f in frames if f.get("event") == "node_update"]
        assert node_frames == [
            "input_guardrail",
            "route_query",
            "retrieve_docs",
            "grade_documents",
            "run_tools",
            "synthesize_answer",
            "verify_hallucination",
        ]
        assert frames[-1]["event"] == "done"
        assert frames[-1]["is_grounded"] is True
        assert "$1,800" in frames[-1]["answer"]
    container.close()
