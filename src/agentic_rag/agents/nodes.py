"""LangGraph Multi-Agent Workflow Nodes.

Each node has a single focused responsibility and appends an auditable entry to
`state["trace_steps"]` so FastAPI SSE/WebSocket clients can stream live progress.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from agentic_rag.agents.state import (
    AgentState,
    DocumentGrade,
    GroundingVerdict,
    RewrittenQuery,
    RouteDecision,
    SQLToolPlan,
)
from agentic_rag.agents.tools import (
    EnterpriseOpsAPITool,
    SafeReadOnlySQLTool,
    UnsafeSQLError,
)
from agentic_rag.guardrails import GuardrailService
from agentic_rag.retrieval import (
    HybridRetriever,
    MetadataFilter,
    RetrievedChunk,
    format_context_with_citations,
)

JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _invoke_structured[TModel: BaseModel](
    llm: BaseChatModel,
    schema: type[TModel],
    *,
    system_prompt: str,
    user_prompt: str,
) -> TModel:
    """Call an LLM and parse into a Pydantic model, with JSON fallback for local models."""
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    try:
        structured = llm.with_structured_output(schema)
        result = structured.invoke(messages)
        if isinstance(result, schema):
            return result
        if isinstance(result, dict):
            return schema.model_validate(result)
    except Exception:
        # Fallback: instruct raw JSON output for models without native tool/JSON mode
        pass

    json_hint = (
        f"{system_prompt}\n\n"
        f"Return ONLY valid JSON matching this schema: {json.dumps(schema.model_json_schema())}"
    )
    raw = llm.invoke([SystemMessage(content=json_hint), HumanMessage(content=user_prompt)])
    content = raw.content if isinstance(raw.content, str) else str(raw.content)
    match = JSON_BLOCK_RE.search(content)
    if not match:
        raise ValueError(f"Could not parse JSON for {schema.__name__} from response: {content!r}")
    return schema.model_validate_json(match.group(0))


def _append_trace(state: AgentState, node: str, detail: dict[str, Any]) -> list[dict[str, Any]]:
    history = list(state.get("trace_steps") or [])
    history.append({"node": node, **detail})
    return history


class AgentNodes:
    """Container binding dependencies (LLM, HybridRetriever, SQL & API tools) to LangGraph nodes."""

    def __init__(
        self,
        *,
        llm: BaseChatModel,
        retriever: HybridRetriever,
        sql_tool: SafeReadOnlySQLTool,
        api_tool: EnterpriseOpsAPITool | None = None,
        guardrails: GuardrailService | None = None,
    ) -> None:
        self.llm = llm
        self.retriever = retriever
        self.sql_tool = sql_tool
        self.api_tool = api_tool or EnterpriseOpsAPITool()
        self.guardrails = guardrails or GuardrailService()

    # ------------------------------------------------------------------
    # Node 0: Input Security Guardrail (Prompt-Injection & PII Gate)
    # ------------------------------------------------------------------
    def input_guardrail(self, state: AgentState) -> dict[str, Any]:
        outcome = self.guardrails.inspect_input(state["question"])
        if not outcome.allowed:
            refusal = (
                "I cannot process this request because it triggered enterprise security "
                f"guardrails. ({outcome.block_reason})"
            )
            return {
                "blocked": True,
                "block_reason": outcome.block_reason,
                "final_answer": refusal,
                "draft_answer": refusal,
                "is_grounded": True,
                "citations": [],
                "trace_steps": _append_trace(
                    state,
                    "input_guardrail",
                    {
                        "allowed": False,
                        "injection_rules": outcome.injection_rules,
                    },
                ),
            }

        return {
            "blocked": False,
            "block_reason": None,
            "question": outcome.sanitized_text,
            "active_query": outcome.sanitized_text,
            "trace_steps": _append_trace(
                state,
                "input_guardrail",
                {
                    "allowed": True,
                    "pii_redacted": outcome.pii_detections,
                },
            ),
        }

    # ------------------------------------------------------------------
    # Node 1: Query Router / Planner
    # ------------------------------------------------------------------
    def route_query(self, state: AgentState) -> dict[str, Any]:
        question = state["question"]
        system_prompt = (
            "You are the Query Router for Acme Cloud's Enterprise SaaS Operations platform.\n"
            "Classify the user's question into one of three routes:\n"
            "- 'docs': Questions about SLA policies, credit rules, billing SOPs, forms (FIN-204), "
            "incident runbooks, escalation paths, or error code definitions.\n"
            "- 'sql_api': Questions purely about live database records (customers, orders, "
            "support tickets, counts, open P1 tickets) or live regional service health.\n"
            "- 'hybrid': Questions that require BOTH looking up specific database records "
            "(e.g. a ticket ID like TKT-9012, order ID, or customer account) AND applying company "
            "policy/SOP rules (e.g. SLA credit eligibility, approval authority, exclusions).\n"
            "Also choose a department ('operations', 'billing', 'engineering', or 'all'). "
            "When a question spans multiple policies (e.g., SLA + billing approval), use 'all'."
        )
        decision = _invoke_structured(
            self.llm,
            RouteDecision,
            system_prompt=system_prompt,
            user_prompt=f"User question: {question}",
        )
        inferred_dept = None if decision.department == "all" else decision.department

        return {
            "active_query": state.get("active_query") or question,
            "route": decision.route,
            "route_reasoning": decision.reasoning,
            "inferred_department": inferred_dept,
            "rewrite_count": state.get("rewrite_count", 0),
            "max_rewrites": state.get("max_rewrites", 2),
            "generation_count": state.get("generation_count", 0),
            "max_generations": state.get("max_generations", 2),
            "tools_executed": False,
            "tool_outputs": list(state.get("tool_outputs") or []),
            "trace_steps": _append_trace(
                state,
                "route_query",
                {
                    "route": decision.route,
                    "department": decision.department,
                    "reasoning": decision.reasoning,
                },
            ),
        }

    # ------------------------------------------------------------------
    # Node 2: Hybrid Retrieval + Cross-Encoder Reranking
    # ------------------------------------------------------------------
    def retrieve_docs(self, state: AgentState) -> dict[str, Any]:
        query = state.get("active_query") or state["question"]

        # Respect explicit caller metadata_filter; otherwise use router's inferred department
        raw_filter = dict(state.get("metadata_filter") or {})
        if "department" not in raw_filter and state.get("inferred_department"):
            raw_filter["department"] = state["inferred_department"]
        mfilter = MetadataFilter(**raw_filter) if raw_filter else None

        chunks = self.retriever.retrieve(query, mode="hybrid_rerank", metadata_filter=mfilter)

        # If a strict department filter returned zero results, broaden to all departments once
        if not chunks and mfilter and mfilter.department and not state.get("metadata_filter"):
            chunks = self.retriever.retrieve(query, mode="hybrid_rerank", metadata_filter=None)

        serialized = [c.model_dump() for c in chunks]
        return {
            "retrieved_chunks": serialized,
            "trace_steps": _append_trace(
                state,
                "retrieve_docs",
                {
                    "query": query,
                    "filter": raw_filter or None,
                    "retrieved_count": len(serialized),
                    "citations": [c["citation"] for c in serialized],
                },
            ),
        }

    # ------------------------------------------------------------------
    # Node 3: Document Relevance Grader (Corrective RAG gate)
    # ------------------------------------------------------------------
    def grade_documents(self, state: AgentState) -> dict[str, Any]:
        question = state["question"]
        candidates = state.get("retrieved_chunks") or []
        kept: list[dict[str, Any]] = []

        system_prompt = (
            "You are a strict Document Relevance Grader for an enterprise RAG pipeline. "
            "Decide whether the retrieved document chunk contains concrete facts, definitions, "
            "rules, thresholds, or exclusions useful for answering the user's question."
        )

        for chunk in candidates:
            verdict = _invoke_structured(
                self.llm,
                DocumentGrade,
                system_prompt=system_prompt,
                user_prompt=(
                    f"Question: {question}\n\n"
                    f"Document ({chunk['citation']}):\n{chunk['text']}"
                ),
            )
            if verdict.relevant:
                kept.append({**chunk, "grade_reason": verdict.reason})

        return {
            "graded_chunks": kept,
            "trace_steps": _append_trace(
                state,
                "grade_documents",
                {
                    "evaluated": len(candidates),
                    "relevant_kept": len(kept),
                },
            ),
        }

    # ------------------------------------------------------------------
    # Node 4: Bounded Query Rewriter (Corrective RAG recovery)
    # ------------------------------------------------------------------
    def rewrite_query(self, state: AgentState) -> dict[str, Any]:
        original = state["question"]
        previous = state.get("active_query") or original
        next_count = state.get("rewrite_count", 0) + 1

        system_prompt = (
            "You are a Query Rewriter for an Enterprise SaaS Operations knowledge base "
            "(covering SLA policies, service credits, billing SOPs, approval forms, and SRE runbooks). "
            "The previous search query returned no relevant documents. Rewrite it using precise "
            "enterprise terminology and synonyms while preserving all IDs and error codes."
        )
        rewritten = _invoke_structured(
            self.llm,
            RewrittenQuery,
            system_prompt=system_prompt,
            user_prompt=(
                f"Original user question: {original}\n"
                f"Previous search query: {previous}\n"
                f"Attempt #{next_count}: produce an improved search query."
            ),
        )

        return {
            "active_query": rewritten.rewritten_query,
            "inferred_department": None,  # Broaden scope on retry
            "rewrite_count": next_count,
            "trace_steps": _append_trace(
                state,
                "rewrite_query",
                {
                    "attempt": next_count,
                    "rewritten_query": rewritten.rewritten_query,
                },
            ),
        }

    # ------------------------------------------------------------------
    # Node 5: Safe Read-Only SQL & Enterprise API Tool Agent
    # ------------------------------------------------------------------
    def run_tools(self, state: AgentState) -> dict[str, Any]:
        question = state["question"]
        schema_desc = self.sql_tool.get_schema_description()

        system_prompt = (
            "You are the Structured Data & API Tool Agent for Acme Cloud Enterprise Ops.\n"
            "Available relational database schema:\n"
            f"{schema_desc}\n\n"
            "Rules:\n"
            "1. Generate a SINGLE strictly read-only SELECT query if database rows are needed.\n"
            "2. Join `support_tickets` with `customers` (on customer_id) whenever a ticket ID "
            "or SLA credit eligibility is asked so tier, mrr_usd, error_code, severity, and "
            "response_minutes are all returned.\n"
            "3. Set `check_service_status=true` if the user asks about live regional uptime/health."
        )
        plan = _invoke_structured(
            self.llm,
            SQLToolPlan,
            system_prompt=system_prompt,
            user_prompt=f"User question: {question}",
        )

        outputs = list(state.get("tool_outputs") or [])
        executed_tools: list[str] = []

        if plan.sql_query:
            try:
                sql_res = self.sql_tool.execute_query(plan.sql_query)
                outputs.append(sql_res)
                executed_tools.append(f"sql({sql_res['row_count']} rows)")

                # Automatically invoke deterministic SLA credit calculator when ticket+tier data is present
                for row in sql_res.get("rows", [])[:5]:
                    if all(
                        k in row and row[k] is not None
                        for k in ("tier", "mrr_usd", "error_code", "response_minutes")
                    ):
                        calc = self.api_tool.calculate_sla_credit(
                            tier=str(row["tier"]),
                            mrr_usd=float(row["mrr_usd"]),
                            error_code=str(row["error_code"]),
                            response_minutes=int(row["response_minutes"]),
                            severity=str(row.get("severity", "P1")),
                        )
                        if "ticket_id" in row:
                            calc["data"]["ticket_id"] = row["ticket_id"]
                        outputs.append(calc)
                        executed_tools.append("api(sla_credit_calculator)")
            except UnsafeSQLError as exc:
                outputs.append(
                    {
                        "tool": "sql_query",
                        "error": f"Blocked unsafe SQL query: {exc}",
                        "citation": "[SQL: blocked]",
                    }
                )
                executed_tools.append("sql(blocked)")
            except Exception as exc:
                outputs.append(
                    {
                        "tool": "sql_query",
                        "error": f"SQL execution error: {exc}",
                        "citation": "[SQL: error]",
                    }
                )
                executed_tools.append("sql(error)")

        if plan.check_service_status:
            status_res = self.api_tool.get_service_health(region=plan.region)
            outputs.append(status_res)
            executed_tools.append(f"api(service_health:{plan.region})")

        return {
            "tool_outputs": outputs,
            "tools_executed": True,
            "trace_steps": _append_trace(
                state,
                "run_tools",
                {
                    "reasoning": plan.reasoning,
                    "sql_query": plan.sql_query,
                    "executed": executed_tools,
                },
            ),
        }

    # ------------------------------------------------------------------
    # Node 6: Citation-Enforced Answer Synthesizer
    # ------------------------------------------------------------------
    def synthesize_answer(self, state: AgentState) -> dict[str, Any]:
        question = state["question"]
        graded = state.get("graded_chunks") or []
        tool_outputs = state.get("tool_outputs") or []
        feedback = state.get("verification_feedback", "")
        gen_count = state.get("generation_count", 0) + 1

        # Clean abstention when zero verified evidence exists
        if not graded and not tool_outputs:
            abstain_msg = (
                "I do not have enough verified evidence in the enterprise documents or database "
                "to answer this question accurately."
            )
            return {
                "draft_answer": abstain_msg,
                "final_answer": abstain_msg,
                "citations": [],
                "is_grounded": True,
                "generation_count": gen_count,
                "trace_steps": _append_trace(
                    state,
                    "synthesize_answer",
                    {"attempt": gen_count, "abstained": True},
                ),
            }

        chunk_objs = [RetrievedChunk(**{k: v for k, v in c.items() if k != "grade_reason"}) for c in graded]
        docs_context = format_context_with_citations(chunk_objs) if chunk_objs else "None"
        tools_context = json.dumps(tool_outputs, indent=2) if tool_outputs else "None"

        citations = sorted(
            {
                *(c["citation"] for c in graded if "citation" in c),
                *(t["citation"] for t in tool_outputs if "citation" in t and "error" not in t),
            }
        )

        feedback_block = (
            f"\nIMPORTANT — Your previous draft failed hallucination verification:\n{feedback}\n"
            "Fix every issue above and ONLY state facts strictly supported by the evidence.\n"
            if feedback
            else ""
        )

        system_prompt = (
            "You are Acme Cloud's Enterprise AI Assistant. Answer the user's question clearly, "
            "concisely, and strictly using ONLY the provided Document Context and Tool Outputs.\n"
            "Mandatory rules:\n"
            "1. Include inline citations right after every claim using the exact citation tags "
            "provided (e.g., [acme_cloud_sla_policy.pdf, p. 2], [SQL: customers, support_tickets], "
            "[API: sla_credit_calculator]).\n"
            "2. NEVER invent policies, tiers, numbers, or facts not present in the evidence.\n"
            "3. If part of the question is unsupported, explicitly state what is not covered."
            f"{feedback_block}"
        )
        user_prompt = (
            f"Question: {question}\n\n"
            f"=== DOCUMENT CONTEXT ===\n{docs_context}\n\n"
            f"=== SQL & API TOOL OUTPUTS ===\n{tools_context}"
        )

        response = self.llm.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        draft = response.content if isinstance(response.content, str) else str(response.content)

        return {
            "draft_answer": draft.strip(),
            "citations": citations,
            "generation_count": gen_count,
            "trace_steps": _append_trace(
                state,
                "synthesize_answer",
                {"attempt": gen_count, "citations": citations},
            ),
        }

    # ------------------------------------------------------------------
    # Node 7: Hallucination / Groundedness Verifier (Self-RAG gate)
    # ------------------------------------------------------------------
    def verify_hallucination(self, state: AgentState) -> dict[str, Any]:
        draft = state.get("draft_answer", "")
        graded = state.get("graded_chunks") or []
        tool_outputs = state.get("tool_outputs") or []

        # Already abstained cleanly due to zero evidence
        if not graded and not tool_outputs:
            return {
                "final_answer": draft,
                "is_grounded": True,
                "verification_feedback": "Abstained cleanly due to insufficient evidence.",
                "trace_steps": _append_trace(
                    state,
                    "verify_hallucination",
                    {"is_grounded": True, "abstained": True},
                ),
            }

        evidence_summary = json.dumps(
            {
                "documents": [{"citation": c["citation"], "text": c["text"]} for c in graded],
                "tools": tool_outputs,
            },
            indent=2,
        )

        system_prompt = (
            "You are an independent Hallucination & Groundedness Verifier. "
            "Compare the Draft Answer strictly against the Evidence below. "
            "Mark `is_grounded=True` ONLY if every factual claim, dollar amount, SLA threshold, "
            "error code, form number, and approver in the Draft Answer is supported by the Evidence."
        )
        verdict = _invoke_structured(
            self.llm,
            GroundingVerdict,
            system_prompt=system_prompt,
            user_prompt=f"=== EVIDENCE ===\n{evidence_summary}\n\n=== DRAFT ANSWER ===\n{draft}",
        )

        gen_count = state.get("generation_count", 1)
        max_gens = state.get("max_generations", 2)

        final_answer = draft
        if not verdict.is_grounded and gen_count >= max_gens:
            final_answer = (
                "I could not fully verify all details against the source evidence. "
                "Please review the cited records directly.\n\n"
                f"Unverified draft note: {verdict.feedback}"
            )

        # Output PII scrubbing before returning final response
        output_pii: list[str] = []
        if verdict.is_grounded or gen_count >= max_gens:
            final_answer, output_pii = self.guardrails.inspect_output(final_answer)

        return {
            "is_grounded": verdict.is_grounded,
            "verification_feedback": verdict.feedback,
            "final_answer": final_answer if (verdict.is_grounded or gen_count >= max_gens) else "",
            "trace_steps": _append_trace(
                state,
                "verify_hallucination",
                {
                    "is_grounded": verdict.is_grounded,
                    "feedback": verdict.feedback,
                    "attempt": gen_count,
                    "output_pii_redacted": output_pii,
                },
            ),
        }
