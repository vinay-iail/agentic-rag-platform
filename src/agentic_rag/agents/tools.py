"""Safe Read-Only SQL Tool and Enterprise Internal API Tools.

Why enforce SQL safety at the execution layer (not just in the prompt)?
Prompt instructions alone can be bypassed by prompt injection or LLM mistakes.
`validate_read_only_sql` enforces defense-in-depth before any query touches the database:
  1. Strips comments and rejects multi-statement queries (`;`).
  2. Requires the query to begin with `SELECT` or `WITH`.
  3. Blocks all DDL/DML/admin keywords (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, etc.).
  4. Enforces an automatic `LIMIT` cap to prevent unbounded table scans.
"""

from __future__ import annotations

import re
from typing import Any

from sqlalchemy import create_engine, inspect, text

from agentic_rag.config import get_settings

FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|REPLACE|MERGE|"
    r"GRANT|REVOKE|EXEC|EXECUTE|PRAGMA|ATTACH|DETACH|VACUUM|COPY|CALL)\b",
    re.IGNORECASE,
)
SQL_LINE_COMMENT = re.compile(r"--[^\n]*")
SQL_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
TABLE_REF_PATTERN = re.compile(r"\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)", re.IGNORECASE)


class UnsafeSQLError(ValueError):
    """Raised when an LLM-generated SQL query violates read-only safety rules."""


def validate_read_only_sql(raw_sql: str, *, max_rows: int = 50) -> str:
    """Validate and normalize an SQL query to guarantee strict read-only execution."""
    cleaned = SQL_BLOCK_COMMENT.sub(" ", raw_sql)
    cleaned = SQL_LINE_COMMENT.sub(" ", cleaned).strip()

    # Allow a single trailing semicolon, reject stacked multi-statements
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if ";" in cleaned:
        raise UnsafeSQLError("Multiple SQL statements are prohibited.")

    if not cleaned:
        raise UnsafeSQLError("Empty SQL query.")

    upper_start = cleaned.lstrip().upper()
    if not (upper_start.startswith("SELECT ") or upper_start.startswith("WITH ")):
        raise UnsafeSQLError("Only read-only SELECT / WITH queries are permitted.")

    forbidden = FORBIDDEN_SQL_KEYWORDS.search(cleaned)
    if forbidden:
        raise UnsafeSQLError(f"Forbidden SQL keyword detected: {forbidden.group(1).upper()}")

    if not re.search(r"\bLIMIT\s+\d+\b", cleaned, re.IGNORECASE):
        cleaned = f"{cleaned} LIMIT {max_rows}"

    return cleaned


class SafeReadOnlySQLTool:
    """Executes validated read-only SQL queries against the Enterprise Ops database."""

    def __init__(self, database_url: str | None = None) -> None:
        self.database_url = database_url or get_settings().database_url
        self._engine = create_engine(self.database_url, future=True)

    def get_schema_description(self) -> str:
        """Introspect live table & column definitions for the SQL planning prompt."""
        insp = inspect(self._engine)
        lines: list[str] = []
        for table_name in sorted(insp.get_table_names()):
            cols = [f"{col['name']} ({col['type']})" for col in insp.get_columns(table_name)]
            lines.append(f"- {table_name}: {', '.join(cols)}")
        return "\n".join(lines) if lines else "No tables available."

    def execute_query(self, raw_sql: str, *, max_rows: int = 50) -> dict[str, Any]:
        """Validate and execute a read-only SQL query, returning structured rows & citation."""
        safe_sql = validate_read_only_sql(raw_sql, max_rows=max_rows)
        referenced_tables = sorted({m.lower() for m in TABLE_REF_PATTERN.findall(safe_sql)})
        citation = f"[SQL: {', '.join(referenced_tables) if referenced_tables else 'enterprise_ops'}]"

        with self._engine.connect() as conn:
            result = conn.execute(text(safe_sql))
            columns = list(result.keys())
            rows = [dict(zip(columns, row, strict=True)) for row in result.fetchmany(max_rows)]

        # Convert datetimes or non-JSON types cleanly to strings
        serialized_rows = [
            {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in row.items()}
            for row in rows
        ]

        return {
            "tool": "sql_query",
            "query": safe_sql,
            "row_count": len(serialized_rows),
            "rows": serialized_rows,
            "citation": citation,
        }

    def dispose(self) -> None:
        self._engine.dispose()


class EnterpriseOpsAPITool:
    """Internal Enterprise API tools (Service Health telemetry + Deterministic SLA Credit Calculator).

    Why include a deterministic SLA calculator API tool?
    LLMs are notoriously unreliable at multi-step policy arithmetic (percentages, thresholds,
    exclusions). Offloading exact calculations to a verified API tool eliminates math hallucinations.
    """

    SLA_RULES: dict[str, dict[str, Any]] = {
        "platinum": {"p1_sla_minutes": 15, "credit_pct": 0.25},
        "gold": {"p1_sla_minutes": 60, "credit_pct": 0.15},
        "silver": {"p1_sla_minutes": 240, "credit_pct": 0.10},
    }
    EXCLUDED_ERROR_CODES = frozenset({"ERR-SLA-MAINT", "ERR-RATE-429"})

    @staticmethod
    def get_service_health(region: str = "us-east-1") -> dict[str, Any]:
        """Simulated live Cloud Operations status API."""
        statuses = {
            "us-east-1": {
                "region": "us-east-1",
                "status": "degraded",
                "active_incident": "INC-2026-441",
                "affected_service": "Regional SSO Identity Broker (ERR-AUTH-503)",
                "uptime_30d_pct": 99.91,
            },
            "us-west-2": {
                "region": "us-west-2",
                "status": "operational",
                "active_incident": None,
                "affected_service": None,
                "uptime_30d_pct": 99.995,
            },
            "eu-central-1": {
                "region": "eu-central-1",
                "status": "operational",
                "active_incident": None,
                "affected_service": None,
                "uptime_30d_pct": 99.98,
            },
        }
        payload = statuses.get(
            region.lower(),
            {
                "region": region,
                "status": "unknown",
                "active_incident": None,
                "uptime_30d_pct": None,
            },
        )
        return {
            "tool": "service_health_api",
            "data": payload,
            "citation": f"[API: service_health/{payload['region']}]",
        }

    @classmethod
    def calculate_sla_credit(
        cls,
        *,
        tier: str,
        mrr_usd: float,
        error_code: str,
        response_minutes: int,
        severity: str = "P1",
    ) -> dict[str, Any]:
        """Deterministically evaluate SLA breach eligibility, USD credit, and approval form."""
        tier_key = tier.strip().lower()
        code = error_code.strip().upper()
        rule = cls.SLA_RULES.get(tier_key)

        if not rule:
            return {
                "tool": "sla_credit_calculator_api",
                "data": {"eligible": False, "reason": f"Unknown SLA tier: {tier}", "credit_usd": 0.0},
                "citation": "[API: sla_credit_calculator]",
            }

        if code in cls.EXCLUDED_ERROR_CODES:
            return {
                "tool": "sla_credit_calculator_api",
                "data": {
                    "eligible": False,
                    "reason": f"Error code {code} is excluded under POL-SLA-2026 Section 4.",
                    "credit_usd": 0.0,
                    "required_approver": "None",
                    "required_form": "None",
                },
                "citation": "[API: sla_credit_calculator]",
            }

        breached = severity.upper() == "P1" and response_minutes > rule["p1_sla_minutes"]
        if not breached:
            return {
                "tool": "sla_credit_calculator_api",
                "data": {
                    "eligible": False,
                    "reason": (
                        f"{severity.upper()} response of {response_minutes} min did not exceed "
                        f"{tier} P1 SLA ({rule['p1_sla_minutes']} min)."
                    ),
                    "credit_usd": 0.0,
                    "required_approver": "None",
                    "required_form": "None",
                },
                "citation": "[API: sla_credit_calculator]",
            }

        credit_usd = round(min(mrr_usd * rule["credit_pct"], mrr_usd * 0.30), 2)
        if credit_usd <= 500.0:
            approver, form = "Support Team Lead", "FIN-101"
        elif credit_usd <= 5000.0:
            approver, form = "VP of Finance", "FIN-204"
        else:
            approver, form = "CFO + General Counsel", "FIN-309"

        return {
            "tool": "sla_credit_calculator_api",
            "data": {
                "eligible": True,
                "tier": tier,
                "p1_sla_minutes": rule["p1_sla_minutes"],
                "actual_response_minutes": response_minutes,
                "credit_pct": int(rule["credit_pct"] * 100),
                "credit_usd": credit_usd,
                "required_approver": approver,
                "required_form": form,
            },
            "citation": "[API: sla_credit_calculator]",
        }
