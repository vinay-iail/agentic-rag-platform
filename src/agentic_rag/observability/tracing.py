"""LangFuse Observability & Execution Tracing Integration.

When `LANGFUSE_ENABLED=true` and API keys are configured in `.env`, every LangGraph run
automatically attaches a LangFuse `CallbackHandler` so every node, retrieval step, SQL call,
prompt, latency, and token cost is recorded in LangFuse.

When disabled (default in local dev / CI tests), this returns an empty callback list safely
without network calls or runtime errors.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from agentic_rag.config import Settings, get_settings

logger = logging.getLogger(__name__)


def get_langfuse_callbacks(
    *,
    settings: Settings | None = None,
    session_id: str | None = None,
) -> list[Any]:
    """Return a list containing a LangFuse LangChain CallbackHandler when enabled."""
    cfg = settings or get_settings()
    if not cfg.langfuse_enabled:
        return []

    if not cfg.langfuse_public_key or not cfg.langfuse_secret_key:
        logger.warning(
            "LANGFUSE_ENABLED=true but LANGFUSE_PUBLIC_KEY or LANGFUSE_SECRET_KEY is missing."
        )
        return []

    try:
        # Ensure SDK environment variables match typed Settings for LangFuse v5
        os.environ.setdefault("LANGFUSE_PUBLIC_KEY", cfg.langfuse_public_key)
        os.environ.setdefault("LANGFUSE_SECRET_KEY", cfg.langfuse_secret_key)
        os.environ.setdefault("LANGFUSE_HOST", cfg.langfuse_host)

        from langfuse.langchain import CallbackHandler

        handler = CallbackHandler(public_key=cfg.langfuse_public_key)
        return [handler]
    except Exception as exc:  # pragma: no cover - defensive guard for optional cloud SDK
        logger.warning("Failed to initialize LangFuse CallbackHandler: %s", exc)
        return []


def summarize_trace(state: dict[str, Any]) -> dict[str, Any]:
    """Build a compact structured telemetry summary for logs & evaluation reports."""
    steps = state.get("trace_steps") or []
    return {
        "route": state.get("route"),
        "blocked": bool(state.get("blocked", False)),
        "is_grounded": bool(state.get("is_grounded", False)),
        "rewrite_count": int(state.get("rewrite_count", 0)),
        "generation_count": int(state.get("generation_count", 0)),
        "nodes_executed": [s.get("node") for s in steps],
        "citation_count": len(state.get("citations") or []),
    }
