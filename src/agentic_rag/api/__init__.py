"""Phase 4 Serving Layer: FastAPI app, SSE/WebSocket streaming, and live demo UI."""

from agentic_rag.api.app import app, create_app
from agentic_rag.api.dependencies import PlatformContainer, build_default_container
from agentic_rag.api.schemas import ChatRequest, ChatResponse, HealthResponse, IngestResponse

__all__ = [
    "ChatRequest",
    "ChatResponse",
    "HealthResponse",
    "IngestResponse",
    "PlatformContainer",
    "app",
    "build_default_container",
    "create_app",
]
