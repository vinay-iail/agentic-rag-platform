"""FastAPI Application: Ingestion APIs, Sync Chat, Real-Time SSE & WebSocket Streaming, and UI."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from sse_starlette.sse import EventSourceResponse

from agentic_rag.api.dependencies import PlatformContainer, build_default_container
from agentic_rag.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    IngestResponse,
    S3IngestRequest,
)
from agentic_rag.ingestion import S3DocumentLoader, load_directory_chunks, load_pdf_chunks

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(container: PlatformContainer | None = None) -> FastAPI:
    """Create and configure the FastAPI app (supports injected test containers)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if container is not None:
            app.state.container = container
            yield
        else:
            in_mem = os.getenv("QDRANT_IN_MEMORY", "false").lower() == "true"
            built = build_default_container(in_memory_qdrant=in_mem)
            app.state.container = built
            try:
                yield
            finally:
                built.close()

    app = FastAPI(
        title="Agentic RAG & Multi-Agent Platform",
        version="0.1.0",
        description="Hybrid RAG (Dense + BM25 + Cross-Encoder) with LangGraph Multi-Agent Streaming",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _get_container() -> PlatformContainer:
        return app.state.container

    # ------------------------------------------------------------------
    # Live Demo Web UI & Health Check
    # ------------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index_page() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            return HTMLResponse("<h1>Agentic RAG Platform API Running</h1>")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    async def health() -> HealthResponse:
        cfg = _get_container().settings
        return HealthResponse(
            status="ok",
            app_env=cfg.app_env,
            llm_provider=cfg.llm_provider,
            embedding_provider=cfg.embedding_provider,
            qdrant_collection=cfg.qdrant_collection,
        )

    # ------------------------------------------------------------------
    # Document Ingestion Endpoints
    # ------------------------------------------------------------------
    @app.post("/api/v1/ingest/directory", response_model=IngestResponse, tags=["ingestion"])
    async def ingest_directory(recreate_collection: bool = False) -> IngestResponse:
        c = _get_container()
        docs_dir = c.settings.raw_docs_dir
        if not docs_dir.exists():
            raise HTTPException(status_code=404, detail=f"Docs directory not found: {docs_dir}")

        chunks = load_directory_chunks(docs_dir)
        indexed = c.indexer.index_chunks(chunks, recreate_collection=recreate_collection)
        files_count = len({ch.source for ch in chunks})
        return IngestResponse(
            files_processed=files_count,
            chunks_indexed=indexed,
            collection=c.indexer.collection_name,
        )

    @app.post("/api/v1/ingest/upload", response_model=IngestResponse, tags=["ingestion"])
    async def ingest_upload(
        file: UploadFile = File(...),
        department: str = Form(default="general"),
        doc_type: str = Form(default="document"),
        effective_year: int = Form(default=2026),
        doc_id: str | None = Form(default=None),
    ) -> IngestResponse:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are supported.")

        c = _get_container()
        content = await file.read()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_pdf = Path(tmpdir) / Path(file.filename).name
            tmp_pdf.write_bytes(content)
            chunks = load_pdf_chunks(
                tmp_pdf,
                metadata={
                    "doc_id": doc_id or tmp_pdf.stem.upper(),
                    "title": tmp_pdf.stem.replace("_", " ").title(),
                    "department": department.lower(),
                    "doc_type": doc_type.lower(),
                    "effective_year": effective_year,
                },
            )

        indexed = c.indexer.index_chunks(chunks, recreate_collection=False)
        return IngestResponse(
            files_processed=1,
            chunks_indexed=indexed,
            collection=c.indexer.collection_name,
        )

    @app.post("/api/v1/ingest/s3", response_model=IngestResponse, tags=["ingestion"])
    async def ingest_s3(request: S3IngestRequest) -> IngestResponse:
        c = _get_container()
        loader = S3DocumentLoader(bucket=request.bucket, settings=c.settings)
        chunks, files_count = loader.load_prefix_chunks(prefix=request.prefix)
        indexed = c.indexer.index_chunks(chunks, recreate_collection=request.recreate_collection)
        return IngestResponse(
            files_processed=files_count,
            chunks_indexed=indexed,
            collection=c.indexer.collection_name,
        )

    # ------------------------------------------------------------------
    # Synchronous Chat Endpoint
    # ------------------------------------------------------------------
    @app.post("/api/v1/chat", response_model=ChatResponse, tags=["agents"])
    async def chat(request: ChatRequest) -> ChatResponse:
        c = _get_container()
        result = c.orchestrator.run(
            request.question,
            thread_id=request.thread_id,
            metadata_filter=request.to_metadata_filter(),
        )
        return ChatResponse(
            answer=result.get("final_answer") or result.get("draft_answer", ""),
            citations=result.get("citations") or [],
            is_grounded=bool(result.get("is_grounded", False)),
            route=result.get("route"),
            blocked=bool(result.get("blocked", False)),
            block_reason=result.get("block_reason"),
            trace_steps=result.get("trace_steps") or [],
        )

    # ------------------------------------------------------------------
    # Real-Time Server-Sent Events (SSE) Streaming Endpoint
    # ------------------------------------------------------------------
    @app.post("/api/v1/chat/stream", tags=["agents"])
    async def chat_stream_sse(request: ChatRequest) -> EventSourceResponse:
        c = _get_container()

        async def event_generator() -> AsyncIterator[dict[str, str]]:
            final_payload: dict[str, Any] = {
                "answer": "",
                "citations": [],
                "is_grounded": False,
            }
            try:
                async for update in c.orchestrator.astream_steps(
                    request.question,
                    thread_id=request.thread_id,
                    metadata_filter=request.to_metadata_filter(),
                ):
                    if update.get("final_answer"):
                        final_payload["answer"] = update["final_answer"]
                    if update.get("citations") is not None:
                        final_payload["citations"] = update["citations"]
                    if update.get("is_grounded") is not None:
                        final_payload["is_grounded"] = update["is_grounded"]

                    yield {
                        "event": "node_update",
                        "data": json.dumps(update),
                    }
                yield {
                    "event": "done",
                    "data": json.dumps(final_payload),
                }
            except Exception as exc:
                yield {
                    "event": "error",
                    "data": json.dumps({"error": str(exc)}),
                }

        return EventSourceResponse(event_generator())

    # ------------------------------------------------------------------
    # Real-Time Bidirectional WebSocket Streaming Endpoint
    # ------------------------------------------------------------------
    @app.websocket("/ws/chat")
    async def chat_websocket(websocket: WebSocket) -> None:
        await websocket.accept()
        c = _get_container()
        try:
            while True:
                raw_msg = await websocket.receive_json()
                req = ChatRequest.model_validate(raw_msg)
                final_payload: dict[str, Any] = {
                    "event": "done",
                    "answer": "",
                    "citations": [],
                    "is_grounded": False,
                }
                async for update in c.orchestrator.astream_steps(
                    req.question,
                    thread_id=req.thread_id,
                    metadata_filter=req.to_metadata_filter(),
                ):
                    if update.get("final_answer"):
                        final_payload["answer"] = update["final_answer"]
                    if update.get("citations") is not None:
                        final_payload["citations"] = update["citations"]
                    if update.get("is_grounded") is not None:
                        final_payload["is_grounded"] = update["is_grounded"]
                    await websocket.send_json(update)
                await websocket.send_json(final_payload)
        except WebSocketDisconnect:
            return
        except Exception as exc:
            await websocket.send_json({"event": "error", "error": str(exc)})
            await websocket.close(code=1011)

    return app


# Module-level ASGI entrypoint for `uvicorn agentic_rag.api.app:app --reload`
app = create_app()
