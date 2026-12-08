"""Request & Response schemas for the FastAPI serving layer."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=4000)
    thread_id: str = Field(default="default", min_length=1, max_length=128)
    department: str | None = Field(default=None, description="Optional pre-filter: operations, billing, engineering")
    doc_type: str | None = Field(default=None, description="Optional pre-filter: policy, sop, runbook")
    effective_year: int | None = Field(default=None, ge=2000, le=2100)

    def to_metadata_filter(self) -> dict[str, Any] | None:
        raw = {
            "department": self.department.lower() if self.department else None,
            "doc_type": self.doc_type.lower() if self.doc_type else None,
            "effective_year": self.effective_year,
        }
        cleaned = {k: v for k, v in raw.items() if v is not None}
        return cleaned or None


class ChatResponse(BaseModel):
    answer: str
    citations: list[str] = Field(default_factory=list)
    is_grounded: bool = True
    route: str | None = None
    blocked: bool = False
    block_reason: str | None = None
    trace_steps: list[dict[str, Any]] = Field(default_factory=list)


class IngestResponse(BaseModel):
    files_processed: int
    chunks_indexed: int
    collection: str


class S3IngestRequest(BaseModel):
    bucket: str | None = Field(default=None, description="Defaults to S3_DOCUMENTS_BUCKET from settings")
    prefix: str = Field(default="", description="Optional S3 folder prefix, e.g. 'policies/2026/'")
    recreate_collection: bool = False


class HealthResponse(BaseModel):
    status: str
    app_env: str
    llm_provider: str
    embedding_provider: str
    qdrant_collection: str
