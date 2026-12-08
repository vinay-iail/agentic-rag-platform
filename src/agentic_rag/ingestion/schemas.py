"""Data schemas for parsed and chunked enterprise documents."""

from __future__ import annotations

import uuid
from typing import Any

from pydantic import BaseModel, Field

# Stable namespace so identical (doc_id, page, chunk_index) always maps to the same Qdrant point ID.
# This makes re-ingesting the same PDF idempotent (upsert overwrites instead of duplicating).
CHUNK_UUID_NAMESPACE = uuid.UUID("7f3b9c42-4c1a-4d76-9f28-3a1e9b7c2d01")


def make_chunk_id(doc_id: str, page: int, chunk_index: int) -> str:
    """Generate a deterministic UUID string for a document chunk."""
    return str(uuid.uuid5(CHUNK_UUID_NAMESPACE, f"{doc_id}:p{page}:c{chunk_index}"))


class DocumentChunk(BaseModel):
    """A single chunk extracted from a document, carrying citation and filter metadata."""

    chunk_id: str
    text: str
    source: str  # e.g., "acme_cloud_sla_policy.pdf"
    doc_id: str  # e.g., "POL-SLA-2026"
    title: str
    department: str  # e.g., "operations", "billing", "engineering"
    doc_type: str  # e.g., "policy", "sop", "runbook"
    effective_year: int
    page: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    section: str | None = None
    extra_metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def citation_label(self) -> str:
        """Standard inline citation format used by the Synthesizer agent."""
        return f"[{self.source}, p. {self.page}]"

    def to_payload(self) -> dict[str, Any]:
        """Serialize chunk into Qdrant point payload."""
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "source": self.source,
            "doc_id": self.doc_id,
            "title": self.title,
            "department": self.department,
            "doc_type": self.doc_type,
            "effective_year": self.effective_year,
            "page": self.page,
            "chunk_index": self.chunk_index,
            "section": self.section,
            "citation": self.citation_label,
            **self.extra_metadata,
        }
