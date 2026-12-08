"""Schemas for metadata pre-filtering and retrieved citation chunks."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field
from qdrant_client import models

RetrievalMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


class MetadataFilter(BaseModel):
    """Structured pre-filters applied inside Qdrant before similarity scoring."""

    department: str | None = None
    doc_type: str | None = None
    doc_id: str | None = None
    source: str | None = None
    effective_year: int | None = None

    def to_qdrant_filter(self) -> models.Filter | None:
        conditions: list[models.FieldCondition] = []
        if self.department:
            conditions.append(
                models.FieldCondition(
                    key="department",
                    match=models.MatchValue(value=self.department.lower()),
                )
            )
        if self.doc_type:
            conditions.append(
                models.FieldCondition(
                    key="doc_type",
                    match=models.MatchValue(value=self.doc_type.lower()),
                )
            )
        if self.doc_id:
            conditions.append(
                models.FieldCondition(
                    key="doc_id",
                    match=models.MatchValue(value=self.doc_id),
                )
            )
        if self.source:
            conditions.append(
                models.FieldCondition(
                    key="source",
                    match=models.MatchValue(value=self.source),
                )
            )
        if self.effective_year is not None:
            conditions.append(
                models.FieldCondition(
                    key="effective_year",
                    match=models.MatchValue(value=self.effective_year),
                )
            )
        return models.Filter(must=conditions) if conditions else None


class RetrievedChunk(BaseModel):
    """A retrieved document chunk carrying scores from Stage 1 and Stage 2 plus citation info."""

    chunk_id: str
    text: str
    source: str
    doc_id: str
    department: str
    doc_type: str
    page: int
    section: str | None = None
    citation: str
    stage1_score: float
    rerank_score: float | None = None
    retrieval_mode: RetrievalMode = "hybrid_rerank"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def final_score(self) -> float:
        return self.rerank_score if self.rerank_score is not None else self.stage1_score
