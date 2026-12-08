"""AWS S3 Enterprise Document Loader (`boto3`).

Downloads PDFs from an S3 bucket prefix, reads S3 object metadata (department, doc_type,
effective_year, doc_id), and parses them through our page-aware `load_pdf_chunks` pipeline.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import boto3

from agentic_rag.config import Settings, get_settings
from agentic_rag.ingestion.pdf_loader import load_pdf_chunks
from agentic_rag.ingestion.schemas import DocumentChunk


class S3DocumentLoader:
    """Loads enterprise PDFs from Amazon S3 into citation-ready `DocumentChunk` objects."""

    def __init__(
        self,
        *,
        bucket: str | None = None,
        region_name: str | None = None,
        s3_client: Any | None = None,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self.bucket = bucket or cfg.s3_documents_bucket
        self.region_name = region_name or cfg.aws_region
        self._s3 = s3_client or boto3.client("s3", region_name=self.region_name)

    def list_pdf_keys(self, prefix: str = "") -> list[str]:
        """List all `.pdf` object keys under `s3://<bucket>/<prefix>`."""
        keys: list[str] = []
        paginator = self._s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = str(obj["Key"])
                if key.lower().endswith(".pdf"):
                    keys.append(key)
        return sorted(keys)

    def load_prefix_chunks(
        self,
        prefix: str = "",
        *,
        default_department: str = "general",
        default_doc_type: str = "document",
        default_effective_year: int = 2026,
    ) -> tuple[list[DocumentChunk], int]:
        """Download and chunk every PDF under the S3 prefix. Returns `(chunks, files_count)`."""
        pdf_keys = self.list_pdf_keys(prefix=prefix)
        all_chunks: list[DocumentChunk] = []

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            for key in pdf_keys:
                filename = Path(key).name
                local_path = tmp_root / filename

                head = self._s3.head_object(Bucket=self.bucket, Key=key)
                s3_meta = {k.lower(): v for k, v in (head.get("Metadata") or {}).items()}
                body = self._s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()
                local_path.write_bytes(body)

                metadata = {
                    "doc_id": s3_meta.get("doc_id") or local_path.stem.upper(),
                    "title": s3_meta.get("title") or local_path.stem.replace("_", " ").title(),
                    "department": s3_meta.get("department") or default_department,
                    "doc_type": s3_meta.get("doc_type") or default_doc_type,
                    "effective_year": int(s3_meta.get("effective_year") or default_effective_year),
                }
                chunks = load_pdf_chunks(local_path, metadata=metadata)
                for chunk in chunks:
                    chunk.extra_metadata["s3_uri"] = f"s3://{self.bucket}/{key}"
                all_chunks.extend(chunks)

        return all_chunks, len(pdf_keys)
