"""Phase 6 Verification Tests: S3 Document Loader, /api/v1/ingest/s3 & AWS Deployment Artifacts."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

from agentic_rag.config import PROJECT_ROOT
from agentic_rag.ingestion import S3DocumentLoader
from scripts.generate_sample_pdfs import RAW_DOCS_DIR, generate_all
from tests.test_phase4_api import _create_test_client


class FakeS3Client:
    """In-memory mock matching the boto3 S3 client methods used by S3DocumentLoader."""

    def __init__(self, objects: dict[str, tuple[bytes, dict[str, str]]]) -> None:
        self.objects = objects

    def get_paginator(self, op_name: str):
        assert op_name == "list_objects_v2"
        objects = self.objects

        class _Paginator:
            def paginate(self, Bucket: str, Prefix: str = ""):
                keys = [{"Key": k} for k in objects if k.startswith(Prefix)]
                yield {"Contents": keys}

        return _Paginator()

    def head_object(self, Bucket: str, Key: str) -> dict:
        _, meta = self.objects[Key]
        return {"Metadata": meta}

    def get_object(self, Bucket: str, Key: str) -> dict:
        data, _ = self.objects[Key]
        return {"Body": io.BytesIO(data)}


def test_s3_document_loader_parses_pdfs_and_preserves_s3_metadata() -> None:
    generate_all()
    sla_bytes = (Path(RAW_DOCS_DIR) / "acme_cloud_sla_policy.pdf").read_bytes()

    fake_s3 = FakeS3Client(
        {
            "policies/acme_cloud_sla_policy.pdf": (
                sla_bytes,
                {
                    "department": "operations",
                    "doc_type": "policy",
                    "effective_year": "2026",
                    "doc_id": "POL-SLA-2026",
                },
            ),
            "policies/ignore_me.txt": (b"not a pdf", {}),
        }
    )

    loader = S3DocumentLoader(bucket="agentic-rag-enterprise-docs", s3_client=fake_s3)
    chunks, files_count = loader.load_prefix_chunks(prefix="policies/")

    assert files_count == 1
    assert len(chunks) >= 2
    assert all(c.department == "operations" for c in chunks)
    assert all(
        c.extra_metadata["s3_uri"] == "s3://agentic-rag-enterprise-docs/policies/acme_cloud_sla_policy.pdf"
        for c in chunks
    )


def test_fastapi_s3_ingest_endpoint(tmp_path: Path) -> None:
    generate_all()
    billing_bytes = (Path(RAW_DOCS_DIR) / "refund_and_billing_sop.pdf").read_bytes()
    fake_s3 = FakeS3Client(
        {
            "sops/refund_and_billing_sop.pdf": (
                billing_bytes,
                {"department": "billing", "doc_type": "sop", "effective_year": "2026"},
            )
        }
    )

    client, container = _create_test_client(tmp_path)
    with client, patch("agentic_rag.ingestion.s3_loader.boto3.client", return_value=fake_s3):
        res = client.post(
            "/api/v1/ingest/s3",
            json={"bucket": "agentic-rag-enterprise-docs", "prefix": "sops/"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["files_processed"] == 1
        assert body["chunks_indexed"] >= 2
    container.close()


def test_aws_deployment_artifacts_are_valid() -> None:
    dockerfile = PROJECT_ROOT / "Dockerfile"
    assert dockerfile.exists()
    df_text = dockerfile.read_text(encoding="utf-8")
    assert "USER appuser" in df_text
    assert "HEALTHCHECK" in df_text

    ecs_def = json.loads(
        (PROJECT_ROOT / "deploy" / "aws" / "ecs-task-definition.json").read_text(encoding="utf-8")
    )
    assert "FARGATE" in ecs_def["requiresCompatibilities"]
    env_map = {e["name"]: e["value"] for e in ecs_def["containerDefinitions"][0]["environment"]}
    assert env_map["LLM_PROVIDER"] == "bedrock"
    assert env_map["EMBEDDING_PROVIDER"] == "bedrock"

    iam = json.loads(
        (PROJECT_ROOT / "deploy" / "aws" / "iam-task-policy.json").read_text(encoding="utf-8")
    )
    actions = {a for stmt in iam["Statement"] for a in stmt["Action"]}
    assert "bedrock:InvokeModel" in actions
    assert "s3:GetObject" in actions
