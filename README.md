# Agentic RAG & Multi-Agent Platform

An enterprise-grade **Hybrid RAG & Stateful Multi-Agent Platform** engineered with **LangGraph**, **Qdrant (Dense + BM25 + Metadata Filtering)**, **ONNX Cross-Encoder Reranking**, **FastAPI (SSE & WebSockets)**, **PII/Prompt-Injection Guardrails**, **LangFuse**, **RAGAS**, and **Docker / AWS (ECS Fargate, EC2, S3, Bedrock)**.

---

## Architecture Overview

```text
Client (Web UI / API) ──SSE / WebSocket──► FastAPI Serving Layer
                                                  │
                                                  ▼
                                  LangGraph Stateful Workflow
  [0. Input Guardrail (Prompt-Injection Block + PII Redaction)]
                    │
                    ▼
  [1. Query Router] ──► "docs" | "sql_api" | "hybrid" (both)
         ├──► [Hybrid Search: Dense + BM25 + Metadata Pre-Filter + RRF]
         │         └──► [Cross-Encoder Reranker] ──► [Relevance Grader] ──(poor)──► [Query Rewriter ≤ 2x]
         └──► [Safe Read-Only SQL Tool + Live Status & SLA Credit Calculator API]
                    │
                    ▼
  [2. Citation-Enforced Answer Synthesizer] ──► [3. Hallucination Verifier + Output PII Scrub]
```

### Key Architectural Decisions
- **Swappable Provider Layer (`src/agentic_rag/providers/`)**: Develop locally at zero API cost with **Ollama** (`qwen2.5:7b` + `nomic-embed-text`) or **FastEmbed ONNX**, and switch to **AWS Bedrock** (`Claude 3.5 Sonnet` + `Titan Embed v2`) via `LLM_PROVIDER=bedrock`.
- **Two-Stage Hybrid Retrieval (`src/agentic_rag/ingestion/`, `src/agentic_rag/retrieval/`)**:
  - *Stage 1 (High Recall)*: Qdrant metadata pre-filtering + parallel Dense + `Qdrant/bm25` sparse search merged with Reciprocal Rank Fusion (RRF).
  - *Stage 2 (High Precision)*: ONNX Cross-Encoder (`Xenova/ms-marco-MiniLM-L-6-v2`) reranks top-20 → top-5 with page-level inline citations (`[acme_cloud_sla_policy.pdf, p. 2]`).
- **Self-Correcting LangGraph Agents (`src/agentic_rag/agents/`)**: Corrective RAG (Relevance Grader + bounded Query Rewriter), Defense-in-Depth read-only SQL execution, deterministic SLA credit calculator API, and Self-RAG hallucination verification.
- **Production Ops (`src/agentic_rag/guardrails/`, `observability/`, `evals/`, `deploy/aws/`)**: Input/output PII & injection guardrails, LangFuse tracing, automated RAGAS / offline CI regression suite, multi-stage Dockerfile, and AWS ECS/EC2 + S3 + Bedrock manifests.

---

## Local Quickstart

```bash
# 1. Virtual environment & dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env

# 2. Generate realistic multi-page enterprise PDFs & seed SQL database
python scripts/generate_sample_pdfs.py
python scripts/seed_db.py

# 3. Run full test suite (all 6 phases)
pytest -v

# 4. Run live Hybrid Search vs Dense vs BM25 side-by-side demo
python scripts/ingest_and_query_demo.py --in-memory --provider fastembed

# 5. Run automated offline regression evaluation gate
python evals/run_ragas_eval.py --mode offline --in-memory --provider fastembed
```

### Run Full Stack Locally (FastAPI + Live UI + Qdrant + Postgres + Ollama)
```bash
# Pull local models once (if running native macOS Ollama)
ollama pull qwen2.5:7b
ollama pull nomic-embed-text

# Start Qdrant + PostgreSQL
docker compose up -d qdrant postgres

# Seed PostgreSQL & start FastAPI server
python scripts/seed_db.py
uvicorn agentic_rag.api.app:app --reload --port 8000
```
Open **http://localhost:8000/** to upload PDFs, toggle SSE vs WebSockets, and watch every LangGraph node execute in real time.

### AWS Deployment
See [deploy/aws/DEPLOYMENT_GUIDE.md](./deploy/aws/DEPLOYMENT_GUIDE.md) for ECS Fargate, EC2, S3 ingestion (`POST /api/v1/ingest/s3`), least-privilege IAM policy, and Bedrock setup.
