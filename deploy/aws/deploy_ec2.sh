#!/usr/bin/env bash
# Turnkey AWS EC2 Deployment Script (Amazon Linux 2023 / Ubuntu 22.04+)
# Deploys FastAPI + LangGraph + Qdrant + PostgreSQL wired to AWS Bedrock & S3.

set -euo pipefail

echo "[1/4] Verifying Docker & Docker Compose..."
docker --version
docker compose version

echo "[2/4] Ensuring production .env file exists..."
if [ ! -f .env ]; then
  cp .env.example .env
  sed -i 's/^APP_ENV=.*/APP_ENV=production/' .env
  sed -i 's/^LLM_PROVIDER=.*/LLM_PROVIDER=bedrock/' .env
  sed -i 's/^EMBEDDING_PROVIDER=.*/EMBEDDING_PROVIDER=bedrock/' .env
  echo "Created .env configured for AWS Bedrock. Review .env before production traffic."
fi

echo "[3/4] Building and starting Qdrant, PostgreSQL, and FastAPI containers..."
docker compose up -d --build qdrant postgres api

echo "[4/4] Seeding PostgreSQL and verifying /health..."
docker compose exec -T api python scripts/seed_db.py
sleep 3
curl -fsS http://127.0.0.1:8000/health
echo ""
echo "Deployment complete! Open http://<EC2-PUBLIC-IP>:8000/ or POST /api/v1/ingest/s3."
