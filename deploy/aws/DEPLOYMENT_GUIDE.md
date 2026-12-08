# AWS Deployment Guide (ECS Fargate / EC2 + S3 + Bedrock)

Because all LLM & embedding calls go through `src/agentic_rag/providers/`, moving from local **Ollama** to **AWS Bedrock** requires zero application code changes—only environment variables (`LLM_PROVIDER=bedrock`, `EMBEDDING_PROVIDER=bedrock`) and an IAM role.

---

## 1. Prerequisites
1. **Enable Bedrock Model Access** in AWS Console (`us-east-1`):
   - `anthropic.claude-3-5-sonnet-20241022-v2:0`
   - `amazon.titan-embed-text-v2:0`
2. **Create an S3 Bucket** & upload enterprise PDFs with metadata tags:
   ```bash
   aws s3 mb s3://agentic-rag-enterprise-docs --region us-east-1
   aws s3 cp data/raw_docs/acme_cloud_sla_policy.pdf \
     s3://agentic-rag-enterprise-docs/policies/acme_cloud_sla_policy.pdf \
     --metadata department=operations,doc_type=policy,effective_year=2026,doc_id=POL-SLA-2026
   ```
3. **Create a Least-Privilege IAM Role** (`agentic-rag-task-role`) using [`iam-task-policy.json`](./iam-task-policy.json) (no long-lived AWS access keys in containers!).

---

## Option A: AWS ECS Fargate (Production Serverless Containers)
1. **Build & Push Image to Amazon ECR:**
   ```bash
   aws ecr create-repository --repository-name agentic-rag-platform --region us-east-1
   aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <AWS_ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com
   docker build --platform linux/amd64 -t agentic-rag-platform:latest .
   docker tag agentic-rag-platform:latest <AWS_ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/agentic-rag-platform:latest
   docker push <AWS_ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/agentic-rag-platform:latest
   ```
2. **Store Runtime Secrets in SSM Parameter Store:**
   - `/agentic-rag/DATABASE_URL` (Amazon RDS PostgreSQL)
   - `/agentic-rag/QDRANT_URL` & `/agentic-rag/QDRANT_API_KEY` (Qdrant Cloud or ECS sidecar)
   - `/agentic-rag/LANGFUSE_PUBLIC_KEY` & `/agentic-rag/LANGFUSE_SECRET_KEY`
3. **Register & Deploy ECS Service:**
   Replace `<AWS_ACCOUNT_ID>` in [`ecs-task-definition.json`](./ecs-task-definition.json) and register:
   ```bash
   aws ecs register-task-definition --cli-input-json file://deploy/aws/ecs-task-definition.json
   ```
   Attach an **Application Load Balancer (ALB)** with health check path `/health` and idle timeout ≥ 120s (to keep SSE & WebSocket streams open).

---

## Option B: Single-VM AWS EC2 Deployment (Fast & Budget-Friendly)
1. Launch a `t3.medium` (or larger) EC2 instance with IAM Instance Profile attached (`iam-task-policy.json`).
2. Clone the repository on the EC2 instance and run:
   ```bash
   chmod +x deploy/aws/deploy_ec2.sh
   ./deploy/aws/deploy_ec2.sh
   ```
3. Trigger S3 ingestion into Qdrant:
   ```bash
   curl -X POST http://127.0.0.1:8000/api/v1/ingest/s3 \
     -H "Content-Type: application/json" \
     -d '{"prefix": "policies/", "recreate_collection": true}'
   ```
