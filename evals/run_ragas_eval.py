"""Automated Offline & RAGAS Evaluation Runner (CI Regression Testing).

Computes the three core enterprise RAG quality metrics:
  1. Context Recall   — Did Hybrid Search + Reranking retrieve the ground-truth facts & sources?
  2. Faithfulness     — Are the claims in the generated answer grounded in the retrieved context?
  3. Answer Relevancy — Does the answer address the question and cover expected key facts?

Modes:
  --mode offline  Fast deterministic regression gate (runs in <2s in CI without an LLM daemon)
  --mode ragas    Full RAGAS LLM-as-a-judge evaluation using configured Ollama / AWS Bedrock models

Usage:
  python evals/run_ragas_eval.py --mode offline --in-memory --provider fastembed
  python evals/run_ragas_eval.py --mode ragas
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agentic_rag.config import Settings, get_settings
from agentic_rag.ingestion import (
    FastEmbedBM25Encoder,
    HybridIndexer,
    create_qdrant_client,
    load_directory_chunks,
)
from agentic_rag.providers import get_chat_model, get_embeddings
from agentic_rag.retrieval import CrossEncoderReranker, HybridRetriever, MetadataFilter

EVALS_DIR = Path(__file__).resolve().parent
GOLDEN_DATASET_PATH = EVALS_DIR / "golden_dataset.json"
REPORT_OUTPUT_PATH = EVALS_DIR / "latest_eval_report.json"

WORD_RE = re.compile(r"[A-Za-z0-9%$-]+")


class EvalThresholds(BaseModel):
    context_recall: float = Field(default=0.75, ge=0.0, le=1.0)
    faithfulness: float = Field(default=0.75, ge=0.0, le=1.0)
    answer_relevancy: float = Field(default=0.70, ge=0.0, le=1.0)


def load_golden_dataset(path: Path = GOLDEN_DATASET_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _fact_coverage(text: str, facts: list[str]) -> float:
    if not facts:
        return 1.0
    low = text.lower()
    hits = sum(1 for fact in facts if fact.lower() in low)
    return hits / len(facts)


def _token_support_ratio(answer: str, contexts: list[str]) -> float:
    """Measure what fraction of informative answer tokens are grounded in retrieved contexts."""
    stop = {"the", "and", "for", "that", "with", "from", "are", "this", "have", "not", "can", "into"}
    ans_tokens = {t.lower() for t in WORD_RE.findall(answer) if len(t) > 2 and t.lower() not in stop}
    if not ans_tokens:
        return 0.0
    ctx_tokens = {t.lower() for ctx in contexts for t in WORD_RE.findall(ctx)}
    return len(ans_tokens & ctx_tokens) / len(ans_tokens)


def run_offline_evaluation(
    *,
    retriever: HybridRetriever,
    dataset: list[dict[str, Any]] | None = None,
    answers_by_id: dict[str, str] | None = None,
    thresholds: EvalThresholds | None = None,
) -> dict[str, Any]:
    """Run deterministic offline regression checks across the golden dataset."""
    cases = dataset or load_golden_dataset()
    limits = thresholds or EvalThresholds()
    case_results: list[dict[str, Any]] = []

    for case in cases:
        mfilter = MetadataFilter(department=case["department"]) if case.get("department") else None
        retrieved = retriever.retrieve(
            case["question"],
            mode="hybrid_rerank",
            metadata_filter=mfilter,
            top_k=12,
            top_n=4,
        )
        contexts = [c.text for c in retrieved]
        joined_context = "\n".join(contexts)
        retrieved_sources = {c.source for c in retrieved}

        # 1. Context Recall: fact presence in retrieved chunks + expected source hit
        fact_recall = _fact_coverage(joined_context, case.get("expected_facts", []))
        expected_sources = set(case.get("expected_sources", []))
        source_hit = 1.0 if (not expected_sources or bool(expected_sources & retrieved_sources)) else 0.0
        context_recall = round(0.75 * fact_recall + 0.25 * source_hit, 4)

        # Answer under test (either live orchestrator output or extractive reference baseline)
        answer = (answers_by_id or {}).get(case["id"]) or case["expected_answer"]

        # 2. Faithfulness: how well informative tokens in the answer are supported by retrieved context
        faithfulness = round(_token_support_ratio(answer, contexts), 4) if contexts else 0.0

        # 3. Answer Relevancy: coverage of expected facts in the answer
        answer_relevancy = round(_fact_coverage(answer, case.get("expected_facts", [])), 4)

        case_results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "question": case["question"],
                "retrieved_citations": [c.citation for c in retrieved],
                "context_recall": context_recall,
                "faithfulness": faithfulness,
                "answer_relevancy": answer_relevancy,
            }
        )

    n = max(len(case_results), 1)
    averages = {
        "context_recall": round(sum(r["context_recall"] for r in case_results) / n, 4),
        "faithfulness": round(sum(r["faithfulness"] for r in case_results) / n, 4),
        "answer_relevancy": round(sum(r["answer_relevancy"] for r in case_results) / n, 4),
    }

    passed = (
        averages["context_recall"] >= limits.context_recall
        and averages["faithfulness"] >= limits.faithfulness
        and averages["answer_relevancy"] >= limits.answer_relevancy
    )

    return {
        "mode": "offline",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "total_cases": len(case_results),
        "averages": averages,
        "thresholds": limits.model_dump(),
        "passed": passed,
        "cases": case_results,
    }


def run_ragas_llm_evaluation(
    *,
    retriever: HybridRetriever,
    settings: Settings,
    dataset: list[dict[str, Any]] | None = None,
    thresholds: EvalThresholds | None = None,
) -> dict[str, Any]:
    """Run full RAGAS LLM-as-a-judge evaluation (requires `pip install -e '.[eval]'`)."""
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import answer_relevancy, context_recall, faithfulness
    except ImportError as exc:
        raise RuntimeError(
            "RAGAS optional dependencies are not installed. Run: pip install -e '.[eval]'"
        ) from exc

    cases = dataset or load_golden_dataset()
    limits = thresholds or EvalThresholds()

    llm = get_chat_model(temperature=0.0, settings=settings)
    embeddings = get_embeddings(settings=settings)

    rows = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
    for case in cases:
        mfilter = MetadataFilter(department=case["department"]) if case.get("department") else None
        chunks = retriever.retrieve(case["question"], mode="hybrid_rerank", metadata_filter=mfilter)
        contexts = [c.text for c in chunks]

        # Generate answer strictly from retrieved context
        prompt = (
            "Answer concisely using ONLY this context:\n"
            + "\n\n".join(contexts)
            + f"\n\nQuestion: {case['question']}"
        )
        ans = llm.invoke(prompt).content
        rows["question"].append(case["question"])
        rows["answer"].append(ans if isinstance(ans, str) else str(ans))
        rows["contexts"].append(contexts)
        rows["ground_truth"].append(case["expected_answer"])

    hf_ds = Dataset.from_dict(rows)
    result = evaluate(
        hf_ds,
        metrics=[faithfulness, context_recall, answer_relevancy],
        llm=LangchainLLMWrapper(llm),
        embeddings=LangchainEmbeddingsWrapper(embeddings),
    )
    scores = result.to_pandas()[["faithfulness", "context_recall", "answer_relevancy"]].mean().to_dict()
    averages = {k: round(float(v), 4) for k, v in scores.items()}

    passed = (
        averages["context_recall"] >= limits.context_recall
        and averages["faithfulness"] >= limits.faithfulness
        and averages["answer_relevancy"] >= limits.answer_relevancy
    )
    return {
        "mode": "ragas",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "total_cases": len(cases),
        "averages": averages,
        "thresholds": limits.model_dump(),
        "passed": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Offline / RAGAS Regression Evaluation")
    parser.add_argument("--mode", choices=["offline", "ragas"], default="offline")
    parser.add_argument("--in-memory", action="store_true")
    parser.add_argument("--provider", choices=["ollama", "bedrock", "fastembed"], default=None)
    args = parser.parse_args()

    base = get_settings()
    cfg = Settings(embedding_provider=args.provider or base.embedding_provider)

    chunks = load_directory_chunks(cfg.raw_docs_dir)
    client = create_qdrant_client(settings=cfg, in_memory=args.in_memory)
    dense = get_embeddings(settings=cfg)
    sparse = FastEmbedBM25Encoder()

    indexer = HybridIndexer(
        client=client,
        dense_embeddings=dense,
        sparse_encoder=sparse,
        collection_name=cfg.qdrant_collection,
    )
    indexer.index_chunks(chunks, recreate_collection=True)

    retriever = HybridRetriever(
        client=client,
        dense_embeddings=dense,
        sparse_encoder=sparse,
        reranker=CrossEncoderReranker(model_name=cfg.reranker_model),
        collection_name=cfg.qdrant_collection,
    )

    if args.mode == "offline":
        report = run_offline_evaluation(retriever=retriever)
    else:
        report = run_ragas_llm_evaluation(retriever=retriever, settings=cfg)

    REPORT_OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["averages"], indent=2))
    print(f"Status: {'PASSED' if report['passed'] else 'FAILED'} (report -> {REPORT_OUTPUT_PATH})")
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
