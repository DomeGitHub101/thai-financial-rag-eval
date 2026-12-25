"""Benchmark runner comparing Baseline Vector vs. BM25 vs. Hybrid RRF vs. Hybrid + Rerank."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from thai_fin_rag.config import Settings, get_settings
from thai_fin_rag.db import Database
from thai_fin_rag.eval.judge import FaithfulnessJudge, build_faithfulness_judge
from thai_fin_rag.eval.metrics import (
    GoldenItem,
    compute_citation_hit,
    compute_fact_recall_at_k,
    compute_guardrail_correct,
    compute_mrr,
    compute_percentile_ms,
    compute_recall_at_k,
)
from thai_fin_rag.generation.llm import LLMProvider, build_llm_provider
from thai_fin_rag.generation.schemas import QueryRequest
from thai_fin_rag.generation.service import RAGService
from thai_fin_rag.ingestion.embeddings import build_embedding_provider
from thai_fin_rag.retrieval.models import RetrievalMode
from thai_fin_rag.retrieval.reranker import build_reranker
from thai_fin_rag.retrieval.retriever import HybridRetriever

console = Console()


@dataclass
class ModeBenchmarkSummary:
    mode: str
    total_questions: int
    answerable_questions: int
    unanswerable_questions: int
    recall_at_5: float
    mrr_at_5: float
    faithfulness: float | None
    citation_accuracy: float | None
    unanswerable_refusal_rate: float | None
    p50_retrieval_ms: float
    p95_retrieval_ms: float
    p50_e2e_ms: float | None
    p95_e2e_ms: float | None
    fact_recall_at_5: float | None = None


def load_golden_set(path: Path) -> list[GoldenItem]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [GoldenItem.model_validate(item) for item in raw]


def evaluate_mode(
    mode: RetrievalMode,
    golden_items: list[GoldenItem],
    *,
    retriever: HybridRetriever,
    rag_service: RAGService | None = None,
    judge: FaithfulnessJudge | None = None,
    run_generation: bool = True,
    top_k: int = 5,
    llm_delay_s: float = 0.0,
    checkpoint_path: Path | None = None,
) -> tuple[ModeBenchmarkSummary, list[dict[str, Any]]]:
    """Evaluate a single retrieval mode over the Golden Set with optional checkpointing."""
    cached_by_id: dict[str, dict[str, Any]] = {}
    if checkpoint_path and checkpoint_path.exists():
        try:
            cached_list = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            cached_by_id = {entry["id"]: entry for entry in cached_list}
        except Exception:
            cached_by_id = {}

    per_item_logs: list[dict[str, Any]] = []

    for idx, item in enumerate(golden_items, start=1):
        is_unanswerable = item.category == "unanswerable"

        if item.id in cached_by_id:
            per_item_logs.append(cached_by_id[item.id])
            continue

        if run_generation and rag_service is not None:
            resp = rag_service.answer(
                QueryRequest(
                    query=item.question,
                    mode=mode,
                    top_k=top_k,
                    include_chunks=True,
                )
            )
            chunks = resp.retrieved_chunks
            ret_ms = resp.latency.retrieval_ms + resp.latency.rerank_ms
            e2e_ms = resp.latency.total_ms
        else:
            res = retriever.retrieve(item.question, mode=mode, top_k=top_k)
            chunks = res.chunks
            ret_ms = res.total_latency_ms
            resp = None
            e2e_ms = None

        recall = None
        mrr = None
        fact_recall = None
        if not is_unanswerable:
            recall = compute_recall_at_k(chunks, item.expected_sources, k=top_k)
            mrr = compute_mrr(chunks, item.expected_sources, k=top_k)
            fact_recall = compute_fact_recall_at_k(
                chunks, item.expected_sources, item.key_facts, k=top_k
            )

        faith_score = None
        cite_hit = None
        refusal_ok = None

        if resp is not None:
            cite_hit = compute_citation_hit(resp, item.expected_sources)
            if is_unanswerable:
                refusal_ok = compute_guardrail_correct(resp, is_unanswerable=True)

            if judge is not None:
                if resp.guardrail_triggered and resp.answer == "ไม่พบข้อมูลในเอกสาร" and is_unanswerable:
                    # Deterministic refusal on true unanswerable query saves 1 judge API call
                    faith_score = 1.0
                else:
                    verdict = judge.evaluate(item.question, resp.answer, chunks)
                    faith_score = verdict.score

            if llm_delay_s > 0 and not resp.guardrail_triggered:
                time.sleep(llm_delay_s)

        entry = {
            "id": item.id,
            "category": item.category,
            "question": item.question,
            "recall_at_5": recall,
            "mrr_at_5": mrr,
            "fact_recall_at_5": fact_recall,
            "faithfulness": faith_score,
            "citation_hit": cite_hit,
            "unanswerable_refused": refusal_ok,
            "retrieval_ms": round(ret_ms, 2),
            "e2e_ms": round(e2e_ms, 2) if e2e_ms is not None else None,
            "top_score": chunks[0].score if chunks else 0.0,
            "top_sources": [
                {"filename": c.filename, "page": c.page_number, "score": round(c.score, 4)}
                for c in chunks[:3]
            ],
            "answer": resp.answer if resp is not None else None,
            "guardrail_reason": resp.guardrail_reason if resp is not None else None,
        }
        per_item_logs.append(entry)

        if checkpoint_path and run_generation:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_path.write_text(
                json.dumps(per_item_logs, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            console.print(
                f"  [{idx:02d}/{len(golden_items)}] {item.id} ({item.category}) "
                f"recall={recall} faith={faith_score} e2e={entry['e2e_ms']}ms"
            )

    recalls = [x["recall_at_5"] for x in per_item_logs if x["recall_at_5"] is not None]
    mrrs = [x["mrr_at_5"] for x in per_item_logs if x["mrr_at_5"] is not None]
    fact_recalls = [
        x["fact_recall_at_5"] for x in per_item_logs if x.get("fact_recall_at_5") is not None
    ]
    retrieval_latencies = [x["retrieval_ms"] for x in per_item_logs]
    e2e_latencies = [x["e2e_ms"] for x in per_item_logs if x["e2e_ms"] is not None]
    faithfulness_scores = [x["faithfulness"] for x in per_item_logs if x["faithfulness"] is not None]
    citation_hits = [
        x["citation_hit"]
        for x in per_item_logs
        if x["category"] != "unanswerable" and x["citation_hit"] is not None
    ]
    unanswerable_correct = [
        x["unanswerable_refused"]
        for x in per_item_logs
        if x["category"] == "unanswerable" and x["unanswerable_refused"] is not None
    ]

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    summary = ModeBenchmarkSummary(
        mode=mode,
        total_questions=len(golden_items),
        answerable_questions=len(recalls),
        unanswerable_questions=sum(1 for i in golden_items if i.category == "unanswerable"),
        recall_at_5=_avg(recalls),
        mrr_at_5=_avg(mrrs),
        faithfulness=_avg(faithfulness_scores) if faithfulness_scores else None,
        citation_accuracy=_avg(citation_hits) if citation_hits else None,
        unanswerable_refusal_rate=(
            round(sum(unanswerable_correct) / len(unanswerable_correct), 4)
            if unanswerable_correct
            else None
        ),
        p50_retrieval_ms=compute_percentile_ms(retrieval_latencies, 50),
        p95_retrieval_ms=compute_percentile_ms(retrieval_latencies, 95),
        p50_e2e_ms=compute_percentile_ms(e2e_latencies, 50) if e2e_latencies else None,
        p95_e2e_ms=compute_percentile_ms(e2e_latencies, 95) if e2e_latencies else None,
        fact_recall_at_5=_avg(fact_recalls) if fact_recalls else None,
    )
    return summary, per_item_logs


def format_markdown_table(summaries: list[ModeBenchmarkSummary]) -> str:
    """Format benchmark comparison table for README.md."""
    labels = {
        "baseline_vector": "Baseline (Dense Vector)",
        "bm25": "BM25 (Thai Tokenized)",
        "hybrid_rrf": "Hybrid (BM25 + Vector + RRF)",
        "hybrid_rerank": "Hybrid + Cross-Encoder Rerank",
    }
    lines = [
        "| Pipeline Mode | Recall@5 | MRR@5 | Faithfulness | Citation Acc | Refusal Acc (Unanswerable) | Retrieval p95 (ms) | E2E p95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        label = labels.get(s.mode, s.mode)
        faith = f"{s.faithfulness * 100:.1f}%" if s.faithfulness is not None else "N/A"
        cite = f"{s.citation_accuracy * 100:.1f}%" if s.citation_accuracy is not None else "N/A"
        refusal = (
            f"{s.unanswerable_refusal_rate * 100:.1f}%"
            if s.unanswerable_refusal_rate is not None
            else "N/A"
        )
        e2e = f"{s.p95_e2e_ms:.1f}" if s.p95_e2e_ms is not None else "N/A"
        lines.append(
            f"| **{label}** | {s.recall_at_5 * 100:.1f}% | {s.mrr_at_5 * 100:.1f}% | "
            f"{faith} | {cite} | {refusal} | {s.p95_retrieval_ms:.1f} | {e2e} |"
        )
    return "\n".join(lines)


def run_benchmark(
    golden_path: Path,
    *,
    modes: list[RetrievalMode],
    run_generation: bool = True,
    output_path: Path = Path("eval/results/benchmark_latest.json"),
    settings: Settings | None = None,
    llm_delay_s: float = 0.0,
    judge_modes: set[str] | None = None,
) -> list[ModeBenchmarkSummary]:
    cfg = settings or get_settings()
    golden = load_golden_set(golden_path)

    db = Database(cfg.database_url)
    embedder = build_embedding_provider(cfg)
    reranker = build_reranker(cfg)
    retriever = HybridRetriever(db=db, embedder=embedder, reranker=reranker, settings=cfg)
    retriever.refresh_bm25_index()

    llm: LLMProvider | None = build_llm_provider(cfg) if run_generation else None
    rag_service = (
        RAGService(retriever=retriever, llm=llm, settings=cfg)
        if run_generation and llm is not None
        else None
    )
    judge = build_faithfulness_judge(cfg) if run_generation else None

    summaries: list[ModeBenchmarkSummary] = []
    details: dict[str, Any] = {}

    for mode in modes:
        mode_run_gen = run_generation and (judge_modes is None or mode in judge_modes)
        console.print(
            f"[cyan]Evaluating mode:[/cyan] {mode} ({len(golden)} questions, gen={mode_run_gen})..."
        )
        ckpt = output_path.parent / f".checkpoint_{mode}.tmp.json" if mode_run_gen else None
        summary, logs = evaluate_mode(
            mode,
            golden,
            retriever=retriever,
            rag_service=rag_service if mode_run_gen else None,
            judge=judge if mode_run_gen else None,
            run_generation=mode_run_gen,
            top_k=cfg.final_top_k,
            llm_delay_s=llm_delay_s,
            checkpoint_path=ckpt,
        )
        summaries.append(summary)
        details[mode] = {"summary": asdict(summary), "items": logs}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "golden_set": str(golden_path),
        "markdown_table": format_markdown_table(summaries),
        "summaries": [asdict(s) for s in summaries],
        "details": details,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    table = Table(title="RAG Benchmark Results")
    table.add_column("Mode", style="cyan")
    table.add_column("Recall@5", justify="right", style="green")
    table.add_column("MRR@5", justify="right")
    table.add_column("Facts@5", justify="right")
    table.add_column("Faithfulness", justify="right")
    table.add_column("Refusal Acc", justify="right")
    table.add_column("Ret p95 (ms)", justify="right")
    table.add_column("E2E p95 (ms)", justify="right")

    for s in summaries:
        table.add_row(
            s.mode,
            f"{s.recall_at_5 * 100:.1f}%",
            f"{s.mrr_at_5 * 100:.1f}%",
            f"{s.fact_recall_at_5 * 100:.1f}%" if s.fact_recall_at_5 is not None else "N/A",
            f"{s.faithfulness * 100:.1f}%" if s.faithfulness is not None else "N/A",
            f"{s.unanswerable_refusal_rate * 100:.1f}%" if s.unanswerable_refusal_rate is not None else "N/A",
            f"{s.p95_retrieval_ms:.1f}",
            f"{s.p95_e2e_ms:.1f}" if s.p95_e2e_ms is not None else "N/A",
        )
    console.print(table)
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Thai Financial RAG Benchmark Suite")
    parser.add_argument(
        "--golden",
        type=Path,
        default=Path("eval/golden_set.json"),
        help="Path to golden Q&A dataset JSON",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["baseline_vector", "bm25", "hybrid_rrf", "hybrid_rerank"],
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Evaluate retrieval Recall@5 / MRR / latency without calling LLM",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval/results/benchmark_latest.json"),
    )
    parser.add_argument(
        "--llm-delay",
        type=float,
        default=0.5,
        help="Optional delay in seconds between LLM calls for Free Tier rate limits",
    )
    parser.add_argument(
        "--judge-modes",
        nargs="+",
        default=None,
        help="Optional subset of modes to run full LLM generation + Faithfulness judging on",
    )
    args = parser.parse_args()
    run_benchmark(
        args.golden,
        modes=args.modes,
        run_generation=not args.retrieval_only,
        output_path=args.output,
        llm_delay_s=args.llm_delay,
        judge_modes=set(args.judge_modes) if args.judge_modes else None,
    )


if __name__ == "__main__":
    main()
