"""Automated Golden Set evaluation test suite (run with pytest -m eval)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from thai_fin_rag.config import get_settings
from thai_fin_rag.eval.runner import run_benchmark

GOLDEN_PATH = Path("eval/golden_set.json")


@pytest.mark.eval
def test_hybrid_rerank_outperforms_baseline_on_golden_set() -> None:
    assert GOLDEN_PATH.exists(), f"Missing Golden Set: {GOLDEN_PATH}"
    settings = get_settings()
    run_gen = os.getenv("EVAL_RETRIEVAL_ONLY", "0") != "1"
    llm_delay_s = float(os.getenv("EVAL_LLM_DELAY_S", "0.5"))
    judge_modes_env = os.getenv("EVAL_JUDGE_MODES")
    judge_modes = set(judge_modes_env.split(",")) if judge_modes_env else None

    summaries = run_benchmark(
        GOLDEN_PATH,
        modes=["baseline_vector", "bm25", "hybrid_rrf", "hybrid_rerank"],
        run_generation=run_gen,
        output_path=Path("eval/results/benchmark_latest.json"),
        settings=settings,
        llm_delay_s=llm_delay_s,
        judge_modes=judge_modes,
    )
    by_mode = {s.mode: s for s in summaries}
    baseline = by_mode["baseline_vector"]
    hybrid_rerank = by_mode["hybrid_rerank"]

    # Core quality gates
    assert hybrid_rerank.recall_at_5 >= 0.80, (
        f"Expected Hybrid+Rerank Recall@5 >= 0.80, got {hybrid_rerank.recall_at_5}"
    )
    assert hybrid_rerank.recall_at_5 >= baseline.recall_at_5, (
        f"Hybrid+Rerank ({hybrid_rerank.recall_at_5}) did not beat or match "
        f"Baseline ({baseline.recall_at_5})"
    )
    assert hybrid_rerank.p95_retrieval_ms < 2500.0, (
        f"Retrieval p95 latency too high: {hybrid_rerank.p95_retrieval_ms}ms"
    )

    if run_gen:
        assert hybrid_rerank.faithfulness is not None and hybrid_rerank.faithfulness >= 0.80
        assert (
            hybrid_rerank.unanswerable_refusal_rate is not None
            and hybrid_rerank.unanswerable_refusal_rate >= 0.75
        )
