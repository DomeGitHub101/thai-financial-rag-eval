"""Unit tests for evaluation metrics and benchmark formatting."""

from pathlib import Path

from thai_fin_rag.eval.judge import LexicalFaithfulnessJudge
from thai_fin_rag.eval.metrics import (
    ExpectedSource,
    compute_citation_hit,
    compute_fact_recall_at_k,
    compute_guardrail_correct,
    compute_mrr,
    compute_percentile_ms,
    compute_recall_at_k,
)
from thai_fin_rag.eval.runner import ModeBenchmarkSummary, format_markdown_table, load_golden_set
from thai_fin_rag.generation.schemas import (
    NOT_FOUND_ANSWER,
    Citation,
    LatencyBreakdown,
    RAGResponse,
)
from thai_fin_rag.retrieval.models import RetrievedChunk


def test_recall_and_mrr_metrics() -> None:
    chunks = [
        RetrievedChunk(chunk_id=1, filename="a.pdf", page_number=1, chunk_index=0, content="x", score=0.9),
        RetrievedChunk(chunk_id=2, filename="b.pdf", page_number=4, chunk_index=0, content="y", score=0.8),
        RetrievedChunk(chunk_id=3, filename="c.pdf", page_number=2, chunk_index=0, content="z", score=0.7),
    ]
    expected = [ExpectedSource(filename="b.pdf", pages=[4, 5])]
    assert compute_recall_at_k(chunks, expected, k=5) == 1.0
    assert compute_mrr(chunks, expected, k=5) == 0.5
    assert compute_recall_at_k(chunks, expected, k=1) == 0.0


def test_fact_recall_needs_the_answer_text_not_just_the_page() -> None:
    def chunk(cid: int, text: str, page: int = 4) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=cid, filename="b.pdf", page_number=page, chunk_index=cid, content=text, score=0.9
        )

    expected = [ExpectedSource(filename="b.pdf", pages=[4])]
    facts = ["50,000", "200,000"]
    heading_only = [chunk(1, "ต้องเปรียบเทียบใบหน้า")]
    assert compute_recall_at_k(heading_only, expected) == 1.0
    assert compute_fact_recall_at_k(heading_only, expected, facts) == 0.0
    answer = [chunk(2, "ตั้งแต่ 50,000 บาท หรือ\nครบทุก 200,000 บาท")]
    assert compute_fact_recall_at_k(answer, expected, facts) == 1.0
    # Wrong page, partial numbers and items without key facts do not count
    assert compute_fact_recall_at_k([chunk(3, "50,000", page=9)], expected, facts) == 0.0
    assert compute_fact_recall_at_k([chunk(4, "15,000 บาท")], expected, ["15"]) == 0.0
    assert compute_fact_recall_at_k(answer, expected, []) is None


def test_guardrail_and_citation_metrics() -> None:
    refused = RAGResponse(
        query="นอกเรื่อง",
        answer=NOT_FOUND_ANSWER,
        is_found=False,
        citations=[],
        guardrail_triggered=True,
        retrieval_mode="hybrid_rerank",
        top_score=0.05,
        latency=LatencyBreakdown(retrieval_ms=5, rerank_ms=5, generation_ms=0, total_ms=10),
    )
    assert compute_guardrail_correct(refused, is_unanswerable=True) is True
    assert compute_citation_hit(refused, []) == 1.0

    answered = RAGResponse(
        query="ดอกเบี้ยเท่าไร",
        answer="16% ต่อปี",
        is_found=True,
        citations=[Citation(filename="a.pdf", page_number=2)],
        retrieval_mode="hybrid_rerank",
        top_score=0.9,
        latency=LatencyBreakdown(retrieval_ms=5, rerank_ms=5, generation_ms=200, total_ms=210),
    )
    assert compute_citation_hit(answered, [ExpectedSource(filename="a.pdf", pages=[2])]) == 1.0
    assert compute_percentile_ms([10, 20, 30, 40, 100], 95) == 88.0


def test_lexical_faithfulness_and_markdown_table() -> None:
    judge = LexicalFaithfulnessJudge()
    chunks = [
        RetrievedChunk(
            chunk_id=1,
            filename="bot.pdf",
            page_number=1,
            chunk_index=0,
            content="อัตราดอกเบี้ยบัตรเครดิตไม่เกิน 16% ต่อปี",
            score=0.9,
        )
    ]
    verdict = judge.evaluate("ดอกเบี้ยบัตรเครดิตเท่าไร", "ดอกเบี้ยบัตรเครดิตไม่เกิน 16% ต่อปี", chunks)
    assert verdict.score >= 0.8

    md = format_markdown_table(
        [
            ModeBenchmarkSummary(
                mode="baseline_vector",
                total_questions=45,
                answerable_questions=37,
                unanswerable_questions=8,
                recall_at_5=0.75,
                mrr_at_5=0.60,
                faithfulness=0.82,
                citation_accuracy=0.78,
                unanswerable_refusal_rate=0.75,
                p50_retrieval_ms=18.0,
                p95_retrieval_ms=32.0,
                p50_e2e_ms=850.0,
                p95_e2e_ms=1450.0,
            ),
            ModeBenchmarkSummary(
                mode="hybrid_rerank",
                total_questions=45,
                answerable_questions=37,
                unanswerable_questions=8,
                recall_at_5=0.95,
                mrr_at_5=0.88,
                faithfulness=0.96,
                citation_accuracy=0.94,
                unanswerable_refusal_rate=1.0,
                p50_retrieval_ms=65.0,
                p95_retrieval_ms=110.0,
                p50_e2e_ms=920.0,
                p95_e2e_ms=1580.0,
            ),
        ]
    )
    assert "Baseline (Dense Vector)" in md
    assert "Hybrid + Cross-Encoder Rerank" in md


def test_golden_set_schema_and_balance() -> None:
    golden_path = Path("eval/golden_set.json")
    assert golden_path.exists()
    items = load_golden_set(golden_path)
    assert len(items) >= 40
    unanswerable = [i for i in items if i.category == "unanswerable"]
    answerable = [i for i in items if i.category != "unanswerable"]
    assert len(unanswerable) >= 5
    assert all(len(i.expected_sources) >= 1 for i in answerable)
    assert all(len(i.expected_sources) == 0 for i in unanswerable)
