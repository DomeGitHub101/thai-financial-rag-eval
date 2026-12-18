"""Unit tests for Pydantic citation schemas, guardrails, RAGService, and FastAPI."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from thai_fin_rag.api.app import create_app
from thai_fin_rag.config import Settings
from thai_fin_rag.generation.guardrails import (
    check_relevance_guardrail,
    verify_and_sanitize_citations,
)
from thai_fin_rag.generation.llm import LLMProvider, MockLLMProvider
from thai_fin_rag.generation.schemas import (
    NOT_FOUND_ANSWER,
    Citation,
    LLMGeneratedAnswer,
    QueryRequest,
)
from thai_fin_rag.generation.service import RAGService
from thai_fin_rag.retrieval.models import RetrievalResult, RetrievedChunk


def _sample_chunk(score: float = 0.85, rerank_score: float | None = 0.85) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=1,
        filename="bot_credit_card.pdf",
        page_number=3,
        chunk_index=0,
        chunk_type="text",
        content="เพดานอัตราดอกเบี้ยบัตรเครดิตกำหนดไว้ไม่เกินร้อยละ 16 ต่อปี",
        score=score,
        rerank_score=rerank_score,
    )


def test_pydantic_requires_citations_when_found() -> None:
    with pytest.raises(ValidationError):
        LLMGeneratedAnswer(is_found=True, answer="อัตราดอกเบี้ย 16%", citations=[])


def test_pydantic_forces_not_found_answer_when_is_found_false() -> None:
    out = LLMGeneratedAnswer(
        is_found=False,
        answer="อาจจะ 20% มั้ง",
        citations=[Citation(filename="x.pdf", page_number=1)],
    )
    assert out.answer == NOT_FOUND_ANSWER
    assert out.citations == []


def test_pre_generation_guardrail_refuses_low_rerank_score() -> None:
    settings = Settings(min_rerank_score=0.25)
    retrieval = RetrievalResult(
        query="ราคาทองคำพรุ่งนี้เท่าไร",
        mode="hybrid_rerank",
        chunks=[_sample_chunk(score=0.08, rerank_score=0.08)],
        top_score=0.08,
        retrieval_latency_ms=10.0,
        rerank_latency_ms=15.0,
        total_latency_ms=25.0,
    )
    should_refuse, reason = check_relevance_guardrail(retrieval, settings)
    assert should_refuse is True
    assert reason is not None and "rerank_score_below_threshold" in reason


def test_post_generation_guardrail_filters_hallucinated_citations() -> None:
    chunks = [_sample_chunk()]
    fake_output = LLMGeneratedAnswer(
        is_found=True,
        answer="ดอกเบี้ย 16%",
        citations=[Citation(filename="nonexistent.pdf", page_number=99)],
    )
    verified, triggered, reason = verify_and_sanitize_citations(fake_output, chunks)
    assert triggered is True
    assert reason == "hallucinated_citations_filtered"
    assert verified.is_found is False
    assert verified.answer == NOT_FOUND_ANSWER


class _FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks
        self.embedder = None

    def retrieve(self, query: str, mode="hybrid_rerank", top_k=5, filename_filter=None):
        top_score = self._chunks[0].score if self._chunks else 0.0
        return RetrievalResult(
            query=query,
            mode=mode,
            chunks=self._chunks[:top_k],
            top_score=top_score,
            retrieval_latency_ms=5.0,
            rerank_latency_ms=8.0,
            total_latency_ms=13.0,
        )

    def refresh_bm25_index(self) -> int:
        return len(self._chunks)


class _FakeDB:
    def health_check(self):
        return {"status": "ok", "documents": 1, "chunks": 1}

    def list_documents(self):
        return [{"id": 1, "filename": "bot_credit_card.pdf", "total_pages": 5, "chunk_count": 10}]


class _NeverCalledLLM(LLMProvider):
    def generate(self, query, chunks):
        raise AssertionError("LLM should not be called when pre-generation guardrail triggers")


def test_rag_service_short_circuits_low_score() -> None:
    settings = Settings(min_rerank_score=0.30)
    service = RAGService(
        retriever=_FakeRetriever([_sample_chunk(score=0.05, rerank_score=0.05)]),  # type: ignore[arg-type]
        llm=_NeverCalledLLM(),
        settings=settings,
    )
    resp = service.answer(QueryRequest(query="คำถามนอกเรื่อง"))
    assert resp.is_found is False
    assert resp.answer == NOT_FOUND_ANSWER
    assert resp.guardrail_triggered is True
    assert resp.latency.generation_ms == 0.0


def test_fastapi_endpoints_with_valid_citation() -> None:
    settings = Settings(llm_provider="mock", embedding_provider="mock", reranker_provider="none")
    service = RAGService(
        retriever=_FakeRetriever([_sample_chunk(score=0.92, rerank_score=0.92)]),  # type: ignore[arg-type]
        llm=MockLLMProvider(),
        settings=settings,
    )
    app = create_app(settings=settings, db=_FakeDB(), rag_service=service)  # type: ignore[arg-type]

    with TestClient(app) as client:
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "Thai Financial RAG" in r_home.text

        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["database"]["documents"] == 1

        r_docs = client.get("/documents")
        assert r_docs.status_code == 200
        assert r_docs.json()["count"] == 1

        r_query = client.post(
            "/query",
            json={"query": "เพดานดอกเบี้ยบัตรเครดิตกี่เปอร์เซ็นต์", "mode": "hybrid_rerank"},
        )
        assert r_query.status_code == 200
        body = r_query.json()
        assert body["is_found"] is True
        assert body["citations"][0]["filename"] == "bot_credit_card.pdf"
        assert body["citations"][0]["page_number"] == 3
