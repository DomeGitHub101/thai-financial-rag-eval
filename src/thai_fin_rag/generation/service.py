"""End-to-end RAG orchestration service combining retrieval, guardrails, and LLM."""

from __future__ import annotations

import time

from thai_fin_rag.config import Settings, get_settings
from thai_fin_rag.generation.guardrails import (
    check_relevance_guardrail,
    verify_and_sanitize_citations,
)
from thai_fin_rag.generation.llm import LLMProvider
from thai_fin_rag.generation.schemas import (
    NOT_FOUND_ANSWER,
    LatencyBreakdown,
    QueryRequest,
    RAGResponse,
)
from thai_fin_rag.retrieval.retriever import HybridRetriever


class RAGService:
    """Orchestrates retrieval, threshold guardrails, LLM generation, and citation verification."""

    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        llm: LLMProvider,
        settings: Settings | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.settings = settings or get_settings()

    def answer(self, request: QueryRequest) -> RAGResponse:
        t_start = time.perf_counter()

        retrieval = self.retriever.retrieve(
            request.query,
            mode=request.mode,
            top_k=request.top_k,
            filename_filter=request.filename_filter,
        )

        # Layer 1 Guardrail: Pre-generation relevance score check
        should_refuse, reason = check_relevance_guardrail(retrieval, self.settings)
        if should_refuse:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return RAGResponse(
                query=request.query,
                answer=NOT_FOUND_ANSWER,
                is_found=False,
                citations=[],
                guardrail_triggered=True,
                guardrail_reason=reason,
                retrieval_mode=request.mode,
                top_score=retrieval.top_score,
                latency=LatencyBreakdown(
                    retrieval_ms=retrieval.retrieval_latency_ms,
                    rerank_ms=retrieval.rerank_latency_ms,
                    generation_ms=0.0,
                    total_ms=round(total_ms, 2),
                ),
                retrieved_chunks=retrieval.chunks if request.include_chunks else [],
            )

        # LLM Generation with Pydantic structured output
        t_gen = time.perf_counter()
        raw_answer = self.llm.generate(request.query, retrieval.chunks)
        gen_ms = (time.perf_counter() - t_gen) * 1000.0

        # Layer 2 Guardrail: Post-generation citation verification
        verified, post_triggered, post_reason = verify_and_sanitize_citations(
            raw_answer, retrieval.chunks
        )

        total_ms = (time.perf_counter() - t_start) * 1000.0
        return RAGResponse(
            query=request.query,
            answer=verified.answer,
            is_found=verified.is_found,
            citations=verified.citations,
            guardrail_triggered=post_triggered,
            guardrail_reason=post_reason,
            retrieval_mode=request.mode,
            top_score=retrieval.top_score,
            latency=LatencyBreakdown(
                retrieval_ms=retrieval.retrieval_latency_ms,
                rerank_ms=retrieval.rerank_latency_ms,
                generation_ms=round(gen_ms, 2),
                total_ms=round(total_ms, 2),
            ),
            retrieved_chunks=retrieval.chunks if request.include_chunks else [],
        )
