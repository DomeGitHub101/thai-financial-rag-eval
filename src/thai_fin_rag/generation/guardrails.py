"""Pre-generation relevance threshold and post-generation citation guardrails."""

from __future__ import annotations

from thai_fin_rag.config import Settings
from thai_fin_rag.generation.schemas import (
    NOT_FOUND_ANSWER,
    Citation,
    LLMGeneratedAnswer,
)
from thai_fin_rag.retrieval.models import RetrievalResult, RetrievedChunk


def check_relevance_guardrail(
    retrieval: RetrievalResult,
    settings: Settings,
) -> tuple[bool, str | None]:
    """Return (should_refuse, reason) based on retrieval relevance score thresholds."""
    if not retrieval.chunks:
        return True, "no_chunks_retrieved"

    if retrieval.mode == "hybrid_rerank":
        has_rerank_score = retrieval.chunks[0].rerank_score is not None
        if has_rerank_score and retrieval.top_score < settings.min_rerank_score:
            return (
                True,
                f"rerank_score_below_threshold ({retrieval.top_score:.4f} < {settings.min_rerank_score})",
            )
    elif retrieval.mode == "baseline_vector":
        if retrieval.top_score < settings.min_vector_score:
            return (
                True,
                f"vector_score_below_threshold ({retrieval.top_score:.4f} < {settings.min_vector_score})",
            )

    return False, None


def verify_and_sanitize_citations(
    llm_output: LLMGeneratedAnswer,
    retrieved_chunks: list[RetrievedChunk],
) -> tuple[LLMGeneratedAnswer, bool, str | None]:
    """Ensure every citation matches an actually retrieved (filename, page_number) pair."""
    if not llm_output.is_found:
        return (
            LLMGeneratedAnswer(is_found=False, answer=NOT_FOUND_ANSWER, citations=[]),
            True,
            "llm_declared_not_found",
        )

    valid_sources = {(c.filename, c.page_number) for c in retrieved_chunks}
    verified: list[Citation] = []
    seen: set[tuple[str, int]] = set()

    for cite in llm_output.citations:
        key = (cite.filename, cite.page_number)
        if key in valid_sources and key not in seen:
            verified.append(cite)
            seen.add(key)

    if not verified:
        return (
            LLMGeneratedAnswer(is_found=False, answer=NOT_FOUND_ANSWER, citations=[]),
            True,
            "hallucinated_citations_filtered",
        )

    return (
        LLMGeneratedAnswer(
            is_found=True,
            answer=llm_output.answer,
            citations=verified,
        ),
        False,
        None,
    )
