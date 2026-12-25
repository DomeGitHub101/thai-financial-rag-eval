"""Core evaluation schemas and deterministic retrieval/latency/guardrail metrics."""

from __future__ import annotations

import re
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from thai_fin_rag.generation.schemas import NOT_FOUND_ANSWER, RAGResponse
from thai_fin_rag.ingestion.thai_text import normalize_thai_text
from thai_fin_rag.retrieval.models import RetrievedChunk


class ExpectedSource(BaseModel):
    filename: str
    pages: list[int] = Field(..., min_length=1)


class GoldenItem(BaseModel):
    id: str
    question: str
    expected_answer: str
    category: Literal["factual", "table", "multi_hop", "unanswerable"]
    expected_sources: list[ExpectedSource] = Field(default_factory=list)
    key_facts: list[str] = Field(default_factory=list)


def _chunk_matches_source(chunk: RetrievedChunk, src: ExpectedSource) -> bool:
    return chunk.filename == src.filename and chunk.page_number in src.pages


def compute_recall_at_k(
    retrieved: list[RetrievedChunk],
    expected_sources: list[ExpectedSource],
    k: int = 5,
) -> float:
    """Compute Recall@K across expected (filename, page) ground-truth sources."""
    if not expected_sources:
        return 1.0
    top_k = retrieved[:k]
    hits = sum(
        1
        for src in expected_sources
        if any(_chunk_matches_source(chunk, src) for chunk in top_k)
    )
    return hits / len(expected_sources)


def compute_mrr(
    retrieved: list[RetrievedChunk],
    expected_sources: list[ExpectedSource],
    k: int = 5,
) -> float:
    """Compute Mean Reciprocal Rank (MRR@K) for the first relevant chunk."""
    if not expected_sources:
        return 1.0
    for rank, chunk in enumerate(retrieved[:k], start=1):
        if any(_chunk_matches_source(chunk, src) for src in expected_sources):
            return 1.0 / rank
    return 0.0


def _compact(text: str) -> str:
    """Drop whitespace (PDF line breaks) except between digits, so numbers stay separate."""
    text = re.sub(r"(?<=\d)\s+(?=\d)", "\x00", normalize_thai_text(text).lower())
    return re.sub(r"\s+", "", text).replace("\x00", " ")


def _contains_fact(compact_text: str, fact: str) -> bool:
    """Match a key fact without letting "15" match inside "15,000" or "2.15"."""
    needle = _compact(fact)
    pattern = re.escape(needle)
    if needle[:1].isdigit():
        pattern = r"(?<!\d)(?<!\d[.,])" + pattern
    if needle[-1:].isdigit():
        pattern += r"(?!\d)(?![.,]\d)"
    return re.search(pattern, compact_text) is not None


def compute_fact_recall_at_k(
    retrieved: list[RetrievedChunk],
    expected_sources: list[ExpectedSource],
    key_facts: list[str],
    k: int = 5,
) -> float | None:
    """Share of key facts present in the top-k chunks taken from the expected pages.

    Recall@K only checks that the right page was hit, so it still reports 1.0 when the
    chunk holding the actual answer was missed. Returns None when there is nothing to check.
    """
    if not key_facts or not expected_sources:
        return None
    texts = [
        _compact(chunk.content)
        for chunk in retrieved[:k]
        if any(_chunk_matches_source(chunk, src) for src in expected_sources)
    ]
    hits = sum(1 for fact in key_facts if any(_contains_fact(t, fact) for t in texts))
    return hits / len(key_facts)


def compute_citation_hit(
    response: RAGResponse,
    expected_sources: list[ExpectedSource],
) -> float:
    """Check whether generated citations reference at least one ground-truth source page."""
    if not expected_sources:
        return 1.0 if (not response.is_found and response.answer == NOT_FOUND_ANSWER) else 0.0
    if not response.is_found or not response.citations:
        return 0.0
    for cite in response.citations:
        for src in expected_sources:
            if cite.filename == src.filename and cite.page_number in src.pages:
                return 1.0
    return 0.0


def compute_guardrail_correct(response: RAGResponse, is_unanswerable: bool) -> bool:
    """Check whether unanswerable questions are properly refused with NOT_FOUND_ANSWER."""
    if is_unanswerable:
        return (not response.is_found) and (response.answer.strip() == NOT_FOUND_ANSWER)
    return response.is_found and len(response.citations) > 0


def compute_percentile_ms(latencies_ms: list[float], percentile: float) -> float:
    """Compute latency percentile (e.g., p50, p95) in milliseconds."""
    if not latencies_ms:
        return 0.0
    return round(float(np.percentile(latencies_ms, percentile)), 2)
