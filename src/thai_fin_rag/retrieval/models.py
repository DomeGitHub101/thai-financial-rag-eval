"""Data structures for retrieval results and modes."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["baseline_vector", "bm25", "hybrid_rrf", "hybrid_rerank"]


class RetrievedChunk(BaseModel):
    chunk_id: int
    filename: str
    page_number: int
    chunk_index: int
    chunk_type: str = "text"
    content: str
    score: float
    vector_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    query: str
    mode: RetrievalMode
    chunks: list[RetrievedChunk]
    top_score: float
    retrieval_latency_ms: float
    rerank_latency_ms: float = 0.0
    total_latency_ms: float
