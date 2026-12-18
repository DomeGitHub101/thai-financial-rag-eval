"""Hybrid retrieval engine combining PostgreSQL pgvector, Thai BM25, RRF, and Reranking."""

from __future__ import annotations

import time
from typing import Any

from rank_bm25 import BM25Okapi

from thai_fin_rag.config import Settings, get_settings
from thai_fin_rag.db import Database
from thai_fin_rag.ingestion.embeddings import EmbeddingProvider
from thai_fin_rag.ingestion.thai_text import tokenize_thai_for_search
from thai_fin_rag.retrieval.models import RetrievalMode, RetrievalResult, RetrievedChunk
from thai_fin_rag.retrieval.reranker import Reranker
from thai_fin_rag.retrieval.rrf import reciprocal_rank_fusion


class HybridRetriever:
    """Supports baseline_vector, bm25, hybrid_rrf, and hybrid_rerank modes."""

    def __init__(
        self,
        *,
        db: Database,
        embedder: EmbeddingProvider,
        reranker: Reranker | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.db = db
        self.embedder = embedder
        self.reranker = reranker
        self.settings = settings or get_settings()
        self._bm25_corpus: list[dict[str, Any]] = []
        self._bm25_index: BM25Okapi | None = None

    def refresh_bm25_index(self) -> int:
        """Build or refresh in-memory Okapi BM25 index from PostgreSQL tokenized chunks."""
        rows = self.db.fetch_all_chunks_for_bm25()
        self._bm25_corpus = rows
        if not rows:
            self._bm25_index = None
            return 0
        tokenized_docs = [
            (r["tokenized_content"] or "").split() for r in rows
        ]
        self._bm25_index = BM25Okapi(tokenized_docs)
        return len(rows)

    def _ensure_bm25(self) -> None:
        if self._bm25_index is None:
            self.refresh_bm25_index()

    def _search_vector(
        self,
        query: str,
        limit: int,
        filename_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        q_emb = self.embedder.embed_query(query)
        rows = self.db.search_vector(q_emb, limit=limit, filename_filter=filename_filter)
        return [
            RetrievedChunk(
                chunk_id=int(r["id"]),
                filename=r["filename"],
                page_number=int(r["page_number"]),
                chunk_index=int(r["chunk_index"]),
                chunk_type=r["chunk_type"],
                content=r["content"],
                score=float(r["score"]),
                vector_score=float(r["score"]),
                metadata=r.get("metadata") or {},
            )
            for r in rows
        ]

    def _search_bm25(
        self,
        query: str,
        limit: int,
        filename_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        self._ensure_bm25()
        if not self._bm25_index or not self._bm25_corpus:
            return []

        q_tokens = tokenize_thai_for_search(query)
        if not q_tokens:
            return []

        scores = self._bm25_index.get_scores(q_tokens)
        indexed_scores = [
            (idx, float(sc))
            for idx, sc in enumerate(scores)
            if sc > 0.0
            and (filename_filter is None or self._bm25_corpus[idx]["filename"] == filename_filter)
        ]
        indexed_scores.sort(key=lambda pair: pair[1], reverse=True)

        results: list[RetrievedChunk] = []
        for idx, sc in indexed_scores[:limit]:
            row = self._bm25_corpus[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=int(row["id"]),
                    filename=row["filename"],
                    page_number=int(row["page_number"]),
                    chunk_index=int(row["chunk_index"]),
                    chunk_type=row["chunk_type"],
                    content=row["content"],
                    score=sc,
                    bm25_score=sc,
                    metadata=row.get("metadata") or {},
                )
            )
        return results

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int | None = None,
        candidates_k: int | None = None,
        filename_filter: str | None = None,
    ) -> RetrievalResult:
        """Retrieve relevant document chunks under the requested strategy."""
        final_k = top_k or self.settings.final_top_k
        cand_k = candidates_k or self.settings.retrieval_candidates_k

        t0 = time.perf_counter()
        rerank_ms = 0.0

        if mode == "baseline_vector":
            chunks = self._search_vector(query, limit=final_k, filename_filter=filename_filter)
        elif mode == "bm25":
            chunks = self._search_bm25(query, limit=final_k, filename_filter=filename_filter)
        elif mode == "hybrid_rrf":
            vec_res = self._search_vector(query, limit=cand_k, filename_filter=filename_filter)
            bm25_res = self._search_bm25(query, limit=cand_k, filename_filter=filename_filter)
            chunks = reciprocal_rank_fusion(
                vec_res,
                bm25_res,
                k=self.settings.rrf_k,
                top_n=final_k,
            )
        elif mode == "hybrid_rerank":
            vec_res = self._search_vector(query, limit=cand_k, filename_filter=filename_filter)
            bm25_res = self._search_bm25(query, limit=cand_k, filename_filter=filename_filter)
            fused = reciprocal_rank_fusion(
                vec_res,
                bm25_res,
                k=self.settings.rrf_k,
                top_n=cand_k,
            )
            t_rerank = time.perf_counter()
            if self.reranker is not None:
                chunks = self.reranker.rerank(query, fused, top_k=final_k)
            else:
                chunks = fused[:final_k]
            rerank_ms = (time.perf_counter() - t_rerank) * 1000.0
        else:
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        total_ms = (time.perf_counter() - t0) * 1000.0
        retrieval_ms = max(total_ms - rerank_ms, 0.0)
        top_score = chunks[0].score if chunks else 0.0

        return RetrievalResult(
            query=query,
            mode=mode,
            chunks=chunks,
            top_score=top_score,
            retrieval_latency_ms=round(retrieval_ms, 2),
            rerank_latency_ms=round(rerank_ms, 2),
            total_latency_ms=round(total_ms, 2),
        )
