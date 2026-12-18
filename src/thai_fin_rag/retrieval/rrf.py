"""Reciprocal Rank Fusion (RRF) for combining dense and sparse search rankings."""

from __future__ import annotations

from thai_fin_rag.retrieval.models import RetrievedChunk


def reciprocal_rank_fusion(
    vector_results: list[RetrievedChunk],
    bm25_results: list[RetrievedChunk],
    *,
    k: int = 60,
    top_n: int = 20,
) -> list[RetrievedChunk]:
    """Fuse dense vector and BM25 ranked lists using Reciprocal Rank Fusion.

    RRF score(d) = sum_{r in rankings} 1 / (k + rank_r(d))
    """
    fused_map: dict[int, RetrievedChunk] = {}
    rrf_scores: dict[int, float] = {}

    for rank, item in enumerate(vector_results, start=1):
        cid = item.chunk_id
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)
        if cid not in fused_map:
            fused_map[cid] = item.model_copy(
                update={"vector_score": item.vector_score if item.vector_score is not None else item.score}
            )
        else:
            fused_map[cid].vector_score = item.vector_score if item.vector_score is not None else item.score

    for rank, item in enumerate(bm25_results, start=1):
        cid = item.chunk_id
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)
        if cid not in fused_map:
            fused_map[cid] = item.model_copy(
                update={"bm25_score": item.bm25_score if item.bm25_score is not None else item.score}
            )
        else:
            fused_map[cid].bm25_score = item.bm25_score if item.bm25_score is not None else item.score

    ranked_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_n]

    output: list[RetrievedChunk] = []
    for cid in ranked_ids:
        chunk = fused_map[cid]
        score = rrf_scores[cid]
        output.append(chunk.model_copy(update={"rrf_score": score, "score": score}))
    return output
