"""Cross-Encoder reranker abstraction with probability-calibrated scoring."""

from __future__ import annotations

from abc import ABC, abstractmethod

from thai_fin_rag.config import Settings, get_settings
from thai_fin_rag.ingestion.thai_text import tokenize_thai_for_search
from thai_fin_rag.retrieval.models import RetrievedChunk


class Reranker(ABC):
    """Abstract base class for second-stage rerankers."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Score and re-order candidate chunks for a query."""


class LocalCrossEncoderReranker(Reranker):
    """Multilingual Cross-Encoder reranker (default: BAAI/bge-reranker-v2-m3)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "auto",
        max_length: int = 512,
    ) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        if device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved_device = device

        self.model_name = model_name
        self.device = resolved_device
        model_kwargs = {"torch_dtype": torch.float16} if resolved_device == "cuda" else {}
        self.model = CrossEncoder(
            model_name,
            device=resolved_device,
            max_length=max_length,
            activation_fn=torch.nn.Sigmoid(),
            model_kwargs=model_kwargs,
        )

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []

        pairs = [(query, c.content) for c in candidates]
        probs = self.model.predict(pairs, batch_size=32, show_progress_bar=False)

        scored: list[RetrievedChunk] = []
        for chunk, prob in zip(candidates, probs, strict=True):
            score = max(0.0, min(1.0, float(prob)))
            scored.append(chunk.model_copy(update={"rerank_score": score, "score": score}))

        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]


class LexicalOverlapReranker(Reranker):
    """Lightweight deterministic reranker for unit tests without model weights."""

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        q_tokens = set(tokenize_thai_for_search(query))
        if not q_tokens:
            return candidates[:top_k]

        scored: list[RetrievedChunk] = []
        for chunk in candidates:
            c_tokens = set(tokenize_thai_for_search(chunk.content))
            overlap = len(q_tokens & c_tokens) / max(len(q_tokens), 1)
            scored.append(chunk.model_copy(update={"rerank_score": overlap, "score": overlap}))

        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]


class NoOpReranker(Reranker):
    """Pass-through reranker when reranking is disabled."""

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        return candidates[:top_k]


def build_reranker(settings: Settings | None = None) -> Reranker:
    cfg = settings or get_settings()
    if cfg.reranker_provider == "local":
        return LocalCrossEncoderReranker(
            model_name=cfg.local_reranker_model,
            device=cfg.model_device,
        )
    return NoOpReranker()
