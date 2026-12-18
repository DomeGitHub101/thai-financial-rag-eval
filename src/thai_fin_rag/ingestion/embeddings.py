"""Embedding provider abstraction supporting Local GPU/CPU (BGE-M3), Gemini API, and Mock."""

from __future__ import annotations

import hashlib
import time
from abc import ABC, abstractmethod

import numpy as np

from thai_fin_rag.config import Settings, get_settings


class EmbeddingProvider(ABC):
    """Abstract base class for dense embedding models."""

    dimension: int

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document passages."""

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        """Embed a single user query."""


class LocalEmbeddingProvider(EmbeddingProvider):
    """Local SentenceTransformer embedding provider (default: BAAI/bge-m3)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str = "auto",
        dimension: int = 1024,
    ) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        if device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved_device = device

        self.model_name = model_name
        self.device = resolved_device
        self.dimension = dimension
        model_kwargs = {"torch_dtype": torch.float16} if resolved_device == "cuda" else {}
        self.model = SentenceTransformer(
            model_name,
            device=resolved_device,
            model_kwargs=model_kwargs,
        )

    def embed_documents(self, texts: list[str], batch_size: int = 16) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vectors]

    def embed_query(self, query: str) -> list[float]:
        vec = self.model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vec.tolist()


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Google Gemini API embedding provider with rate-limit retry."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-embedding-001",
        dimension: int = 1024,
    ) -> None:
        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.dimension = dimension

    def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        from google.genai import types

        last_err: Exception | None = None
        for attempt in range(5):
            try:
                resp = self.client.models.embed_content(
                    model=self.model_name,
                    contents=texts,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.dimension,
                    ),
                )
                vectors: list[list[float]] = []
                for emb in resp.embeddings:
                    arr = np.asarray(emb.values, dtype=np.float32)
                    norm = np.linalg.norm(arr)
                    if norm > 0:
                        arr = arr / norm
                    vectors.append(arr.tolist())
                return vectors
            except Exception as exc:
                last_err = exc
                wait_s = min(2.0 * (2**attempt), 30.0)
                time.sleep(wait_s)
        raise RuntimeError(f"Gemini embedding failed after retries: {last_err}")

    def embed_documents(self, texts: list[str], batch_size: int = 20) -> list[list[float]]:
        results: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            results.extend(self._embed_batch(batch, task_type="RETRIEVAL_DOCUMENT"))
            if i + batch_size < len(texts):
                time.sleep(0.5)
        return results

    def embed_query(self, query: str) -> list[float]:
        return self._embed_batch([query], task_type="RETRIEVAL_QUERY")[0]


class MockEmbeddingProvider(EmbeddingProvider):
    """Deterministic hash-based embedding provider for fast unit & CI tests."""

    def __init__(self, dimension: int = 1024) -> None:
        self.dimension = dimension

    def _hash_vec(self, text: str) -> list[float]:
        vec = np.zeros(self.dimension, dtype=np.float32)
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._hash_vec(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._hash_vec(query)


def build_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    cfg = settings or get_settings()
    if cfg.embedding_provider == "local":
        return LocalEmbeddingProvider(
            model_name=cfg.local_embedding_model,
            device=cfg.model_device,
            dimension=cfg.embedding_dim,
        )
    if cfg.embedding_provider == "gemini":
        if not cfg.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini")
        return GeminiEmbeddingProvider(
            api_key=cfg.gemini_api_key,
            model_name=cfg.gemini_embedding_model,
            dimension=cfg.embedding_dim,
        )
    return MockEmbeddingProvider(dimension=cfg.embedding_dim)
