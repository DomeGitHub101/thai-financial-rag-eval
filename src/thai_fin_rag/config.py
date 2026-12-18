from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database
    database_url: str = Field(
        default="postgresql://rag_user:rag_password@localhost:5432/thai_fin_rag",
        description="PostgreSQL connection string with pgvector support",
    )

    # Embedding configuration
    embedding_provider: Literal["local", "gemini", "mock"] = "local"
    local_embedding_model: str = "BAAI/bge-m3"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 1024

    # Reranker configuration
    reranker_provider: Literal["local", "none"] = "local"
    local_reranker_model: str = "BAAI/bge-reranker-v2-m3"

    # LLM configuration
    llm_provider: Literal["gemini", "ollama", "mock"] = "gemini"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_judge_model: str = "gemini-3.5-flash-lite"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"

    # Chunking & retrieval parameters
    chunk_size: int = 700
    chunk_overlap: int = 120
    retrieval_candidates_k: int = 20
    final_top_k: int = 5
    rrf_k: int = 60

    # Guardrail thresholds (calibrated on BGE-M3 + BGE-Reranker-v2-M3)
    min_rerank_score: float = 0.50
    min_vector_score: float = 0.60

    # Runtime device
    model_device: Literal["auto", "cuda", "cpu"] = "auto"

    # Project paths
    data_dir: Path = Path("data/raw")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
