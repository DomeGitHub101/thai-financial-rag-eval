"""FastAPI application for Thai Financial Document RAG."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from thai_fin_rag import __version__
from thai_fin_rag.config import Settings, get_settings
from thai_fin_rag.db import Database
from thai_fin_rag.generation.llm import build_llm_provider
from thai_fin_rag.generation.schemas import QueryRequest, RAGResponse
from thai_fin_rag.generation.service import RAGService
from thai_fin_rag.ingestion.embeddings import build_embedding_provider
from thai_fin_rag.ingestion.pipeline import ingest_directory
from thai_fin_rag.retrieval.reranker import build_reranker
from thai_fin_rag.retrieval.retriever import HybridRetriever


class AppState:
    settings: Settings
    db: Database
    retriever: HybridRetriever
    rag_service: RAGService


state = AppState()


STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


class IngestRequest(BaseModel):
    directory: str = "data/raw"


def create_app(
    *,
    settings: Settings | None = None,
    db: Database | None = None,
    rag_service: RAGService | None = None,
) -> FastAPI:
    """Create FastAPI app with optional dependency injection for testing."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        cfg = settings or get_settings()
        state.settings = cfg
        state.db = db or Database(cfg.database_url)

        if rag_service is not None:
            state.rag_service = rag_service
            state.retriever = rag_service.retriever
        else:
            embedder = build_embedding_provider(cfg)
            reranker = build_reranker(cfg)
            retriever = HybridRetriever(
                db=state.db,
                embedder=embedder,
                reranker=reranker,
                settings=cfg,
            )
            retriever.refresh_bm25_index()
            llm = build_llm_provider(cfg)
            state.retriever = retriever
            state.rag_service = RAGService(retriever=retriever, llm=llm, settings=cfg)
        yield

    app = FastAPI(
        title="Thai Financial Document RAG & Eval Engine",
        version=__version__,
        description=(
            "Standalone Thai financial PDF RAG API with PostgreSQL (pgvector), "
            "Hybrid Search (BM25 + Dense Vector + RRF), Cross-Encoder Reranking, "
            "and Pydantic Citation Guardrails."
        ),
        lifespan=lifespan,
    )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        return HTMLResponse(content=STATIC_INDEX.read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> dict[str, Any]:
        try:
            db_info = state.db.health_check()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}") from exc
        return {
            "status": "ok",
            "version": __version__,
            "database": db_info,
            "providers": {
                "embedding": state.settings.embedding_provider,
                "reranker": state.settings.reranker_provider,
                "llm": state.settings.llm_provider,
            },
        }

    @app.get("/documents")
    def list_documents() -> dict[str, Any]:
        docs = state.db.list_documents()
        return {"count": len(docs), "documents": docs}

    @app.post("/ingest")
    def ingest_docs(req: IngestRequest) -> dict[str, Any]:
        target = Path(req.directory)
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Directory not found: {req.directory}")
        stats = ingest_directory(
            target,
            db=state.db,
            embedder=state.retriever.embedder,
            settings=state.settings,
        )
        indexed = state.retriever.refresh_bm25_index()
        return {
            "ingested_files": len(stats),
            "bm25_indexed_chunks": indexed,
            "details": [s.__dict__ for s in stats],
        }

    @app.post("/query", response_model=RAGResponse)
    def query_rag(req: QueryRequest) -> RAGResponse:
        return state.rag_service.answer(req)

    return app


app = create_app()
