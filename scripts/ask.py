"""Interactive CLI to query the Thai Financial Document RAG engine with Rich citation output."""

from __future__ import annotations

import argparse

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from thai_fin_rag.config import get_settings
from thai_fin_rag.db import Database
from thai_fin_rag.generation.llm import build_llm_provider
from thai_fin_rag.generation.schemas import QueryRequest
from thai_fin_rag.generation.service import RAGService
from thai_fin_rag.ingestion.embeddings import build_embedding_provider
from thai_fin_rag.retrieval.reranker import build_reranker
from thai_fin_rag.retrieval.retriever import HybridRetriever

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question to the Thai Financial RAG Engine")
    parser.add_argument("query", type=str, help="Question in Thai or English")
    parser.add_argument(
        "--mode",
        default="hybrid_rerank",
        choices=["baseline_vector", "bm25", "hybrid_rrf", "hybrid_rerank"],
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--show-chunks", action="store_true")
    args = parser.parse_args()

    cfg = get_settings()
    db = Database(cfg.database_url)
    embedder = build_embedding_provider(cfg)
    reranker = build_reranker(cfg)
    retriever = HybridRetriever(db=db, embedder=embedder, reranker=reranker, settings=cfg)
    retriever.refresh_bm25_index()
    llm = build_llm_provider(cfg)
    service = RAGService(retriever=retriever, llm=llm, settings=cfg)

    resp = service.answer(
        QueryRequest(
            query=args.query,
            mode=args.mode,
            top_k=args.top_k,
            include_chunks=args.show_chunks,
        )
    )

    console.print(Panel(resp.answer, title=f"Answer ({resp.retrieval_mode})", border_style="green" if resp.is_found else "yellow"))

    if resp.citations:
        t = Table(title="Citations")
        t.add_column("File", style="cyan")
        t.add_column("Page", justify="right", style="magenta")
        t.add_column("Quote")
        for c in resp.citations:
            t.add_row(c.filename, str(c.page_number), c.quote[:120])
        console.print(t)

    console.print(
        f"[dim]found={resp.is_found} | guardrail={resp.guardrail_triggered} ({resp.guardrail_reason}) "
        f"| top_score={resp.top_score:.4f} | retrieval={resp.latency.retrieval_ms}ms "
        f"| rerank={resp.latency.rerank_ms}ms | gen={resp.latency.generation_ms}ms "
        f"| total={resp.latency.total_ms}ms[/dim]"
    )


if __name__ == "__main__":
    main()
