"""End-to-end PDF ingestion pipeline into PostgreSQL (pgvector + FTS)."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.table import Table

from thai_fin_rag.config import Settings, get_settings
from thai_fin_rag.db import Database
from thai_fin_rag.ingestion.chunker import chunk_document
from thai_fin_rag.ingestion.embeddings import EmbeddingProvider, build_embedding_provider
from thai_fin_rag.ingestion.pdf_parser import parse_pdf

console = Console()


@dataclass
class IngestStats:
    filename: str
    total_pages: int
    text_chunks: int
    table_chunks: int
    total_chunks: int


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def ingest_pdf(
    pdf_path: Path,
    *,
    db: Database,
    embedder: EmbeddingProvider,
    settings: Settings | None = None,
    doc_type: str = "financial_doc",
    source_url: str | None = None,
) -> IngestStats:
    """Parse, normalize, chunk, embed, and upsert a single PDF into PostgreSQL."""
    cfg = settings or get_settings()
    parsed = parse_pdf(pdf_path)
    chunks = chunk_document(
        parsed,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )

    embeddings = embedder.embed_documents([c.content for c in chunks])
    file_hash = _sha256_file(pdf_path)

    doc_id = db.upsert_document(
        filename=parsed.filename,
        title=parsed.title,
        source_url=source_url,
        doc_type=doc_type,
        total_pages=parsed.total_pages,
        file_hash=file_hash,
    )

    records = []
    for chunk, emb in zip(chunks, embeddings, strict=True):
        records.append(
            {
                "filename": chunk.filename,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "chunk_type": chunk.chunk_type,
                "content": chunk.content,
                "tokenized_content": chunk.tokenized_content,
                "embedding": emb,
                "metadata": chunk.metadata,
            }
        )

    db.replace_document_chunks(doc_id, records)

    text_count = sum(1 for c in chunks if c.chunk_type == "text")
    table_count = sum(1 for c in chunks if c.chunk_type == "table")
    return IngestStats(
        filename=parsed.filename,
        total_pages=parsed.total_pages,
        text_chunks=text_count,
        table_chunks=table_count,
        total_chunks=len(chunks),
    )


def ingest_directory(
    directory: Path,
    *,
    db: Database | None = None,
    embedder: EmbeddingProvider | None = None,
    settings: Settings | None = None,
) -> list[IngestStats]:
    """Ingest all PDF files inside a directory using optional manifest metadata."""
    cfg = settings or get_settings()
    db = db or Database(cfg.database_url)
    db.init_schema()
    embedder = embedder or build_embedding_provider(cfg)

    manifest_path = directory / "manifest.json"
    manifest_map: dict[str, dict[str, str]] = {}
    if manifest_path.exists():
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in raw:
            manifest_map[entry["filename"]] = entry

    pdf_files = sorted(directory.glob("*.pdf"))
    if not pdf_files:
        console.print(f"[yellow]No PDF files found in {directory}[/yellow]")
        return []

    stats_list: list[IngestStats] = []
    for pdf_path in pdf_files:
        meta = manifest_map.get(pdf_path.name, {})
        console.print(f"[cyan]Ingesting[/cyan] {pdf_path.name} ...")
        st = ingest_pdf(
            pdf_path,
            db=db,
            embedder=embedder,
            settings=cfg,
            doc_type=meta.get("doc_type", "financial_doc"),
            source_url=meta.get("source_url"),
        )
        stats_list.append(st)

    table = Table(title="Ingestion Summary")
    table.add_column("File", style="cyan")
    table.add_column("Pages", justify="right")
    table.add_column("Text Chunks", justify="right")
    table.add_column("Table Chunks", justify="right")
    table.add_column("Total", justify="right", style="green")
    for s in stats_list:
        table.add_row(
            s.filename,
            str(s.total_pages),
            str(s.text_chunks),
            str(s.table_chunks),
            str(s.total_chunks),
        )
    console.print(table)
    return stats_list


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Thai financial PDFs into PostgreSQL")
    parser.add_argument("--dir", type=Path, default=Path("data/raw"), help="Directory of PDFs")
    args = parser.parse_args()
    ingest_directory(args.dir)


if __name__ == "__main__":
    main()
