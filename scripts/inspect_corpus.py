"""Inspect all PDFs in data/raw/ for page count, Thai text quality, and table extraction."""

from __future__ import annotations

import json
from pathlib import Path

from thai_fin_rag.ingestion.chunker import chunk_document
from thai_fin_rag.ingestion.pdf_parser import parse_pdf


def main() -> None:
    raw_dir = Path("data/raw")
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for pdf_path in sorted(raw_dir.glob("*.pdf")):
        doc = parse_pdf(pdf_path)
        chunks = chunk_document(doc)
        total_chars = sum(len(p.text) + sum(len(t.markdown) for t in p.tables) for p in doc.pages)
        total_tables = sum(len(p.tables) for p in doc.pages)
        thai_chars = sum(
            1
            for p in doc.pages
            for ch in (p.text + "".join(t.markdown for t in p.tables))
            if "\u0e00" <= ch <= "\u0e7f"
        )
        entry = {
            "filename": doc.filename,
            "title": doc.title,
            "pages": doc.total_pages,
            "tables": total_tables,
            "chunks": len(chunks),
            "total_chars": total_chars,
            "thai_chars": thai_chars,
            "sample_p1": (doc.pages[0].text[:200] if doc.pages else "").replace("\n", " "),
        }
        summary.append(entry)
        print(
            f"{doc.filename:42s} | pages={doc.total_pages:3d} | tables={total_tables:3d} "
            f"| chunks={len(chunks):3d} | thai_chars={thai_chars:6d}"
        )

        # Dump page-by-page extracted JSON for Golden Set authoring & auditing
        pages_dump = [
            {
                "page": p.page_number,
                "text": p.text,
                "tables": [t.markdown for t in p.tables],
            }
            for p in doc.pages
        ]
        (out_dir / f"{pdf_path.stem}.json").write_text(
            json.dumps(pages_dump, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    (out_dir / "_corpus_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
