"""Page-aware and table-preserving chunker for Thai financial documents."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from thai_fin_rag.ingestion.pdf_parser import ParsedDocument
from thai_fin_rag.ingestion.thai_text import tokenize_thai_to_string


@dataclass
class DocumentChunk:
    filename: str
    page_number: int
    chunk_index: int
    chunk_type: str  # "text" | "table"
    content: str
    tokenized_content: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _split_text_recursive(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split Thai narrative text preferring paragraph, line, and space boundaries."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    separators = ["\n\n", "\n", " ", ""]
    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            split_pos = -1
            for sep in separators:
                if not sep:
                    split_pos = end
                    break
                # Look backwards within the second half of the window for a clean break
                search_start = start + chunk_size // 2
                idx = text.rfind(sep, search_start, end)
                if idx != -1:
                    split_pos = idx + len(sep)
                    break
            if split_pos <= start:
                split_pos = end
        else:
            split_pos = text_len

        piece = text[start:split_pos].strip()
        if piece:
            chunks.append(piece)

        if split_pos >= text_len:
            break
        start = max(split_pos - chunk_overlap, start + 1)

    return chunks


def _split_markdown_table(table_md: str, max_chars: int) -> list[str]:
    """Keep small tables intact; split large tables by rows while repeating the header."""
    if len(table_md) <= max_chars:
        return [table_md]

    lines = table_md.splitlines()
    if len(lines) <= 2:
        return [table_md]

    header_lines = lines[:2]
    header_str = "\n".join(header_lines)
    data_rows = lines[2:]

    parts: list[str] = []
    current_rows: list[str] = []
    current_len = len(header_str)

    for row in data_rows:
        row_len = len(row) + 1
        if current_rows and current_len + row_len > max_chars:
            parts.append(header_str + "\n" + "\n".join(current_rows))
            current_rows = [row]
            current_len = len(header_str) + row_len
        else:
            current_rows.append(row)
            current_len += row_len

    if current_rows:
        parts.append(header_str + "\n" + "\n".join(current_rows))

    return parts


def chunk_document(
    doc: ParsedDocument,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
    table_max_chars: int = 1400,
) -> list[DocumentChunk]:
    """Chunk a parsed PDF page-by-page while keeping citation metadata exact."""
    results: list[DocumentChunk] = []

    for page in doc.pages:
        chunk_idx = 0

        # 1) Text chunks
        if page.text.strip():
            text_pieces = _split_text_recursive(page.text, chunk_size, chunk_overlap)
            for piece in text_pieces:
                if len(piece) < 20:
                    continue
                results.append(
                    DocumentChunk(
                        filename=doc.filename,
                        page_number=page.page_number,
                        chunk_index=chunk_idx,
                        chunk_type="text",
                        content=piece,
                        tokenized_content=tokenize_thai_to_string(piece),
                        metadata={
                            "doc_title": doc.title,
                            "char_length": len(piece),
                        },
                    )
                )
                chunk_idx += 1

        # 2) Table chunks (kept as structured Markdown with headers preserved)
        for tbl_i, table in enumerate(page.tables):
            table_pieces = _split_markdown_table(table.markdown, max_chars=table_max_chars)
            for part_i, piece in enumerate(table_pieces):
                results.append(
                    DocumentChunk(
                        filename=doc.filename,
                        page_number=page.page_number,
                        chunk_index=chunk_idx,
                        chunk_type="table",
                        content=piece,
                        tokenized_content=tokenize_thai_to_string(piece),
                        metadata={
                            "doc_title": doc.title,
                            "table_index": tbl_i,
                            "table_part": part_i,
                            "row_count": table.row_count,
                            "col_count": table.col_count,
                        },
                    )
                )
                chunk_idx += 1

    return results
