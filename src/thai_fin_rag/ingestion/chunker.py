"""Page-aware and table-preserving chunker for Thai financial documents."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from thai_fin_rag.ingestion.pdf_parser import ParsedDocument
from thai_fin_rag.ingestion.thai_text import tokenize_thai_to_string

# Clause numbers in Thai regulations: "5." / "5.3" / "5.3.1" and "(4)" / "(4.1)"
_PLAIN_CLAUSE_RE = re.compile(r"(\d{1,2}(?:\.\d{1,2})+|\d{1,2}(?=\.))\.?\s+\S")
_PAREN_CLAUSE_RE = re.compile(r"\((\d{1,2}(?:\.\d{1,2})*)\)\s+\S")
# Longest parent-clause text repeated in front of its sub-clauses
_MAX_PARENT_CHARS = 500
_MAX_ANCESTOR_CHARS = 120
# A clause may exceed the chunk size by this factor to stay whole with its sub-clauses
_GROUP_STRETCH = 1.3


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


@dataclass
class _Clause:
    text: str
    level: int | None  # None for a paragraph without a clause number
    ancestors: list[int]  # indexes of the enclosing clauses, outermost first


def _clause_level(paragraph: str) -> int | None:
    """Nesting depth of a numbered clause; "(1)" always nests under "5.3.1"."""
    if m := _PAREN_CLAUSE_RE.match(paragraph):
        return 10 + m.group(1).count(".")
    if m := _PLAIN_CLAUSE_RE.match(paragraph):
        return m.group(1).count(".")
    return None


def _parse_clauses(text: str) -> list[_Clause]:
    clauses: list[_Clause] = []
    open_clauses: list[int] = []
    # "(1)" may directly follow a line break; plain numbers must start a paragraph,
    # because wrapped lines often begin with amounts such as "1.5 เท่า"
    for paragraph in re.split(r"\n{2,}|\n(?=\(\d{1,2}(?:\.\d{1,2})*\)\s)", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        level = _clause_level(paragraph)
        if level is not None:
            while open_clauses and (clauses[open_clauses[-1]].level or 0) >= level:
                open_clauses.pop()
        clauses.append(_Clause(paragraph, level, list(open_clauses)))
        if level is not None:
            open_clauses.append(len(clauses) - 1)
    return clauses


def _shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rstrip() + " …"


def _split_text_by_clause(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split on clause boundaries, repeating the parent clause above its sub-clauses.

    A list such as "(4.1) ... (4.2) ..." is meaningless without the "(4) ..." sentence that
    introduces it, so a chunk that starts inside a list carries that sentence along.
    Text without clause numbers is split exactly like plain narrative text.
    """
    clauses = _parse_clauses(text)
    if len(text) <= chunk_size or all(c.level is None for c in clauses):
        return _split_text_recursive(text, chunk_size, chunk_overlap)

    chunks: list[str] = []
    current: list[int] = []

    def context_for(idx: int) -> str:
        parents = clauses[idx].ancestors
        return "\n\n".join(
            _shorten(clauses[a].text, _MAX_PARENT_CHARS if a == parents[-1] else _MAX_ANCESTOR_CHARS)
            for a in parents
        )

    def flush() -> None:
        if current:
            body = "\n\n".join(clauses[i].text for i in current)
            chunks.append("\n\n".join(filter(None, [context_for(current[0]), body])))
            current.clear()

    group_limit = int(chunk_size * _GROUP_STRETCH)
    idx = 0
    while idx < len(clauses):
        clause = clauses[idx]
        group = [idx]
        if clause.level is not None:
            group += [i for i in range(idx + 1, len(clauses)) if idx in clauses[i].ancestors]
        if sum(len(clauses[i].text) + 2 for i in group) > group_limit:
            group = [idx]

        used = sum(len(clauses[i].text) + 2 for i in current)
        if used + sum(len(clauses[i].text) + 2 for i in group) > chunk_size:
            flush()
        if len(group) == 1 and len(clause.text) > chunk_size:
            context = context_for(idx)
            for piece in _split_text_recursive(clause.text, chunk_size, chunk_overlap):
                chunks.append("\n\n".join(filter(None, [context, piece])))
        else:
            current.extend(group)
        idx += len(group)
    flush()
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
            text_pieces = _split_text_by_clause(page.text, chunk_size, chunk_overlap)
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
