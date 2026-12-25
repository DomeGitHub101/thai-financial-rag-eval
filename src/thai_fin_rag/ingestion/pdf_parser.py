"""PDF parser tailored for Thai financial documents with table preservation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber
import pymupdf

from thai_fin_rag.ingestion.thai_text import normalize_thai_text

# (line number, character, center x, center y)
_PageChar = tuple[int, str, float, float]


@dataclass
class ExtractedTable:
    page_number: int
    markdown: str
    row_count: int
    col_count: int
    bbox: tuple[float, float, float, float] | None = None


@dataclass
class ExtractedPage:
    page_number: int
    text: str
    tables: list[ExtractedTable] = field(default_factory=list)


@dataclass
class ParsedDocument:
    filename: str
    title: str
    total_pages: int
    pages: list[ExtractedPage]


def _page_chars(page: pymupdf.Page) -> list[_PageChar]:
    """List every character on a page with its line number and center point."""
    chars: list[_PageChar] = []
    line_no = 0
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", []):
            line_no += 1
            for span in line["spans"]:
                for ch in span["chars"]:
                    x0, y0, x1, y1 = ch["bbox"]
                    chars.append((line_no, ch["c"], (x0 + x1) / 2, (y0 + y1) / 2))
    return chars


def _text_in_bbox(chars: list[_PageChar], bbox: tuple[float, float, float, float]) -> str:
    """Join the characters centered inside a bbox, keeping PyMuPDF's reading order."""
    x0, y0, x1, y1 = bbox
    parts: list[str] = []
    prev_line: int | None = None
    for line_no, char, cx, cy in chars:
        if x0 <= cx < x1 and y0 <= cy < y1:
            if prev_line is not None and line_no != prev_line:
                parts.append("\n")
            parts.append(char)
            prev_line = line_no
    return "".join(parts).strip()


def _same_coordinates(fitz_page: pymupdf.Page) -> bool:
    """PyMuPDF and pdfplumber coordinates only line up on unrotated, uncropped pages."""
    return fitz_page.rotation == 0 and fitz_page.cropbox == fitz_page.mediabox


def _extract_table_rows(
    table: pdfplumber.table.Table,
    chars: list[_PageChar] | None,
) -> list[list[str | None]]:
    """Read table cells using pdfplumber's grid but PyMuPDF's characters.

    pdfplumber orders characters by x position, which scrambles Thai vowels and tone
    marks drawn above or below a consonant ("บัตร" -> "บตั ร"). Falls back to
    pdfplumber's own text when no PyMuPDF characters are available for a cell.
    """
    rows = table.extract()
    if not chars:
        return rows
    return [
        [
            (_text_in_bbox(chars, bbox) or text) if bbox is not None else text
            for text, bbox in zip(row, grid_row.cells, strict=True)
        ]
        for row, grid_row in zip(rows, table.rows, strict=True)
    ]


def _clean_cell(cell: str | None) -> str:
    if cell is None:
        return ""
    text = normalize_thai_text(str(cell))
    text = text.replace("\n", " ").replace("|", "\\|").strip()
    return text


def _table_to_markdown(rows: list[list[str | None]]) -> str | None:
    """Convert a pdfplumber table matrix into clean Markdown."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cleaned = [_clean_cell(c) for c in row]
        if any(cleaned):
            cleaned_rows.append(cleaned)

    if len(cleaned_rows) < 2:
        return None

    max_cols = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]

    # Drop completely empty columns caused by merged PDF cells
    non_empty_cols = [
        col_i
        for col_i in range(max_cols)
        if any(row[col_i] != "" for row in padded)
    ]
    if len(non_empty_cols) < 2:
        return None

    compact = [[row[i] for i in non_empty_cols] for row in padded]
    col_count = len(non_empty_cols)
    header = compact[0]
    body = compact[1:]

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * col_count) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _rect_overlaps_any(
    bbox: tuple[float, float, float, float],
    table_bboxes: list[tuple[float, float, float, float]],
    overlap_ratio: float = 0.5,
) -> bool:
    """Check whether a text block bbox largely overlaps any extracted table bbox."""
    x0, y0, x1, y1 = bbox
    area = max((x1 - x0) * (y1 - y0), 1e-6)
    for tx0, ty0, tx1, ty1 in table_bboxes:
        ix0 = max(x0, tx0)
        iy0 = max(y0, ty0)
        ix1 = min(x1, tx1)
        iy1 = min(y1, ty1)
        if ix1 > ix0 and iy1 > iy0:
            inter = (ix1 - ix0) * (iy1 - iy0)
            if inter / area >= overlap_ratio:
                return True
    return False


def parse_pdf(pdf_path: Path) -> ParsedDocument:
    """Parse a Thai financial PDF into page-level normalized text and Markdown tables."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages: list[ExtractedPage] = []

    with pymupdf.open(pdf_path) as fitz_doc, pdfplumber.open(pdf_path) as plumber_doc:
        meta_title = (fitz_doc.metadata or {}).get("title") or ""
        title = normalize_thai_text(meta_title) or pdf_path.stem
        total_pages = len(fitz_doc)

        for idx in range(total_pages):
            page_num = idx + 1
            fitz_page = fitz_doc[idx]
            plumber_page = plumber_doc.pages[idx]

            # 1) Extract tables using pdfplumber
            extracted_tables: list[ExtractedTable] = []
            table_bboxes: list[tuple[float, float, float, float]] = []

            found_tables = plumber_page.find_tables(
                table_settings={
                    "vertical_strategy": "lines",
                    "horizontal_strategy": "lines",
                    "snap_tolerance": 3,
                    "join_tolerance": 3,
                }
            )
            page_chars = (
                _page_chars(fitz_page) if found_tables and _same_coordinates(fitz_page) else None
            )
            for tbl in found_tables:
                raw_rows = _extract_table_rows(tbl, page_chars)
                if not raw_rows:
                    continue
                md = _table_to_markdown(raw_rows)
                if md:
                    bbox = tuple(float(v) for v in tbl.bbox)
                    table_bboxes.append(bbox)  # type: ignore[arg-type]
                    extracted_tables.append(
                        ExtractedTable(
                            page_number=page_num,
                            markdown=md,
                            row_count=len(raw_rows),
                            col_count=max(len(r) for r in raw_rows),
                            bbox=bbox,  # type: ignore[arg-type]
                        )
                    )

            # 2) Extract non-table text blocks via PyMuPDF sorted in reading order
            blocks = fitz_page.get_text("blocks")
            blocks.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))

            text_parts: list[str] = []
            for block in blocks:
                x0, y0, x1, y1, block_text, _, block_type = block
                if block_type != 0:  # ignore images
                    continue
                if table_bboxes and _rect_overlaps_any((x0, y0, x1, y1), table_bboxes):
                    continue
                norm = normalize_thai_text(block_text)
                if norm:
                    text_parts.append(norm)

            page_text = "\n\n".join(text_parts)
            pages.append(
                ExtractedPage(
                    page_number=page_num,
                    text=page_text,
                    tables=extracted_tables,
                )
            )

    return ParsedDocument(
        filename=pdf_path.name,
        title=title,
        total_pages=total_pages,
        pages=pages,
    )
