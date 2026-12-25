"""Regression tests for Thai text inside PDF tables."""

from pathlib import Path

import pytest

from thai_fin_rag.ingestion.pdf_parser import _extract_table_rows, _text_in_bbox, parse_pdf

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


class _FakeRow:
    def __init__(self, cells):
        self.cells = cells


class _FakeTable:
    rows = [_FakeRow([(0, 0, 10, 10), (10, 0, 20, 10), None])]

    def extract(self):
        return [["บตั ร", "16%", None]]


def test_text_in_bbox_keeps_reading_order_and_ignores_other_cells() -> None:
    chars = [(1, "ก", 2, 2), (1, "\u0e31", 1, 1), (1, "X", 15, 2), (2, "ข", 2, 8)]
    assert _text_in_bbox(chars, (0, 0, 10, 10)) == "ก\u0e31\nข"


def test_extract_table_rows_falls_back_per_cell_and_without_chars() -> None:
    chars = [(1, c, 5, 5) for c in "บัตร"]
    assert _extract_table_rows(_FakeTable(), chars) == [["บัตร", "16%", None]]
    assert _extract_table_rows(_FakeTable(), None) == [["บตั ร", "16%", None]]


@pytest.mark.parametrize(
    ("filename", "page", "expected"),
    [
        ("scb_debit_lets_sales_sheet.pdf", 3, ["แจ้งอายัดบัตรทันที", "ศูนย์บริการลูกค้า", "0-2777-7777"]),
        ("scb_debit_lets_sales_sheet.pdf", 2, ["บัตรหายมีความเสี่ยง"]),
    ],
)
def test_thai_table_text_is_not_scrambled(filename: str, page: int, expected: list[str]) -> None:
    tables = "\n".join(t.markdown for t in parse_pdf(DATA_DIR / filename).pages[page - 1].tables)
    for phrase in expected:
        assert phrase in tables
    assert "บตั" not in tables
    assert "ลกู" not in tables
