"""Unit tests for Thai text normalization and search tokenization."""

from thai_fin_rag.ingestion.thai_text import (
    normalize_thai_text,
    tokenize_thai_for_search,
    tokenize_thai_to_string,
)


def test_normalize_decomposed_sara_am_and_invisible_chars() -> None:
    raw = "อัตราดอกเบี้ยส\u0e4d\u0e32หรับ\u200bสินเชื่อ   ส่วนบุคคล"
    cleaned = normalize_thai_text(raw)
    assert "สำหรับ" in cleaned
    assert "\u200b" not in cleaned
    assert "  " not in cleaned


def test_normalize_thai_pua_glyphs_and_space_broken_sara_am() -> None:
    # Real artifacts observed in Bank of Thailand & SCB Thai PDFs
    raw = "สินเชื่อส\uf70aวนบุคคล ต\uf70aอป\uf702 ก าหนดหล\u0e31กเกณฑ\uf70eส าคัญ"
    cleaned = normalize_thai_text(raw)
    assert "ส่วนบุคคล" in cleaned
    assert "ต่อปี" in cleaned
    assert "กำหนด" in cleaned
    assert "สำคัญ" in cleaned
    assert all(not (0xF700 <= ord(c) <= 0xF71F) for c in cleaned)


def test_normalize_preserves_multiline_table_structure() -> None:
    raw = "| ประเภท | อัตราดอกเบี้ย |\n| --- | --- |\n| บัตรเครดิต | 16% |"
    cleaned = normalize_thai_text(raw)
    assert len(cleaned.splitlines()) == 3
    assert "16%" in cleaned


def test_tokenize_thai_financial_terms() -> None:
    tokens = tokenize_thai_for_search("เพดานดอกเบี้ยบัตรเครดิตไม่เกิน 16% ต่อปี ตามประกาศ ธปท.")
    assert "16" in tokens
    assert "ดอกเบี้ย" in tokens
    assert "บัตรเครดิต" in tokens
    token_str = tokenize_thai_to_string("สินเชื่อส่วนบุคคล 25%")
    assert "25" in token_str.split()
