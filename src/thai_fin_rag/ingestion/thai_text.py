"""Thai text normalization and tokenization utilities for financial PDFs."""

from __future__ import annotations

import re
import unicodedata

from pythainlp.tokenize import word_tokenize
from pythainlp.util import normalize as pythainlp_normalize

# Adobe / legacy Thai PDF font Private Use Area (PUA) presentation glyph map
_THAI_PUA_MAP = str.maketrans(
    {
        "\uf700": "\u0e10",  # ฐ
        "\uf701": "\u0e34",  # ิ
        "\uf702": "\u0e35",  # ี
        "\uf703": "\u0e36",  # ึ
        "\uf704": "\u0e37",  # ื
        "\uf705": "\u0e48",  # ่
        "\uf706": "\u0e49",  # ้
        "\uf707": "\u0e4a",  # ๊
        "\uf708": "\u0e4b",  # ๋
        "\uf709": "\u0e4c",  # ์
        "\uf70a": "\u0e48",  # ่
        "\uf70b": "\u0e49",  # ้
        "\uf70c": "\u0e4a",  # ๊
        "\uf70d": "\u0e4b",  # ๋
        "\uf70e": "\u0e4c",  # ์
        "\uf70f": "\u0e0d",  # ญ
        "\uf710": "\u0e31",  # ั
        "\uf711": "\u0e4d",  # ํ
        "\uf712": "\u0e47",  # ็
        "\uf713": "\u0e48",  # ่
        "\uf714": "\u0e49",  # ้
        "\uf715": "\u0e4a",  # ๊
        "\uf716": "\u0e4b",  # ๋
        "\uf717": "\u0e4c",  # ์
        "\uf718": "\u0e38",  # ุ
        "\uf719": "\u0e39",  # ู
        "\uf71a": "\u0e3a",  # ฺ
    }
)

# Zero-width and invisible control characters commonly found in Thai PDFs
_INVISIBLE_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
# Spaces accidentally inserted before Thai combining marks/vowels in legacy PDFs
_SPACE_BEFORE_COMBINING_RE = re.compile(r"\s+([\u0e31\u0e34-\u0e3a\u0e47-\u0e4e])")
# Legacy PDF encoding artifact: Nikhahit + Sara Aa -> Sara Am
_DECOMPOSED_SARA_AM_RE = re.compile(r"\u0e4d\u0e32")
# Legacy Thai PDF font artifact: Sara Am decomposed into "<consonant>[tone] า"
# (Thai words never begin with standalone า, so "<Thai consonant>[tone] า" is always Sara Am)
_SPACE_BROKEN_SARA_AM_RE = re.compile(r"([\u0e01-\u0e2e][\u0e48-\u0e4b]?)[ \t]+\u0e32")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
# Punctuation / non-informative tokens to drop from keyword search tokens
_TOKEN_KEEP_RE = re.compile(r"[\u0e00-\u0e7fa-zA-Z0-9.%/-]+")


def normalize_thai_text(text: str) -> str:
    """Clean and normalize Thai text extracted from financial PDFs.

    Fixes common Thai PDF extraction artifacts:
    - Adobe/Thai PDF Private Use Area (PUA U+F700-U+F71A) presentation glyphs
    - Invisible zero-width characters
    - Decomposed Sara Am (นิคหิต + สระอา or space-broken ส า -> สำ)
    - Stray spaces before combining vowels / tone marks
    - Reordered tone marks and repeated marks via PyThaiNLP
    """
    if not text:
        return ""

    cleaned = text.translate(_THAI_PUA_MAP)
    cleaned = unicodedata.normalize("NFC", cleaned)
    cleaned = _INVISIBLE_RE.sub("", cleaned)
    cleaned = _DECOMPOSED_SARA_AM_RE.sub("\u0e33", cleaned)
    cleaned = _SPACE_BROKEN_SARA_AM_RE.sub(r"\1" + "\u0e33", cleaned)
    cleaned = _SPACE_BEFORE_COMBINING_RE.sub(r"\1", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    # Normalize line-by-line to preserve Markdown table / paragraph layout
    normalized_lines: list[str] = []
    for line in cleaned.split("\n"):
        line = pythainlp_normalize(line)
        line = _MULTI_SPACE_RE.sub(" ", line).strip()
        normalized_lines.append(line)

    result = "\n".join(normalized_lines)
    result = _MULTI_NEWLINE_RE.sub("\n\n", result).strip()
    return result


def tokenize_thai_for_search(text: str) -> list[str]:
    """Segment Thai + English/numeric text into search tokens for BM25 & PostgreSQL FTS."""
    normalized = normalize_thai_text(text).lower()
    if not normalized:
        return []

    raw_tokens = word_tokenize(normalized, engine="newmm", keep_whitespace=False)
    tokens: list[str] = []
    for tok in raw_tokens:
        tok = tok.strip()
        if not tok:
            continue
        if _TOKEN_KEEP_RE.fullmatch(tok):
            # Preserve numbers, percentages, Thai words, and English acronyms (>=1 char for Thai/num)
            if len(tok) == 1 and tok in {".", "-", "/", "%"}:
                continue
            tokens.append(tok)
    return tokens


def tokenize_thai_to_string(text: str) -> str:
    """Return space-delimited Thai tokens suitable for PostgreSQL `to_tsvector('simple', ...)`."""
    return " ".join(tokenize_thai_for_search(text))
