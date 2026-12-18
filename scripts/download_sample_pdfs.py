"""Reproducibly download the 10 public Thai financial PDFs listed in data/raw/manifest.json."""

from __future__ import annotations

import json
import ssl
import urllib.request
from pathlib import Path

MANIFEST_PATH = Path("data/raw/manifest.json")
RAW_DIR = Path("data/raw")


def main() -> None:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

    entries = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    ctx = ssl.create_default_context()
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    for entry in entries:
        dest = RAW_DIR / entry["filename"]
        if dest.exists() and dest.stat().st_size > 0:
            print(f"EXISTS {dest.name} ({dest.stat().st_size:,} bytes)")
            continue
        url = entry["source_url"]
        print(f"FETCH  {dest.name} ...")
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=30, context=ctx) as resp:
            data = resp.read()
        if data[:4] != b"%PDF":
            raise ValueError(f"URL did not return a PDF for {dest.name}: {url}")
        dest.write_bytes(data)
        print(f"SAVED  {dest.name} ({len(data):,} bytes)")


if __name__ == "__main__":
    main()
