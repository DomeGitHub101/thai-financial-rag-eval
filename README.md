# Thai Financial Document RAG & Evaluation Engine

A standalone, production-oriented **Thai Financial Document Retrieval-Augmented Generation (RAG) & Automated Evaluation Engine** built over **10 real public Thai financial PDFs** (Bank of Thailand regulations & SCB product disclosure sales sheets; 118 pages, 340 chunks including 95 structured Markdown tables).

Designed to solve real-world Thai NLP & financial RAG failure modes:
- **Thai PDF Encoding & Table Preservation:** Normalizes legacy Thai PDF font artifacts (**711 Adobe/Thai PUA presentation glyphs `U+F700–U+F71A` → 0**, decomposed/space-broken Sara Am `ส าคัญ` → `สำคัญ`) and extracts financial tables as header-preserving Markdown chunks. Table grids come from `pdfplumber` and cell text from PyMuPDF, which keeps Thai vowels and tone marks in order (`บตั ร` → `บัตร`).
- **Clause-Aware Chunking:** Splits regulations on clause numbers and keeps sub-clauses such as `(4.1)` with the clause `(4)` that introduces them.
- **Thai-Aware Hybrid Retrieval on PostgreSQL (`pgvector`):** Combines `pgvector` HNSW cosine search (`BAAI/bge-m3`), Thai-tokenized Okapi BM25 (`pythainlp` `newmm` + PostgreSQL `tsvector` GIN index), **Reciprocal Rank Fusion (RRF)**, and FP16 **Cross-Encoder Reranking** (`BAAI/bge-reranker-v2-m3`).
- **2-Layer Pydantic Guardrails & Mandatory Citations:**
  1. *Pre-generation:* Short-circuits to `"ไม่พบข้อมูลในเอกสาร"` with **0 LLM calls** when the calibrated Cross-Encoder relevance probability falls below `MIN_RERANK_SCORE`.
  2. *Post-generation:* Enforces strict Pydantic `LLMGeneratedAnswer` structured output (`filename`, `page_number`, `quote`) and verifies every citation exists in the retrieved source chunks.
- **Automated Evaluation Pipeline (`pytest -m eval`):** Evaluates a **45-question Golden Set** (factual, tabular, cross-document multi-hop, and 8 unanswerable negatives) measuring **Recall@5, MRR@5, Facts@5, Faithfulness (LLM-as-a-Judge), Citation Accuracy, Refusal Accuracy, and p50/p95 Latency** across 4 retrieval pipelines.

---

## Minimal Web UI Preview

Built-in minimal web interface (`GET /`) showing both a **pre-generation Guardrail refusal** (`0 ms` LLM call on an out-of-domain gold price query) and a **Pydantic-cited answer** (`bot_sns_11_credit_card.pdf`, Page 1) with live latency telemetry:

![Thai Financial RAG Minimal Web UI](docs/screenshots/web_ui.png)

---

## Architecture

```mermaid
flowchart TD
    A["Thai Financial PDFs (10 public PDFs)"] --> B["PDF Parser (PyMuPDF + pdfplumber)"]
    B --> C["Thai Normalizer (PUA -> Unicode, Sara Am fix, MD Tables)"]
    C --> D["Page- & Clause-Aware Chunker + PyThaiNLP Tokenization"]
    D --> E["Dense Embeddings (BGE-M3 / Gemini)"]
    E --> F[("PostgreSQL 16 + pgvector (HNSW) + tsvector (GIN)")]

    Q["User Query (FastAPI / CLI)"] --> R1["Dense Vector Search (Top-20)"]
    Q --> R2["Thai-Tokenized BM25 (Top-20)"]
    F --> R1
    F --> R2
    R1 --> RRF["Reciprocal Rank Fusion (k=60)"]
    R2 --> RRF
    RRF --> RR["Cross-Encoder Reranker (BGE-Reranker-v2-M3 FP16 -> Top-5)"]
    RR --> G1{"Score >= Threshold?"}
    G1 -- "No" --> NF["Refusal: ไม่พบข้อมูลในเอกสาร (0 LLM calls)"]
    G1 -- "Yes" --> LLM["Gemini Structured Output (Pydantic Schema)"]
    LLM --> G2{"Citations Verified in Retrieved Chunks?"}
    G2 -- "No" --> NF
    G2 -- "Yes" --> OUT["Validated Thai Answer + Exact (filename, page_number)"]
```

---

## Benchmark Results (45-Question Thai Financial Golden Set)

### Retrieval quality (current code, 340 chunks)

Measured with `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` in `--retrieval-only` mode. Raw logs: [`eval/results/retrieval_latest.json`](eval/results/retrieval_latest.json).

| Pipeline Mode | Recall@5 | MRR@5 | Facts@5 |
| :--- | :---: | :---: | :---: |
| **Baseline (Dense Vector)** | 100.0% | 92.8% | 96.6% |
| **BM25 (Thai Tokenized)** | 97.3% | 90.8% | 95.3% |
| **Hybrid (BM25 + Vector + RRF)** | 100.0% | 90.8% | 98.0% |
| **Hybrid + Cross-Encoder Rerank** | **100.0%** | **95.5%** | **98.7%** |

Recall@5 only checks that a chunk from the expected page was retrieved. **Facts@5** checks that the key facts of the answer appear in the retrieved chunks from those pages.

### Generation quality and latency (earlier version, 359 chunks)

These figures predate the table-text and clause-chunking changes and have **not been re-measured since**. They were taken on an RTX 4060 8GB with `gemini-3.5-flash-lite` (automatic `gemini-3.1-flash-lite` fallback) as both generator and Faithfulness LLM-as-a-Judge. Raw logs: [`eval/results/benchmark_latest.json`](eval/results/benchmark_latest.json).

| Pipeline Mode | Faithfulness | Citation Acc | Refusal Acc (Unanswerable) | Retrieval p50 / p95 (ms) | E2E p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Dense Vector)** | 100.0% | 94.6% | 100.0% | 180.8 / 274.5 | 3,714.5 / 22,775.6\* |
| **BM25 (Thai Tokenized)** | — | — | — | 1.5 / 2.2 | — |
| **Hybrid (BM25 + Vector + RRF)** | — | — | — | 48.5 / 53.0 | — |
| **Hybrid + Cross-Encoder Rerank** | **98.9%** | **97.3%** | **100.0%** | **543.2 / 660.5** | **4,982.7 / 52,917.7\*** |

> \* **Latency note:** Warm retrieval + FP16 Cross-Encoder reranking on RTX 4060 runs at **~430–660 ms p95** (a **3.4x speedup** over FP32's 1,477 ms). Elevated E2E p95 reflects transient Gemini API Free Tier `503/504` retries handled transparently by the automatic model fallback pool; typical E2E median latency (`p50`) is **3.7–5.0 s**, and unanswerable queries short-circuit in **~410 ms** with zero LLM calls.
>
> On a GTX 1050 Ti 4GB, Hybrid + Rerank retrieval takes about 5.5 s per query (p50).

### Key Quantitative Findings (Error Analysis)
1. **Fixing the ingested text helped every pipeline** (previous version → current code):
   - Dense Vector Recall@5 rose from 96.0% to 100.0%, BM25 from 93.2% to 97.3%, and Hybrid + Rerank MRR@5 from 93.9% to 95.5%.
   - On `q12` (*when face comparison is required for Mobile Banking*), Recall@5 was already 1.0 but Facts@5 was 0.0: the list of cases had been split from the clause introducing it. Clause-aware chunking raised Facts@5 to 1.0.
2. **Reranking improves ranking rather than page recall:** Dense Vector now also reaches 100.0% Recall@5, but Hybrid + Rerank leads on MRR@5 (95.5% vs. 92.8%) and Facts@5 (98.7% vs. 96.6%).
3. **Superior Guardrail Calibration (Zero-Cost Out-of-Domain Refusal):**
   - Cross-Encoder probabilities cleanly separated all 37 answerable queries (`min = 0.8676`, `median = 0.9962`) from all 8 unanswerable queries (`max = 0.4239`, `median = 0.0107`) at `MIN_RERANK_SCORE = 0.50`.
   - By contrast, Dense Vector cosine scores overlap: `q40` (unanswerable KBank home loan) scored `0.6565`, above one answerable query (`q09`, `0.6549`) and above `MIN_VECTOR_SCORE = 0.60`, so it would reach the LLM. Hybrid + Rerank blocks it before generation.

**Known limitations:** clauses that continue onto the next page are still split, and `q06` (*3 risk categories in the BOT AI policy*) retrieves only half of its key facts.

---

## Corpus (10 Public Thai Financial PDFs)

| File | Source | Pages | Text Chunks | Table Chunks | Total |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `bot_sns_11_credit_card.pdf` | BOT Interest Ceilings (Credit Card / P-Loan / Nano / Leasing) | 1 | 6 | 0 | 6 |
| `bot_responsible_lending_circular.pdf` | BOT Responsible Lending Notification (2568) | 66 | 144 | 49 | 193 |
| `bot_4_2568_mobile_banking_security.pdf` | BOT Notification 4/2568 — Mobile Banking Security | 11 | 28 | 5 | 33 |
| `bot_2568_ai_risk_management.pdf` | BOT Policy Guideline (2568) — AI Risk Management | 13 | 34 | 2 | 36 |
| `bot_42_2568_related_lending.pdf` | BOT Notification 42/2568 — Related Lending | 9 | 19 | 0 | 19 |
| `scb_savings_sales_sheet.pdf` | SCB Product Sales Sheet — Savings Account | 2 | 1 | 5 | 6 |
| `scb_fixed_deposit_sales_sheet.pdf` | SCB Product Sales Sheet — Fixed Deposit (1–36M) | 2 | 1 | 7 | 8 |
| `scb_fcd_sales_sheet.pdf` | SCB Product Sales Sheet — Foreign Currency Deposit (FCD) | 7 | 5 | 10 | 15 |
| `scb_debit_lets_sales_sheet.pdf` | SCB Product Sales Sheet — Debit LET'S EXTRA PLUS | 4 | 4 | 12 | 16 |
| `scb_planet_plus_sales_sheet.pdf` | SCB Product Sales Sheet — SCB PLANET PLUS | 3 | 3 | 5 | 8 |
| **Total** | **10 Official PDFs** | **118** | **245** | **95** | **340** |

---

## Tech Stack

- **Backend & API:** Python 3.11, FastAPI, Uvicorn, Pydantic v2, `pydantic-settings`
- **Database:** PostgreSQL 16 + `pgvector` (HNSW vector index + Thai-tokenized `tsvector` GIN index)
- **Thai NLP & PDF Parsing:** PyMuPDF (`pymupdf`), `pdfplumber`, `pythainlp` (`newmm`), custom Thai PUA glyph & Sara Am normalizer
- **Retrieval & Reranking:** `sentence-transformers` (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`), `rank-bm25`, Reciprocal Rank Fusion
- **LLM & Judge:** Google GenAI SDK (`google-genai`, Free Tier compatible) + Ollama local fallback + deterministic Mock provider
- **Testing & DevOps:** `pytest`, Docker Compose, Ruff, GitHub Actions CI (with live `pgvector` service container)

---

## Quickstart

### 1. Environment & PostgreSQL (`pgvector`)
```bash
cp .env.example .env
# Add your free Google AI Studio key in .env: GEMINI_API_KEY=...

docker compose up -d postgres
```

### 2. Install Python Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -e ".[dev,local-models]"
# (Optional for NVIDIA GPU) install CUDA PyTorch from https://pytorch.org/get-started/locally/
```

### 3. Download Corpus & Ingest PDFs
```bash
python scripts/download_sample_pdfs.py
python -m thai_fin_rag.ingestion.pipeline --dir data/raw
```

### 4. Run the Web UI & API Server (or CLI)
```bash
uvicorn thai_fin_rag.api.app:app --reload --port 8000
# Minimal Web UI:  http://localhost:8000
# API Swagger UI:  http://localhost:8000/docs
```

Or query directly from the CLI:
```bash
python scripts/ask.py "ตามประกาศ ธปท. เพดานดอกเบี้ยบัตรเครดิตและสินเชื่อส่วนบุคคลมีทะเบียนรถอยู่ที่กี่เปอร์เซ็นต์ต่อปี?"
```

### 5. Run Tests & Automated Evaluation
```bash
# 1) Fast unit tests (no DB or API required)
pytest -m "not integration and not eval" -v

# 2) PostgreSQL + pgvector integration test
pytest -m integration -v

# 3) Retrieval-only 4-mode benchmark (fast, zero LLM cost)
python -m thai_fin_rag.eval.runner --golden eval/golden_set.json --retrieval-only --output eval/results/retrieval_latest.json

# 4) Full E2E RAG evaluation with pytest quality gates
pytest -m eval -v -s
```

---

## Example API Usage

### Answerable Query (`POST /query`)
```json
{
  "query": "ตามประกาศ ธปท. เพดานดอกเบี้ยบัตรเครดิตอยู่ที่กี่เปอร์เซ็นต์ต่อปี?",
  "mode": "hybrid_rerank",
  "top_k": 5
}
```
Response:
```json
{
  "query": "ตามประกาศ ธปท. เพดานดอกเบี้ยบัตรเครดิตอยู่ที่กี่เปอร์เซ็นต์ต่อปี?",
  "answer": "ตามประกาศธนาคารแห่งประเทศไทยที่ สนส. 11/2563 เพดานอัตราดอกเบี้ยบัตรเครดิตเมื่อคำนวณรวมค่าปรับ ค่าบริการ และค่าธรรมเนียมแบบลดต้นลดดอก ต้องไม่เกินร้อยละ 16 ต่อปี",
  "is_found": true,
  "citations": [
    {
      "filename": "bot_sns_11_credit_card.pdf",
      "page_number": 1,
      "quote": "ประกาศธนาคารแห่งประเทศไทยที่ สนส. 11/2563 ... ต้องไม่เกินร้อยละ 16 ต่อปี"
    }
  ],
  "guardrail_triggered": false,
  "retrieval_mode": "hybrid_rerank",
  "top_score": 0.8488
}
```

### Out-of-Domain Query (Pre-Generation Guardrail Triggered)
```json
{
  "query": "ราคาทองคำแท่งวันนี้บาทละเท่าไร?",
  "answer": "ไม่พบข้อมูลในเอกสาร",
  "is_found": false,
  "citations": [],
  "guardrail_triggered": true,
  "guardrail_reason": "rerank_score_below_threshold (0.0042 < 0.5)",
  "retrieval_mode": "hybrid_rerank",
  "top_score": 0.0042
}
```

---

## Project Structure

```text
├── .github/workflows/ci.yml        # Ruff + Unit Tests + pgvector Integration CI
├── data/raw/                       # 10 public Thai financial PDFs + manifest.json
├── db/init.sql                     # PostgreSQL schema (pgvector HNSW + Thai tsvector GIN)
├── eval/
│   ├── golden_set.json             # 45 curated Thai financial Q&A pairs (37 pos + 8 neg)
│   └── results/                    # benchmark_latest.json (full), retrieval_latest.json (retrieval-only)
├── scripts/
│   ├── download_sample_pdfs.py     # Reproducible corpus downloader
│   ├── inspect_corpus.py           # Thai PDF extraction & PUA audit tool
│   └── ask.py                      # Interactive Rich CLI
├── src/thai_fin_rag/
│   ├── api/app.py                  # FastAPI endpoints (/health, /documents, /ingest, /query)
│   ├── ingestion/                  # Thai normalizer, PDF/table parser, chunker, embeddings
│   ├── retrieval/                  # pgvector + Thai BM25 + RRF + Cross-Encoder reranker
│   ├── generation/                 # Pydantic schemas, 2-layer guardrails, Gemini/Ollama/Mock LLM
│   └── eval/                       # Metrics (Recall@5, MRR, Facts@5, p95), Faithfulness Judge, Runner
├── tests/                          # Unit, pgvector integration, and pytest eval suites
├── docker-compose.yml
├── Dockerfile
└── pyproject.toml
```
