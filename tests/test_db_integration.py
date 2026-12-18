"""PostgreSQL + pgvector integration tests (run with pytest -m integration)."""

from __future__ import annotations

import os

import pytest

from thai_fin_rag.config import Settings
from thai_fin_rag.db import Database
from thai_fin_rag.ingestion.embeddings import MockEmbeddingProvider
from thai_fin_rag.ingestion.thai_text import tokenize_thai_to_string
from thai_fin_rag.retrieval.reranker import LexicalOverlapReranker
from thai_fin_rag.retrieval.retriever import HybridRetriever


@pytest.mark.integration
def test_pgvector_and_hybrid_retrieval_integration() -> None:
    db_url = os.getenv(
        "DATABASE_URL",
        "postgresql://rag_user:rag_password@localhost:5432/thai_fin_rag",
    )
    db = Database(db_url)
    db.init_schema()

    embedder = MockEmbeddingProvider(dimension=1024)
    sample_texts = [
        "ประกาศ ธปท. กำหนดเพดานอัตราดอกเบี้ยบัตรเครดิตไม่เกินร้อยละ 16 ต่อปี",
        "สินเชื่อส่วนบุคคลภายใต้การกำกับ กำหนดเพดานดอกเบี้ยไม่เกินร้อยละ 25 ต่อปี",
        "สินเชื่อรายย่อยเพื่อการประกอบอาชีพ นาโนไฟแนนซ์ เพดานดอกเบี้ยไม่เกินร้อยละ 33 ต่อปี",
    ]
    embeddings = embedder.embed_documents(sample_texts)

    doc_id = db.upsert_document(
        filename="_ci_integration_test.pdf",
        title="CI Integration Test Doc",
        source_url=None,
        doc_type="test",
        total_pages=3,
        file_hash="ci_test_hash",
    )
    records = [
        {
            "filename": "_ci_integration_test.pdf",
            "page_number": idx + 1,
            "chunk_index": 0,
            "chunk_type": "text",
            "content": txt,
            "tokenized_content": tokenize_thai_to_string(txt),
            "embedding": emb,
            "metadata": {"test": True},
        }
        for idx, (txt, emb) in enumerate(zip(sample_texts, embeddings, strict=True))
    ]
    db.replace_document_chunks(doc_id, records)

    # Verify PostgreSQL Thai-tokenized Full-Text Search works
    fts_rows = db.search_fulltext(
        tokenize_thai_to_string("เพดานดอกเบี้ยบัตรเครดิต 16"),
        limit=3,
        filename_filter="_ci_integration_test.pdf",
    )
    assert len(fts_rows) >= 1
    assert fts_rows[0]["page_number"] == 1

    # Verify HybridRetriever across modes
    settings = Settings(database_url=db_url, embedding_provider="mock", reranker_provider="none")
    retriever = HybridRetriever(
        db=db,
        embedder=embedder,
        reranker=LexicalOverlapReranker(),
        settings=settings,
    )
    retriever.refresh_bm25_index()

    res = retriever.retrieve(
        "นาโนไฟแนนซ์ เพดานดอกเบี้ยเท่าไร",
        mode="hybrid_rerank",
        top_k=3,
        filename_filter="_ci_integration_test.pdf",
    )
    assert len(res.chunks) >= 1
    assert res.chunks[0].page_number == 3

    # Clean up test document
    with db.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE filename = %s;", ("_ci_integration_test.pdf",))
