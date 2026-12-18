"""Unit tests for table-preserving chunking and Reciprocal Rank Fusion."""

from thai_fin_rag.ingestion.chunker import chunk_document
from thai_fin_rag.ingestion.pdf_parser import ExtractedPage, ExtractedTable, ParsedDocument
from thai_fin_rag.retrieval.models import RetrievedChunk
from thai_fin_rag.retrieval.rrf import reciprocal_rank_fusion


def test_chunk_document_preserves_page_and_splits_large_table_with_header() -> None:
    rows = ["| สินเชื่อ | เพดานดอกเบี้ย |", "| --- | --- |"]
    for i in range(1, 25):
        rows.append(f"| ประเภทสินเชื่อที่ {i} รายละเอียดเพิ่มเติมสำหรับลูกค้ารายย่อย | {15 + (i % 10)}% ต่อปี |")
    big_table = "\n".join(rows)

    doc = ParsedDocument(
        filename="bot_sample.pdf",
        title="ประกาศ ธปท.",
        total_pages=1,
        pages=[
            ExtractedPage(
                page_number=1,
                text="ประกาศธนาคารแห่งประเทศไทย เรื่อง หลักเกณฑ์การกำกับดูแลสินเชื่อส่วนบุคคลภายใต้การกำกับ " * 8,
                tables=[
                    ExtractedTable(
                        page_number=1,
                        markdown=big_table,
                        row_count=25,
                        col_count=2,
                    )
                ],
            )
        ],
    )

    chunks = chunk_document(doc, chunk_size=250, chunk_overlap=40, table_max_chars=500)
    text_chunks = [c for c in chunks if c.chunk_type == "text"]
    table_chunks = [c for c in chunks if c.chunk_type == "table"]

    assert len(text_chunks) >= 2
    assert len(table_chunks) >= 2
    # Every split table chunk must repeat the Markdown header row
    for tc in table_chunks:
        assert tc.page_number == 1
        assert tc.content.startswith("| สินเชื่อ | เพดานดอกเบี้ย |")
        assert tc.tokenized_content != ""


def test_rrf_boosts_documents_present_in_both_rankings() -> None:
    def make_chunk(cid: int, score: float) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=cid,
            filename="doc.pdf",
            page_number=cid,
            chunk_index=0,
            content=f"content {cid}",
            score=score,
        )

    vec_ranked = [make_chunk(1, 0.90), make_chunk(2, 0.85), make_chunk(3, 0.80)]
    bm25_ranked = [make_chunk(2, 12.0), make_chunk(4, 9.5), make_chunk(1, 7.0)]

    fused = reciprocal_rank_fusion(vec_ranked, bm25_ranked, k=60, top_n=4)
    ids = [c.chunk_id for c in fused]
    # Chunk 2 is rank 2 in vector + rank 1 in BM25 -> highest combined RRF
    assert ids[0] == 2
    assert ids[1] == 1
    assert fused[0].vector_score == 0.85
    assert fused[0].bm25_score == 12.0
    assert fused[0].rrf_score is not None
