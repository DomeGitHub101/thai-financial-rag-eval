"""Pydantic schemas enforcing mandatory citations and guardrail contracts."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from thai_fin_rag.retrieval.models import RetrievalMode, RetrievedChunk

NOT_FOUND_ANSWER = "ไม่พบข้อมูลในเอกสาร"


class Citation(BaseModel):
    """Source citation referencing an exact document file and page number."""

    filename: str = Field(..., min_length=1, description="ชื่อไฟล์ PDF ต้นทาง")
    page_number: int = Field(..., ge=1, description="เลขหน้าในไฟล์ PDF (เริ่มที่ 1)")
    quote: str = Field(
        default="",
        description="ข้อความสั้น ๆ ที่ยกมาจากเอกสารเพื่อยืนยันคำตอบ",
    )


class LLMGeneratedAnswer(BaseModel):
    """Structured output schema enforced on the LLM response."""

    is_found: bool = Field(
        ...,
        description="true หากพบคำตอบที่ชัดเจนในเอกสารอ้างอิง, false หากไม่พบข้อมูลเพียงพอ",
    )
    answer: str = Field(
        ...,
        min_length=1,
        description="คำตอบภาษาไทยที่อ้างอิงเฉพาะข้อมูลในเอกสาร หรือ 'ไม่พบข้อมูลในเอกสาร'",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="รายการอ้างอิง (ชื่อไฟล์ + เลขหน้า) ที่สนับสนุนคำตอบ",
    )

    @model_validator(mode="after")
    def enforce_citation_contract(self) -> LLMGeneratedAnswer:
        if not self.is_found:
            self.answer = NOT_FOUND_ANSWER
            self.citations = []
            return self
        if not self.citations:
            raise ValueError("Citations are required whenever is_found=True")
        return self


class LatencyBreakdown(BaseModel):
    retrieval_ms: float
    rerank_ms: float
    generation_ms: float
    total_ms: float


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000, description="คำถามภาษาไทยเกี่ยวกับเอกสารการเงิน")
    mode: RetrievalMode = Field(default="hybrid_rerank", description="โหมดการค้นหา")
    top_k: int = Field(default=5, ge=1, le=15, description="จำนวน chunks ที่ใช้ตอบ")
    filename_filter: str | None = Field(default=None, description="กรองเฉพาะชื่อไฟล์ที่ระบุ")
    include_chunks: bool = Field(default=False, description="แนบ chunks ที่ค้นเจอในผลลัพธ์")


class RAGResponse(BaseModel):
    query: str
    answer: str
    is_found: bool
    citations: list[Citation] = Field(default_factory=list)
    guardrail_triggered: bool = False
    guardrail_reason: str | None = None
    retrieval_mode: RetrievalMode
    top_score: float
    latency: LatencyBreakdown
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
