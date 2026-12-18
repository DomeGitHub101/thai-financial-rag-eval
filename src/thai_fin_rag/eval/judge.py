"""Faithfulness evaluation judges (Gemini LLM-as-a-Judge + deterministic lexical fallback)."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

from pydantic import BaseModel, Field

from thai_fin_rag.config import Settings, get_settings
from thai_fin_rag.generation.schemas import NOT_FOUND_ANSWER
from thai_fin_rag.ingestion.thai_text import tokenize_thai_for_search
from thai_fin_rag.retrieval.models import RetrievedChunk


class FaithfulnessVerdict(BaseModel):
    score: float = Field(..., ge=0.0, le=1.0, description="สัดส่วนข้อเท็จจริงที่มีหลักฐานรองรับ (0.0-1.0)")
    supported_claims: int = Field(..., ge=0)
    total_claims: int = Field(..., ge=0)
    reasoning: str = Field(default="")


JUDGE_SYSTEM_PROMPT = """คุณคือผู้ประเมินความซื่อสัตย์ของคำตอบ (Faithfulness Judge) สำหรับระบบ RAG เอกสารการเงินภาษาไทย
หน้าที่ของคุณ:
1. แยกคำตอบ (Answer) ออกเป็นข้อเท็จจริงย่อย ๆ (atomic claims)
2. ตรวจสอบทีละข้อว่ามีหลักฐานรองรับอย่างชัดเจนใน "เอกสารอ้างอิง (Context)" หรือไม่
3. คำนวณ score = supported_claims / total_claims (ระหว่าง 0.0 ถึง 1.0)
4. หากคำตอบเป็น "ไม่พบข้อมูลในเอกสาร" ให้พิจารณาว่า Context ไม่มีข้อมูลเพียงพอจริงหรือไม่ (ถ้าไม่มีจริง score = 1.0)
"""


class FaithfulnessJudge(ABC):
    @abstractmethod
    def evaluate(
        self,
        question: str,
        answer: str,
        chunks: list[RetrievedChunk],
    ) -> FaithfulnessVerdict:
        """Evaluate whether the generated answer is faithful to retrieved context."""


class GeminiFaithfulnessJudge(FaithfulnessJudge):
    """LLM-as-a-Judge using Gemini structured output with automatic model fallback."""

    DEFAULT_FALLBACKS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-3.5-flash-lite",
        fallback_models: tuple[str, ...] | None = None,
    ) -> None:
        from google import genai
        from google.genai import types

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=45_000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        self.model_name = model_name
        self.model_pool = [model_name] + [
            m for m in (fallback_models or self.DEFAULT_FALLBACKS) if m != model_name
        ]

    def evaluate(
        self,
        question: str,
        answer: str,
        chunks: list[RetrievedChunk],
    ) -> FaithfulnessVerdict:
        from google.genai import types

        context = "\n\n".join(
            f"[{c.filename} หน้า {c.page_number}]\n{c.content}" for c in chunks
        )
        prompt = (
            f"คำถาม: {question}\n\n"
            f"เอกสารอ้างอิง (Context):\n{context or '(ไม่มีเอกสาร)'}\n\n"
            f"คำตอบของระบบ (Answer):\n{answer}\n\n"
            f"ประเมิน Faithfulness ของคำตอบเทียบกับ Context เท่านั้น"
        )

        last_err: Exception | None = None
        for attempt in range(8):
            active_model = self.model_pool[attempt % len(self.model_pool)]
            try:
                resp = self.client.models.generate_content(
                    model=active_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=JUDGE_SYSTEM_PROMPT,
                        temperature=0.0,
                        response_mime_type="application/json",
                        response_schema=FaithfulnessVerdict,
                    ),
                )
                if resp.parsed is not None:
                    return FaithfulnessVerdict.model_validate(resp.parsed)
                if resp.text:
                    return FaithfulnessVerdict.model_validate_json(resp.text)
                raise ValueError("Empty judge response")
            except Exception as exc:
                last_err = exc
                msg = str(exc).lower()
                is_retryable = any(
                    code in msg
                    for code in (
                        "429",
                        "resource_exhausted",
                        "500",
                        "502",
                        "503",
                        "504",
                        "unavailable",
                        "deadline",
                        "timeout",
                        "temporarily",
                        "connection",
                        "404",
                    )
                )
                if not is_retryable:
                    raise
                time.sleep(min(2.0 * (2 ** (attempt // len(self.model_pool))), 30.0))
        raise RuntimeError(f"Faithfulness judge failed after retries: {last_err}")


class LexicalFaithfulnessJudge(FaithfulnessJudge):
    """Deterministic Thai token-grounding faithfulness proxy for offline/CI evaluation."""

    def evaluate(
        self,
        question: str,
        answer: str,
        chunks: list[RetrievedChunk],
    ) -> FaithfulnessVerdict:
        if answer.strip() == NOT_FOUND_ANSWER:
            return FaithfulnessVerdict(
                score=1.0,
                supported_claims=1,
                total_claims=1,
                reasoning="Refusal fallback triggered.",
            )
        if not chunks:
            return FaithfulnessVerdict(
                score=0.0,
                supported_claims=0,
                total_claims=1,
                reasoning="No supporting context provided.",
            )

        answer_tokens = set(tokenize_thai_for_search(answer))
        context_tokens: set[str] = set()
        for c in chunks:
            context_tokens.update(tokenize_thai_for_search(c.content))
            context_tokens.update(tokenize_thai_for_search(c.filename))

        if not answer_tokens:
            return FaithfulnessVerdict(score=0.0, supported_claims=0, total_claims=0)

        matched = len(answer_tokens & context_tokens)
        score = round(matched / len(answer_tokens), 4)
        return FaithfulnessVerdict(
            score=score,
            supported_claims=matched,
            total_claims=len(answer_tokens),
            reasoning="Lexical Thai token grounding ratio.",
        )


def build_faithfulness_judge(settings: Settings | None = None) -> FaithfulnessJudge:
    cfg = settings or get_settings()
    if cfg.llm_provider == "gemini" and cfg.gemini_api_key:
        return GeminiFaithfulnessJudge(
            api_key=cfg.gemini_api_key,
            model_name=cfg.gemini_judge_model,
        )
    return LexicalFaithfulnessJudge()
