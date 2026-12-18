"""LLM generation providers enforcing Pydantic structured outputs with citations."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod

import httpx

from thai_fin_rag.config import Settings, get_settings
from thai_fin_rag.generation.schemas import (
    NOT_FOUND_ANSWER,
    Citation,
    LLMGeneratedAnswer,
)
from thai_fin_rag.retrieval.models import RetrievedChunk

SYSTEM_PROMPT = """คุณคือผู้เชี่ยวชาญด้านเอกสารการเงินและกฎระเบียบธนาคารแห่งประเทศไทย (ธปท.)
กฎเหล็กในการตอบคำถาม:
1. ตอบคำถามโดยอ้างอิงเฉพาะข้อมูลที่ปรากฏอยู่ใน "เอกสารอ้างอิง" ด้านล่างเท่านั้น ห้ามคาดเดาหรือนำความรู้ภายนอกมาเติม
2. หากข้อมูลในเอกสารอ้างอิงไม่เพียงพอหรือไม่เกี่ยวข้องกับคำถาม ให้ตั้งค่า is_found = false, answer = "ไม่พบข้อมูลในเอกสาร", และ citations = []
3. หากพบคำตอบ ให้ตั้งค่า is_found = true ตอบภาษาไทยอย่างกระชับ ชัดเจน ถูกต้องตามตัวเลข/เงื่อนไขในเอกสาร และระบุ citations โดยใช้ชื่อไฟล์ (filename) และเลขหน้า (page_number) ให้ตรงกับที่ระบุในเอกสารอ้างอิงทุกตัวอักษร
4. ในแต่ละ citation ให้ยกข้อความสั้น ๆ (quote) จากเอกสารมาสนับสนุนคำตอบด้วย
"""


def build_context_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[เอกสาร #{idx}] filename: {chunk.filename} | page_number: {chunk.page_number} | type: {chunk.chunk_type}\n"
            f"{chunk.content}"
        )
    context_str = "\n\n---\n\n".join(blocks)
    return (
        f"เอกสารอ้างอิง:\n{context_str}\n\n"
        f"คำถามของผู้ใช้: {query}\n\n"
        f"จงตอบกลับในรูปแบบ JSON ตาม Schema ที่กำหนดเท่านั้น"
    )


class LLMProvider(ABC):
    """Abstract interface for grounded RAG answer generation."""

    @abstractmethod
    def generate(self, query: str, chunks: list[RetrievedChunk]) -> LLMGeneratedAnswer:
        """Generate a citation-backed structured answer from retrieved chunks."""


class GeminiLLMProvider(LLMProvider):
    """Google Gemini API provider using native Pydantic structured outputs with model fallback."""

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
        pool = [model_name] + [m for m in (fallback_models or self.DEFAULT_FALLBACKS) if m != model_name]
        self.model_pool = pool

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> LLMGeneratedAnswer:
        from google.genai import types

        user_prompt = build_context_prompt(query, chunks)
        last_err: Exception | None = None

        for attempt in range(8):
            active_model = self.model_pool[attempt % len(self.model_pool)]
            try:
                resp = self.client.models.generate_content(
                    model=active_model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.0,
                        response_mime_type="application/json",
                        response_schema=LLMGeneratedAnswer,
                    ),
                )
                if resp.parsed is not None:
                    return LLMGeneratedAnswer.model_validate(resp.parsed)
                if resp.text:
                    return LLMGeneratedAnswer.model_validate_json(resp.text)
                raise ValueError("Empty response from Gemini")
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
                wait_s = min(2.0 * (2 ** (attempt // len(self.model_pool))), 30.0)
                time.sleep(wait_s)

        raise RuntimeError(f"Gemini generation failed after retries: {last_err}")


class OllamaLLMProvider(LLMProvider):
    """Local Ollama provider with JSON schema enforcement."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model_name: str = "qwen2.5:7b",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> LLMGeneratedAnswer:
        payload = {
            "model": self.model_name,
            "stream": False,
            "format": LLMGeneratedAnswer.model_json_schema(),
            "options": {"temperature": 0.0},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_context_prompt(query, chunks)},
            ],
        }
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        content = data["message"]["content"]
        return LLMGeneratedAnswer.model_validate(json.loads(content))


class MockLLMProvider(LLMProvider):
    """Deterministic extractive mock LLM for offline tests and CI."""

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> LLMGeneratedAnswer:
        if not chunks:
            return LLMGeneratedAnswer(is_found=False, answer=NOT_FOUND_ANSWER, citations=[])
        top = chunks[0]
        snippet = top.content[:180].strip()
        return LLMGeneratedAnswer(
            is_found=True,
            answer=f"จากเอกสาร {top.filename} หน้า {top.page_number}: {snippet}",
            citations=[
                Citation(
                    filename=top.filename,
                    page_number=top.page_number,
                    quote=snippet[:100],
                )
            ],
        )


def build_llm_provider(settings: Settings | None = None) -> LLMProvider:
    cfg = settings or get_settings()
    if cfg.llm_provider == "gemini":
        if not cfg.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        return GeminiLLMProvider(api_key=cfg.gemini_api_key, model_name=cfg.gemini_model)
    if cfg.llm_provider == "ollama":
        return OllamaLLMProvider(base_url=cfg.ollama_base_url, model_name=cfg.ollama_model)
    return MockLLMProvider()
