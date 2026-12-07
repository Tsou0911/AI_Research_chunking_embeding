"""Mô hình dữ liệu dùng chung (Pydantic)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


IngestionStatus = Literal["uploaded", "processed", "needs_ocr", "error"]


class DocumentMeta(BaseModel):
    document_id: str
    filename: str
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    year: Optional[int] = None
    source: str = ""
    doi: str = ""
    tags: list[str] = Field(default_factory=list)
    page_count: int = 0
    file_hash: str
    ingestion_status: IngestionStatus = "uploaded"
    empty_pages: list[int] = Field(default_factory=list)
    source_type: Literal["pdf", "image"] = "pdf"  # image: PDF được tạo từ ảnh tải lên
    ocr_pages: list[int] = Field(default_factory=list)  # trang có văn bản do OCR
    ocr_confidence: Optional[float] = None
    index_key: str = ""
    chunk_count: int = 0
    added_at: str = Field(default_factory=now_iso)
    error: str = ""

    @property
    def display_title(self) -> str:
        return self.title or self.filename


class Chunk(BaseModel):
    chunk_id: str
    document_id: str
    page: int  # số trang PDF vật lý (bắt đầu từ 1)
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceItem(BaseModel):
    claim: str = ""
    quote: str = ""
    document_id: str = ""
    page: int = 0
    chunk_id: str = ""
    verified: bool = False  # quote khớp nguyên văn với chunk nguồn


ReviewStatus = Literal["ai_draft", "edited", "approved", "rejected"]


class Note(BaseModel):
    note_id: str = ""
    title: str = ""
    kind: Literal["document", "idea", "student"] = "document"
    focus: str = ""
    main_idea: str = ""  # AI tổng hợp
    research_objective: str = ""  # trích từ tác giả (do AI diễn đạt, có bằng chứng)
    methodology: str = ""
    findings: str = ""
    limitations: str = ""
    evidence: list[EvidenceItem] = Field(default_factory=list)
    source_references: list[str] = Field(default_factory=list)  # document_id
    tags: list[str] = Field(default_factory=list)
    related_note_ids: list[str] = Field(default_factory=list)
    researcher_comment: str = ""  # nhận xét của người nghiên cứu (không do AI viết)
    review_status: ReviewStatus = "ai_draft"
    model: str = ""
    created_at: str = Field(default_factory=now_iso)
    coverage_note: str = ""

    @property
    def unverified_count(self) -> int:
        return sum(1 for e in self.evidence if not e.verified)


# ---- Knowledge Graph ----
class RawTriplet(BaseModel):
    """Đầu ra LLM cho một chunk (id nguồn có thể thiếu → được điền/kiểm từ chunk thật)."""
    subject: str
    relation: str
    object: str
    evidence: str
    document_id: Optional[str] = None
    page: Optional[int] = None
    chunk_id: Optional[str] = None


class ExtractionResult(BaseModel):
    triplets: list[RawTriplet] = Field(default_factory=list)


class Triplet(BaseModel):
    subject: str
    relation: str
    object: str
    document_id: str
    page: int
    chunk_id: str
    evidence: str
    inferred: bool = False  # quan hệ suy luận chưa xác minh (mặc định không dùng)

    @field_validator("subject", "relation", "object", "evidence")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = " ".join(v.split())
        if not v:
            raise ValueError("trường không được rỗng")
        return v

    @field_validator("page")
    @classmethod
    def _page(cls, v: int) -> int:
        if v < 1:
            raise ValueError("page phải ≥ 1")
        return v
