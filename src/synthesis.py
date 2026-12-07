"""Synthesis Matrix dựng TỰ ĐỘNG từ ghi chú (không gọi LLM) + so sánh/đề xuất câu hỏi bằng LLM (tùy chọn)."""
from __future__ import annotations

import io
import json

import pandas as pd
from pydantic import BaseModel, Field

from .citations import format_citation
from .llm_client import LLMClient
from .models import DocumentMeta, Note
from .prompts import render

COLUMNS = ["Mã", "Tên tài liệu", "Mục tiêu nghiên cứu", "Phương pháp", "Kết quả / luận điểm chính",
           "Hạn chế (tác giả nêu)", "Chủ đề liên quan", "Nguồn bằng chứng", "Bằng chứng chưa xác minh"]


class SynthesisResult(BaseModel):
    common: list[str] = Field(default_factory=list)
    differences: list[str] = Field(default_factory=list)
    next_questions: list[str] = Field(default_factory=list)


def build_matrix(notes: list[Note], metas: list[DocumentMeta]) -> pd.DataFrame:
    by_id = {m.document_id: m for m in metas}
    rows = []
    for n in notes:
        if n.kind != "document" or n.review_status == "rejected" or len(n.source_references) != 1:
            continue
        d = n.source_references[0]
        cites = sorted({format_citation(e.document_id, e.page) for e in n.evidence if e.verified})
        rows.append({"Mã": d, "Tên tài liệu": by_id[d].display_title if d in by_id else d,
                     "Mục tiêu nghiên cứu": n.research_objective, "Phương pháp": n.methodology,
                     "Kết quả / luận điểm chính": n.findings, "Hạn chế (tác giả nêu)": n.limitations,
                     "Chủ đề liên quan": ", ".join(n.tags), "Nguồn bằng chứng": " ".join(cites) or "—",
                     "Bằng chứng chưa xác minh": n.unverified_count})
    return pd.DataFrame(rows, columns=COLUMNS)


def matrix_to_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")  # BOM để Excel đọc đúng tiếng Việt


def matrix_to_markdown(df: pd.DataFrame) -> str:
    esc = lambda v: str(v).replace("|", "\\|").replace("\n", " ")
    out = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    out += ["| " + " | ".join(esc(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out) + "\n"


def compare(df: pd.DataFrame, llm: LLMClient) -> tuple[SynthesisResult, dict]:
    if df["Mã"].nunique() < 2:
        raise ValueError("Cần ít nhất 2 tài liệu có ghi chú để so sánh.")
    table = json.dumps(df.drop(columns=["Bằng chứng chưa xác minh"]).to_dict("records"), ensure_ascii=False)
    system, user = render("synthesis", table=table)
    res, resp = llm.complete_json(system, user, SynthesisResult, max_tokens=1800)
    known = set(df["Mã"])
    # loại mã tài liệu không có trong bảng khỏi cảnh báo: chỉ cảnh báo, không sửa nội dung
    import re
    mentioned = set(re.findall(r"P\d{3,}", " ".join(res.common + res.differences + res.next_questions)))
    meta = {"model": resp.model, "unknown_doc_ids": sorted(mentioned - known),
            "input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens}
    return res, meta
