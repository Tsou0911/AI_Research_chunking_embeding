"""Fixture dùng chung. LƯU Ý: PDF thử nghiệm được sinh tại chỗ (nội dung giả lập cho TEST), MockLLM chỉ dùng trong test."""
import json
import os
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Settings  # noqa: E402
from src.document_manager import DocumentManager  # noqa: E402
from src.embeddings import HashingEmbedder  # noqa: E402
from src.llm_client import LLMClient  # noqa: E402
from src.storage import Paths  # noqa: E402

FONT = next(
    (
        str(path)
        for path in (
            Path(os.environ.get("WINDIR", "C:\\Windows")) / "Fonts" / "arial.ttf",
            Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        )
        if path.is_file()
    ),
    None,
)
if FONT is None:
    raise RuntimeError("Tests require an installed Unicode-capable font (Arial or DejaVu Sans).")

TEXTS = {
    "A": ["Ứng dụng trí tuệ nhân tạo trong giáo dục đại học giúp cá nhân hóa việc học của sinh viên. "
          "Nghiên cứu này nhằm đánh giá tác động của ChatGPT đối với kết quả học tập.",
          "Phương pháp nghiên cứu là khảo sát 300 sinh viên bằng bảng hỏi. Kết quả cho thấy ChatGPT làm tăng "
          "động lực học tập của sinh viên. Hạn chế là mẫu khảo sát chỉ ở một trường đại học."],
    "B": ["Chatbot hỗ trợ giảng viên chấm bài và phản hồi nhanh cho sinh viên. "
          "Giảng viên cần được đào tạo để sử dụng công cụ AI một cách có trách nhiệm.",
          "Nghiên cứu phỏng vấn sâu 20 giảng viên. Kết quả: AI giảm thời gian chấm bài nhưng làm tăng lo ngại về đạo văn."],
}


def make_pdf(path: Path, pages: list[str], blank_all: bool = False) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas

    pdfmetrics.registerFont(TTFont("DJ", FONT))
    c = canvas.Canvas(str(path), pagesize=A4)
    for text in pages:
        if not blank_all:
            c.setFont("DJ", 11)
            y = 800
            words, line = text.split(), ""
            for w in words:
                if len(line) + len(w) > 80:
                    c.drawString(40, y, line); y -= 16; line = ""
                line += w + " "
            c.drawString(40, y, line)
        c.showPage()
    c.save()
    return path.read_bytes()


@pytest.fixture
def paths(tmp_path):
    return Paths(tmp_path / "data")


@pytest.fixture
def settings():
    return Settings(embedding_backend="hash", chunk_size=400, chunk_overlap=50, top_k=3, graph_hops=2, ocr_engine="none")


@pytest.fixture
def embedder():
    return HashingEmbedder()


@pytest.fixture
def pdf_bytes(tmp_path):
    return {k: make_pdf(tmp_path / f"{k}.pdf", v) for k, v in TEXTS.items()}


@pytest.fixture
def manager(paths):
    return DocumentManager(paths)


@pytest.fixture
def corpus(manager, pdf_bytes, embedder, settings):
    """Hai tài liệu đã xử lý."""
    for k in ("A", "B"):
        meta, dup = manager.add_pdf(f"{k}.pdf", pdf_bytes[k])
        assert not dup
        manager.process(meta.document_id, embedder, settings)
    return manager


class ScriptedLLM:
    """Backend giả: sinh JSON/đáp án từ CHÍNH nội dung prompt (để test luồng, không phải để đánh giá chất lượng)."""

    def __init__(self):
        self.calls = []

    def __call__(self, system, user, json_mode, temperature, max_tokens):
        self.calls.append((system, user))
        if "trích xuất thực thể" in system:
            cid = re.search(r"chunk_id=(\S+?)\)", user).group(1)
            text = user.split("):\n", 1)[1]
            sent = text.split(". ")[0].strip().rstrip(".")
            out = {"triplets": [
                {"subject": "ChatGPT", "relation": "tác động đến", "object": "động lực học tập", "evidence": sent},
                {"subject": "Bịa", "relation": "gây ra", "object": "Không có", "evidence": "câu này không có trong văn bản gốc"}]}
            return json.dumps(out, ensure_ascii=False), 100, 50
        if "quản lý ghi chú" in system:
            m = re.search(r"\[chunk_id=(\S+?)\]", user)
            cid = m.group(1)
            after = user[m.end():]  # bỏ phần còn lại của dòng tiêu đề chunk
            body = after.split("\n", 2)[1] if after.count("\n") >= 1 else after
            quote = re.sub(r"\s+", " ", body).strip()[:60]
            out = {"title": "Ghi chú thử", "main_idea": "Ý chính", "research_objective": "Mục tiêu",
                   "methodology": "PP", "findings": "KQ", "limitations": "HC",
                   "evidence": [{"claim": "đúng", "quote": quote, "chunk_id": cid},
                                {"claim": "bịa", "quote": "đoạn trích không hề tồn tại trong tài liệu", "chunk_id": cid}],
                   "tags": ["AI", "giáo dục"]}
            return json.dumps(out, ensure_ascii=False), 200, 100
        if "so sánh các bài báo" in system:
            return json.dumps({"common": ["Cùng bàn về AI (P001, P002)"], "differences": ["Khác đối tượng (P001)"],
                               "next_questions": ["Tác động dài hạn?"]}, ensure_ascii=False), 50, 30
        # trả lời câu hỏi: trích dẫn nguồn đầu tiên trong ngữ cảnh + một nguồn bịa
        cites = re.findall(r"\[(P\d+), trang (\d+)\]", user)
        first = f"[{cites[0][0]}, trang {cites[0][1]}]" if cites else ""
        return f"Câu trả lời thử {first} và nguồn bịa [P999, trang 9].", 300, 40


@pytest.fixture
def mock_backend():
    return ScriptedLLM()


@pytest.fixture
def llm(mock_backend):
    return LLMClient("groq", "gsk_SECRET123", "mock-model", backend=mock_backend, sleep=lambda s: None)
