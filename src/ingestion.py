"""PDF → trang văn bản (giữ số trang vật lý). Tái sử dụng logic Day06 (load_pdf, normalize_text)
và bổ sung SHA-256, metadata từ PDF, phát hiện trang trống. Không bịa tác giả/năm/DOI."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from io import BytesIO
from typing import Optional
from pathlib import Path

# Giá trị giữ chỗ do công cụ tạo PDF tự điền — không phải thông tin thật của bài báo
PLACEHOLDERS = {"", "anonymous", "untitled", "unknown", "none", "n/a", "author", "title", "unspecified"}

DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]+)", re.IGNORECASE)


@dataclass
class DocumentPage:
    document_id: str
    page: int  # trang PDF vật lý, bắt đầu từ 1
    text: str
    empty: bool = False
    ocr: bool = False  # văn bản do OCR tạo ra (không phải lớp văn bản gốc của PDF)
    ocr_conf: Optional[float] = None  # độ tin cậy OCR trung bình 0–100


@dataclass
class PdfInfo:
    page_count: int = 0
    title: str = ""
    authors: list[str] = field(default_factory=list)
    doi: str = ""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_text(text: str) -> str:
    """Giữ ranh giới đoạn văn (dòng trống), nối các dòng trong cùng đoạn; giữ nguyên dấu tiếng Việt (NFC/NFKC)."""
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    paragraphs: list[str] = []
    lines: list[str] = []
    for raw in text.split("\n"):
        line = " ".join(raw.split())
        if line:
            lines.append(line)
        elif lines:
            paragraphs.append(" ".join(lines))
            lines = []
    if lines:
        paragraphs.append(" ".join(lines))
    return "\n\n".join(paragraphs).strip()


def load_pdf(path: Path, document_id: str) -> list[DocumentPage]:
    """Đọc mọi trang; trang không có lớp văn bản vẫn được trả về với empty=True."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for i, pg in enumerate(reader.pages, start=1):
        try:
            raw = pg.extract_text() or ""
        except Exception:  # trang hỏng không được làm sập cả tài liệu
            raw = ""
        text = normalize_text(raw)
        pages.append(DocumentPage(document_id, i, text, empty=not text))
    return pages


def extract_pdf_info(path: Path) -> PdfInfo:
    """Chỉ lấy thông tin có thật trong PDF (metadata nhúng / DOI xuất hiện ở trang đầu). Không suy đoán."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    info = PdfInfo(page_count=len(reader.pages))
    meta = reader.metadata
    if meta:
        title = " ".join((meta.title or "").split())
        info.title = "" if title.casefold() in PLACEHOLDERS else title
        author = " ".join((meta.author or "").split())
        if author.casefold() not in PLACEHOLDERS:
            info.authors = [a.strip() for a in re.split(r"[;,]|\band\b|\bvà\b", author) if a.strip()]
    try:
        first = reader.pages[0].extract_text() or ""
    except Exception:
        first = ""
    m = DOI_RE.search(first)
    if m:
        info.doi = m.group(1).rstrip(".,;)")
    return info


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp")


def images_to_pdf(images: list[bytes], dpi: int = 200) -> bytes:
    """Gộp ảnh (mỗi ảnh/khung = 1 trang) thành PDF không có lớp văn bản. Xoay theo EXIF, nền trong suốt → trắng.
    Lưu với resolution=dpi nên render lại ở đúng dpi đó sẽ giữ nguyên số điểm ảnh gốc."""
    from PIL import Image, ImageOps, ImageSequence

    pages = []
    for raw in images:
        try:
            im = Image.open(BytesIO(raw))
            frames = [f.copy() for f in ImageSequence.Iterator(im)]
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Không đọc được ảnh: {exc}") from None
        for f in frames:
            f = ImageOps.exif_transpose(f)
            if f.mode in ("RGBA", "LA", "P"):
                f = f.convert("RGBA")
                bg = Image.new("RGB", f.size, "white")
                bg.paste(f, mask=f.split()[-1])
                f = bg
            pages.append(f.convert("RGB"))
    if not pages:
        raise ValueError("Không có ảnh nào")
    buf = BytesIO()
    pages[0].save(buf, "PDF", save_all=True, append_images=pages[1:], resolution=float(dpi))
    return buf.getvalue()
