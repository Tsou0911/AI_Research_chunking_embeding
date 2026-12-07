"""Chia chunk theo đoạn văn hoặc cửa sổ cố định (đơn vị KÝ TỰ), có overlap, giữ trang nguồn.
Dựa trên starter/src/chunking.py của Day06; chunk_id theo tài liệu: P001_C001."""
from __future__ import annotations

from .ingestion import DocumentPage
from .models import Chunk


def split_at_words(text: str, size: int, overlap: int = 0) -> list[str]:
    text = text.strip()
    if not text:
        return []
    out: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + max(1, size // 2), end)
            if boundary > start:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        if end >= len(text):
            break
        nxt = max(start + 1, end - overlap)
        if nxt > start:
            space = text.find(" ", nxt, min(nxt + 80, end))
            if space != -1:
                nxt = space + 1
        start = nxt
    return out


def _paragraph_pieces(text: str, size: int, overlap: int) -> list[str]:
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    pieces: list[str] = []
    for p in paras:
        pieces.extend([p] if len(p) <= size else split_at_words(p, size, overlap))
    packed: list[str] = []
    cur = ""
    for piece in pieces:
        cand = f"{cur}\n\n{piece}" if cur else piece
        if len(cand) <= size:
            cur = cand
        else:
            if cur:
                packed.append(cur)
            cur = piece
    if cur:
        packed.append(cur)
    return packed


def chunk_pages(pages: list[DocumentPage], size: int = 1200, overlap: int = 150,
                strategy: str = "paragraph") -> list[Chunk]:
    """Chunk không vượt qua ranh giới trang để mỗi chunk có đúng một số trang nguồn."""
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Cần size > 0 và 0 <= overlap < size")
    if strategy not in ("paragraph", "fixed"):
        raise ValueError("strategy phải là 'paragraph' hoặc 'fixed'")
    chunks: list[Chunk] = []
    n = 0
    for pg in pages:
        if not pg.text:
            continue
        texts = (_paragraph_pieces(pg.text, size, overlap) if strategy == "paragraph"
                 else split_at_words(pg.text.replace("\n\n", " "), size, overlap))
        for t in texts:
            n += 1
            meta = {"chars": len(t), "strategy": strategy}
            if pg.ocr:
                meta.update({"ocr": True, "ocr_confidence": pg.ocr_conf})
            chunks.append(Chunk(chunk_id=f"{pg.document_id}_C{n:03d}", document_id=pg.document_id,
                                page=pg.page, text=t, metadata=meta))
    return chunks
