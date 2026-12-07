"""Quản lý tài liệu: thêm PDF/ảnh (chống trùng SHA-256), xử lý (OCR nếu cần + chunk + embedding + cache),
sửa metadata, xóa kèm dữ liệu phát sinh."""
from __future__ import annotations

import re
from statistics import mean
from typing import Callable, Optional

import numpy as np

from .chunking import chunk_pages
from .config import Settings
from .embeddings import Embedder
from .ingestion import extract_pdf_info, images_to_pdf, load_pdf, normalize_text, sha256_bytes
from .models import DocumentMeta
from .ocr import LOW_CONFIDENCE, make_engine, ocr_pdf_pages
from .storage import NoteStore, Paths, TripletStore, read_json, write_json
from .vector_store import VectorStore, make_index_key

Progress = Optional[Callable[[float, str], None]]


def _natural(name: str):
    return [int(t) if t.isdigit() else t.casefold() for t in re.split(r"(\d+)", name)]


class DocumentManager:
    def __init__(self, paths: Paths):
        self.paths = paths
        self.registry = paths.documents / "registry.json"
        self.store = VectorStore(paths)
        self.ocr_factory = make_engine  # có thể thay trong test

    # ---- registry ----
    def _load(self) -> dict:
        return read_json(self.registry, {"next": 1, "documents": []})

    def _save(self, data: dict) -> None:
        write_json(self.registry, data)

    def list(self) -> list[DocumentMeta]:
        return [DocumentMeta.model_validate(d) for d in self._load()["documents"]]

    def get(self, doc_id: str) -> DocumentMeta | None:
        return next((d for d in self.list() if d.document_id == doc_id), None)

    def pdf_path(self, doc_id: str):
        return self.paths.documents / f"{doc_id}.pdf"

    def _put(self, meta: DocumentMeta) -> None:
        data = self._load()
        data["documents"] = [d for d in data["documents"] if d["document_id"] != meta.document_id]
        data["documents"].append(meta.model_dump())
        data["documents"].sort(key=lambda d: d["document_id"])
        self._save(data)

    # ---- thêm / trùng lặp ----
    def find_duplicate(self, file_hash: str) -> DocumentMeta | None:
        return next((d for d in self.list() if d.file_hash == file_hash), None)

    def _register(self, filename: str, pdf_bytes: bytes, file_hash: str, source_type: str) -> tuple[DocumentMeta, bool]:
        dup = self.find_duplicate(file_hash)
        if dup:
            return dup, True
        reg = self._load()
        doc_id = f"P{reg['next']:03d}"
        reg["next"] += 1
        self._save(reg)
        path = self.pdf_path(doc_id)
        path.write_bytes(pdf_bytes)
        meta = DocumentMeta(document_id=doc_id, filename=filename, file_hash=file_hash, source_type=source_type)
        try:
            info = extract_pdf_info(path)
            meta.page_count = info.page_count
            if source_type == "pdf":  # ảnh → PDF do chính hệ thống tạo, không có metadata thật
                meta.title, meta.authors, meta.doi = info.title, info.authors, info.doi
        except Exception as exc:  # PDF hỏng/mã hóa
            meta.ingestion_status = "error"
            meta.error = f"Không đọc được PDF: {exc}"
        self._put(meta)
        return meta, False

    def add_pdf(self, filename: str, data: bytes) -> tuple[DocumentMeta, bool]:
        """Trả (meta, is_duplicate). Nếu trùng SHA-256 thì không lưu thêm, trả về tài liệu đã có."""
        return self._register(filename, data, sha256_bytes(data), "pdf")

    def add_images(self, files: list[tuple[str, bytes]], merge: bool = False, dpi: int = 200
                   ) -> list[tuple[DocumentMeta, bool]]:
        """Thêm ảnh (png/jpg/tif/webp/bmp). merge=True: gộp tất cả thành MỘT tài liệu, mỗi ảnh = 1 trang theo thứ tự tên tệp
        (tự nhiên: p2 trước p10). merge=False: mỗi ảnh một tài liệu. Ảnh trùng SHA-256 bị chặn."""
        ordered = sorted(files, key=lambda f: _natural(f[0]))
        groups = [ordered] if merge else [[f] for f in ordered]
        out = []
        for g in groups:
            hashes = [sha256_bytes(b) for _, b in g]
            h = hashes[0] if len(g) == 1 else sha256_bytes("|".join(hashes).encode())
            dup = self.find_duplicate(h)
            if dup:
                out.append((dup, True))
                continue
            stem = g[0][0].rsplit(".", 1)[0]
            name = g[0][0] if len(g) == 1 else f"{stem}_gop_{len(g)}_anh"
            out.append(self._register(name, images_to_pdf([b for _, b in g], dpi), h, "image"))
        return out

    # ---- index ----
    def expected_key(self, meta: DocumentMeta, s: Settings) -> str:
        """Khóa cache index. Chỉ tài liệu cần/đã dùng OCR mới phụ thuộc cấu hình OCR (đổi OCR không làm hỏng index tài liệu có chữ)."""
        uses_ocr = bool(meta.ocr_pages) or (s.ocr_enabled and (bool(meta.empty_pages) or meta.ingestion_status == "needs_ocr"))
        backend = s.embedding_backend + (f"|ocr:{s.ocr_engine}:{s.ocr_lang}:{s.ocr_dpi}" if uses_ocr else "")
        return make_index_key(meta.file_hash, s.chunk_size, s.chunk_overlap, s.chunk_strategy, s.embedding_model, backend)

    def index_state(self, meta: DocumentMeta, s: Settings) -> str:
        """'current' | 'stale' (cấu hình đổi, cần xử lý lại) | 'none' (chưa có index)."""
        if meta.ingestion_status != "processed" or not meta.index_key:
            return "none"
        return "current" if self.store.is_valid(meta.document_id, self.expected_key(meta, s)) else "stale"

    def expected_keys(self, s: Settings) -> dict[str, str]:
        return {d.document_id: self.expected_key(d, s) for d in self.list()}

    def process(self, doc_id: str, embedder: Embedder, s: Settings, progress: Progress = None,
                force: bool = False) -> DocumentMeta:
        meta = self.get(doc_id)
        if meta is None:
            raise KeyError(doc_id)
        if not force and meta.ingestion_status == "processed" and self.store.is_valid(doc_id, self.expected_key(meta, s)):
            if progress:
                progress(1.0, f"{doc_id}: dùng lại index đã lưu (cache)")
            return meta
        try:
            if progress:
                progress(0.03, f"{doc_id}: đọc PDF")
            pages = load_pdf(self.pdf_path(doc_id), doc_id)
            meta.page_count = len(pages)
            meta.empty_pages = [p.page for p in pages if p.empty]
            meta.ocr_pages, meta.ocr_confidence = [], None
            ocr_note = ""
            if meta.empty_pages and s.ocr_enabled:
                engine, why = self.ocr_factory(s)
                if engine is None:
                    ocr_note = why
                else:
                    results, failed = ocr_pdf_pages(
                        self.pdf_path(doc_id), meta.empty_pages, engine, s.ocr_dpi,
                        progress=(lambda f, m: progress(0.05 + 0.4 * f, f"{doc_id}: {m}")) if progress else None)
                    for pg in pages:
                        if pg.page in results:
                            text = normalize_text(results[pg.page][0])
                            if text:
                                pg.text, pg.empty, pg.ocr, pg.ocr_conf = text, False, True, results[pg.page][1]
                    meta.ocr_pages = [p.page for p in pages if p.ocr]
                    confs = [p.ocr_conf for p in pages if p.ocr and p.ocr_conf is not None]
                    meta.ocr_confidence = round(mean(confs), 1) if confs else None
                    meta.empty_pages = [p.page for p in pages if p.empty]
                    if failed:
                        ocr_note = f"OCR lỗi ở trang {sorted(failed)}: {next(iter(failed.values()))}"
                    elif not meta.ocr_pages:
                        ocr_note = "OCR không đọc được chữ nào (ảnh quá mờ, quá nhỏ hoặc sai ngôn ngữ OCR)."
            if not pages or all(p.empty for p in pages):
                meta.ingestion_status = "needs_ocr"
                meta.error = ocr_note or ("Tài liệu không có lớp văn bản (bản scan/ảnh). Bật OCR ở Sidebar (mục OCR) "
                                          "để đọc chữ từ ảnh.")
                meta.index_key, meta.chunk_count = "", 0
                self.store.delete(doc_id)
                self._put(meta)
                return meta
            chunks = chunk_pages(pages, s.chunk_size, s.chunk_overlap, s.chunk_strategy)
            if not chunks:
                raise ValueError("Không tạo được chunk nào")
            vectors = []
            batch = 32
            for i in range(0, len(chunks), batch):
                part = chunks[i:i + batch]
                vectors.append(embedder.embed_documents([c.text for c in part]))
                if progress:
                    progress(0.5 + 0.45 * min(1.0, (i + len(part)) / len(chunks)),
                             f"{doc_id}: embedding {min(i + batch, len(chunks))}/{len(chunks)} chunk")
            meta.ingestion_status = "processed"
            key = self.expected_key(meta, s)  # tính SAU OCR để phản ánh đúng trạng thái OCR
            self.store.save(doc_id, chunks, np.vstack(vectors), key)
            meta.index_key, meta.chunk_count = key, len(chunks)
            notes = []
            if meta.empty_pages:
                notes.append(f"Trang không có văn bản{' (OCR không đọc được)' if s.ocr_enabled else ' (bật OCR để đọc)'}: {meta.empty_pages}")
            if ocr_note:
                notes.append(ocr_note)
            if meta.ocr_confidence is not None and meta.ocr_confidence < LOW_CONFIDENCE:
                notes.append(f"Độ tin cậy OCR thấp ({meta.ocr_confidence}%) — hãy kiểm tra lại văn bản và các bằng chứng trước khi dùng.")
            meta.error = " ".join(notes)
        except Exception as exc:
            meta.ingestion_status, meta.error = "error", str(exc)
        self._put(meta)
        if progress:
            progress(1.0, f"{doc_id}: xong ({meta.ingestion_status})")
        return meta

    # ---- metadata ----
    def update_meta(self, doc_id: str, **fields) -> DocumentMeta:
        meta = self.get(doc_id)
        if meta is None:
            raise KeyError(doc_id)
        allowed = {"title", "authors", "year", "source", "doi", "tags"}
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"Không được sửa trường: {sorted(bad)}")
        meta = DocumentMeta.model_validate({**meta.model_dump(), **fields})
        self._put(meta)
        return meta

    def all_tags(self) -> list[str]:
        return sorted({t for d in self.list() for t in d.tags})

    def search(self, query: str = "", tags: list[str] | None = None) -> list[DocumentMeta]:
        q = query.strip().casefold()
        out = []
        for d in self.list():
            hay = " ".join([d.document_id, d.filename, d.title, " ".join(d.authors), d.source, d.doi,
                            " ".join(d.tags), str(d.year or "")]).casefold()
            if q and q not in hay:
                continue
            if tags and not set(tags) & set(d.tags):
                continue
            out.append(d)
        return out

    # ---- xóa ----
    def delete(self, doc_id: str) -> dict:
        """Xóa tài liệu + chunk + embedding + triplet; gỡ bằng chứng khỏi ghi chú (ghi chú chỉ thuộc tài liệu này bị xóa)."""
        report = {"notes_deleted": 0, "notes_edited": 0, "triplets_removed": 0}
        data = self._load()
        data["documents"] = [d for d in data["documents"] if d["document_id"] != doc_id]
        self._save(data)
        self.store.delete(doc_id)
        pdf = self.pdf_path(doc_id)
        if pdf.exists():
            pdf.unlink()
        ns = NoteStore(self.paths)
        for n in ns.all():
            if doc_id not in n.source_references and not any(e.document_id == doc_id for e in n.evidence):
                continue
            remaining = [d for d in n.source_references if d != doc_id]
            if not remaining:
                ns.delete(n.note_id)
                report["notes_deleted"] += 1
            else:
                n.source_references = remaining
                n.evidence = [e for e in n.evidence if e.document_id != doc_id]
                ns.upsert(n)
                report["notes_edited"] += 1
        report["triplets_removed"] = TripletStore(self.paths).remove_document(doc_id)
        return report
