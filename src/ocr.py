"""OCR cho PDF scan và ảnh (Tesseract local). Trang PDF được render bằng pypdfium2 rồi OCR từng trang,
giữ nguyên số trang vật lý để citation vẫn đúng. Ảnh tải lên được đóng gói thành PDF (mỗi ảnh = 1 trang)."""
from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Callable, Optional, Protocol

WINDOWS_DEFAULT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
INSTALL_HINT = ("Cách cài Tesseract: Windows → `winget install UB-Mannheim.TesseractOCR` (hoặc installer UB-Mannheim, "
                "tick gói ngôn ngữ Vietnamese); Linux → `sudo apt install tesseract-ocr tesseract-ocr-vie`; "
                "macOS → `brew install tesseract tesseract-lang`. Nếu không nằm trong PATH, nhập đường dẫn tesseract.exe "
                "ở Sidebar hoặc đặt TESSERACT_CMD trong .env.")
LOW_CONFIDENCE = 60.0


class OcrError(Exception):
    pass


@dataclass
class OcrStatus:
    available: bool
    message: str
    version: str = ""
    languages: list[str] = field(default_factory=list)
    missing_langs: list[str] = field(default_factory=list)


class OcrEngine(Protocol):
    name: str

    def ocr_image(self, image) -> tuple[str, Optional[float]]: ...


def find_tesseract(cmd: str = "") -> str | None:
    if cmd and Path(cmd).exists():
        return cmd
    if getattr(sys, "frozen", False):
        bundle_dir = getattr(sys, "_MEIPASS", None)
        if bundle_dir:
            bundled = Path(bundle_dir) / "tesseract" / "tesseract.exe"
            if bundled.is_file():
                os.environ["TESSDATA_PREFIX"] = str(bundled.parent / "tessdata")
                return str(bundled)
    found = shutil.which("tesseract")
    if found:
        return found
    if sys.platform.startswith("win") and Path(WINDOWS_DEFAULT).exists():
        return WINDOWS_DEFAULT
    return None


def detect(lang: str, cmd: str = "") -> OcrStatus:
    """Kiểm tra Tesseract + gói ngôn ngữ đã cài chưa (không ném lỗi)."""
    try:
        import pytesseract
    except ImportError:
        return OcrStatus(False, "Chưa cài pytesseract: `pip install -r requirements.txt`.")
    path = find_tesseract(cmd)
    if not path:
        return OcrStatus(False, "Không tìm thấy Tesseract. " + INSTALL_HINT)
    pytesseract.pytesseract.tesseract_cmd = path
    try:
        version = str(pytesseract.get_tesseract_version())
        langs = list(pytesseract.get_languages(config=""))
    except Exception as exc:  # noqa: BLE001
        return OcrStatus(False, f"Tesseract không chạy được: {exc}")
    missing = [x for x in lang.split("+") if x and x not in langs]
    if missing:
        return OcrStatus(False, f"Thiếu dữ liệu ngôn ngữ OCR: {', '.join(missing)}. Đã có: {', '.join(langs)}. " + INSTALL_HINT,
                         version, langs, missing)
    return OcrStatus(True, f"Tesseract {version} · ngôn ngữ: {lang}", version, langs, [])


def rebuild_text(data: dict) -> tuple[str, Optional[float]]:
    """Dựng văn bản từ kết quả image_to_data: từ → dòng → đoạn (giữ ranh giới đoạn), kèm độ tin cậy trung bình (0–100)."""
    paras: dict[tuple, dict[tuple, list[str]]] = {}
    confs: list[float] = []
    for i, raw in enumerate(data.get("text", [])):
        word = (raw or "").strip()
        try:
            conf = float(data["conf"][i])
        except (KeyError, ValueError, TypeError, IndexError):
            conf = -1.0
        if not word or conf < 0:
            continue
        confs.append(conf)
        p = (data["block_num"][i], data["par_num"][i])
        paras.setdefault(p, {}).setdefault((data["line_num"][i],), []).append(word)
    text = "\n\n".join("\n".join(" ".join(ws) for ws in lines.values()) for lines in paras.values())
    return text, (round(mean(confs), 1) if confs else None)


class TesseractEngine:
    name = "tesseract"

    def __init__(self, lang: str = "vie+eng", cmd: str = ""):
        import pytesseract
        path = find_tesseract(cmd)
        if not path:
            raise OcrError("Không tìm thấy Tesseract")
        pytesseract.pytesseract.tesseract_cmd = path
        self._pt, self.lang = pytesseract, lang

    def ocr_image(self, image) -> tuple[str, Optional[float]]:
        data = self._pt.image_to_data(image, lang=self.lang, output_type=self._pt.Output.DICT, config="--psm 3")
        return rebuild_text(data)


def make_engine(settings) -> tuple[Optional[OcrEngine], str]:
    """(engine, '') nếu dùng được; (None, lý do) nếu OCR tắt/không khả dụng."""
    if getattr(settings, "ocr_engine", "none") != "tesseract":
        return None, "OCR đang tắt."
    st = detect(settings.ocr_lang, settings.tesseract_cmd)
    if not st.available:
        return None, st.message
    return TesseractEngine(settings.ocr_lang, settings.tesseract_cmd), ""


def render_pdf_pages(path: Path, pages: list[int], dpi: int):
    """Sinh (số trang, ảnh PIL) cho các trang PDF (đánh số từ 1)."""
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(str(path))
    try:
        for p in pages:
            yield p, pdf[p - 1].render(scale=dpi / 72).to_pil().convert("RGB")
    finally:
        pdf.close()


def ocr_pdf_pages(path: Path, pages: list[int], engine: OcrEngine, dpi: int,
                  progress: Optional[Callable[[float, str], None]] = None
                  ) -> tuple[dict[int, tuple[str, Optional[float]]], dict[int, str]]:
    """Trả (kết quả theo trang, lỗi theo trang). Lỗi một trang không làm hỏng các trang còn lại."""
    results: dict[int, tuple[str, Optional[float]]] = {}
    errors: dict[int, str] = {}
    for i, (p, img) in enumerate(render_pdf_pages(path, pages, dpi), start=1):
        try:
            results[p] = engine.ocr_image(img)
        except Exception as exc:  # noqa: BLE001
            errors[p] = str(exc)[:200]
        if progress:
            progress(i / len(pages), f"OCR trang {p} ({i}/{len(pages)})")
    return results, errors
