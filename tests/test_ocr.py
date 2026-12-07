"""OCR: logic dựng văn bản, render trang, ảnh→PDF, tích hợp pipeline (engine giả, tất định) và 1 test Tesseract THẬT."""
import difflib
import io
import os
import unicodedata

import pytest
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader, PdfWriter

from src.chunking import chunk_pages
from src.config import Settings
from src.ingestion import DocumentPage, images_to_pdf
from src import ocr
from src.ocr import detect, ocr_pdf_pages, rebuild_text, render_pdf_pages
from tests.conftest import FONT, TEXTS, make_pdf


class FakeEngine:
    name = "fake"

    def __init__(self, texts=None, conf=88.0, fail_first=False):
        self.texts, self.conf, self.fail_first, self.sizes = texts or ["Nội dung OCR giả lập của trang này đủ dài để tạo chunk."], conf, fail_first, []

    def ocr_image(self, image):
        self.sizes.append(image.size)
        if self.fail_first and len(self.sizes) == 1:
            raise RuntimeError("lỗi giả lập")
        return self.texts[(len(self.sizes) - 1) % len(self.texts)], self.conf


def png(size=(800, 600), color="white", mode="RGB") -> bytes:
    b = io.BytesIO()
    Image.new(mode, size, color).save(b, "PNG")
    return b.getvalue()


@pytest.fixture
def ocr_settings(settings):
    return Settings(**{**settings.__dict__, "ocr_engine": "tesseract"})


def use_engine(manager, engine):
    manager.ocr_factory = lambda s: (engine, "")


# ---------- đơn vị ----------
def test_rebuild_text_groups_paragraphs_and_confidence():
    data = {"text": ["Xin", "chào", "", "thế", "giới", "x"], "conf": ["90", "80", "-1", "70", "60", "-1"],
            "block_num": [1, 1, 1, 1, 1, 2], "par_num": [1, 1, 1, 2, 2, 1], "line_num": [1, 1, 1, 1, 1, 1]}
    text, conf = rebuild_text(data)
    assert text == "Xin chào\n\nthế giới" and conf == 75.0
    assert rebuild_text({"text": [], "conf": []}) == ("", None)


def test_render_pdf_pages_size(tmp_path):
    p = tmp_path / "b.pdf"
    make_pdf(p, ["a", "b", "c"], blank_all=True)
    got = list(render_pdf_pages(p, [1, 3], 100))
    assert [n for n, _ in got] == [1, 3] and abs(got[0][1].size[0] - 595 * 100 / 72) <= 2


def test_images_to_pdf_preserves_pixels_and_handles_alpha(tmp_path):
    pdf = tmp_path / "i.pdf"
    pdf.write_bytes(images_to_pdf([png((800, 600)), png((400, 300), (255, 0, 0, 0), "RGBA")], dpi=200))
    assert len(PdfReader(str(pdf)).pages) == 2
    (_, a), (_, b) = list(render_pdf_pages(pdf, [1, 2], 200))
    assert max(abs(a.size[0] - 800), abs(a.size[1] - 600)) <= 1 and max(abs(b.size[0] - 400), abs(b.size[1] - 300)) <= 1
    assert b.getpixel((10, 10)) == (255, 255, 255)  # nền trong suốt → trắng, không phải đen
    with pytest.raises(ValueError):
        images_to_pdf([b"khong phai anh"])


def test_ocr_pdf_pages_isolates_page_errors(tmp_path):
    p = tmp_path / "b.pdf"
    make_pdf(p, ["a", "b"], blank_all=True)
    res, err = ocr_pdf_pages(p, [1, 2], FakeEngine(fail_first=True), 100)
    assert list(res) == [2] and list(err) == [1]


def test_chunk_metadata_marks_ocr():
    ch = chunk_pages([DocumentPage("P001", 3, "Văn bản OCR " * 10, ocr=True, ocr_conf=77.0),
                      DocumentPage("P001", 4, "Văn bản gốc " * 10)], 200, 20)
    assert ch[0].page == 3 and ch[0].metadata["ocr"] is True and ch[0].metadata["ocr_confidence"] == 77.0
    assert "ocr" not in ch[-1].metadata


# ---------- tích hợp pipeline ----------
def test_scanned_pdf_ocr_pipeline(manager, embedder, ocr_settings, tmp_path):
    meta, _ = manager.add_pdf("scan.pdf", make_pdf(tmp_path / "s.pdf", ["x", "y"], blank_all=True))
    eng = FakeEngine(["Trang một nói về trí tuệ nhân tạo trong giáo dục đại học.", "Trang hai nói về chatbot hỗ trợ giảng viên."])
    use_engine(manager, eng)
    out = manager.process(meta.document_id, embedder, ocr_settings)
    assert out.ingestion_status == "processed" and out.ocr_pages == [1, 2] and out.ocr_confidence == 88.0 and not out.empty_pages
    chunks = manager.store.chunks("P001")
    assert [c.page for c in chunks] == [1, 2] and all(c.metadata["ocr"] for c in chunks)  # số trang vật lý được giữ
    hits, _ = manager.store.search(embedder.embed_query("chatbot hỗ trợ giảng viên"), ["P001"], 1,
                                   manager.expected_keys(ocr_settings))
    assert hits[0][0].page == 2


def test_needs_ocr_when_disabled_or_unavailable(manager, embedder, ocr_settings, settings, tmp_path):
    meta, _ = manager.add_pdf("scan.pdf", make_pdf(tmp_path / "s.pdf", ["x"], blank_all=True))
    off = manager.process(meta.document_id, embedder, settings)  # ocr_engine=none
    assert off.ingestion_status == "needs_ocr" and "Bật OCR" in off.error
    manager.ocr_factory = lambda s: (None, "Không tìm thấy Tesseract. Cách cài…")
    unavailable = manager.process(meta.document_id, embedder, ocr_settings)
    assert unavailable.ingestion_status == "needs_ocr" and "Không tìm thấy Tesseract" in unavailable.error
    use_engine(manager, FakeEngine([""]))  # OCR chạy nhưng không đọc được gì
    assert "không đọc được chữ nào" in manager.process(meta.document_id, embedder, ocr_settings).error
    use_engine(manager, FakeEngine())  # cài xong OCR → xử lý lại được
    assert manager.process(meta.document_id, embedder, ocr_settings).ingestion_status == "processed"


def _mixed_pdf(tmp_path) -> bytes:
    text_pdf = make_pdf(tmp_path / "t.pdf", [TEXTS["A"][0]])
    img_pdf = tmp_path / "i.pdf"
    img_pdf.write_bytes(images_to_pdf([png((600, 800))]))
    w = PdfWriter()
    w.append(PdfReader(str(tmp_path / "t.pdf")))
    w.append(PdfReader(str(img_pdf)))
    out = tmp_path / "mixed.pdf"
    with open(out, "wb") as f:
        w.write(f)
    return out.read_bytes()


def test_mixed_pdf_only_blank_pages_are_ocred(manager, embedder, ocr_settings, tmp_path):
    meta, _ = manager.add_pdf("mixed.pdf", _mixed_pdf(tmp_path))
    eng = FakeEngine(["Trang hai là ảnh scan được OCR đọc ra thành chữ."])
    use_engine(manager, eng)
    out = manager.process(meta.document_id, embedder, ocr_settings)
    assert out.ocr_pages == [2] and len(eng.sizes) == 1  # chỉ OCR trang 2
    by_page = {c.page: c for c in manager.store.chunks("P001")}
    assert "ocr" not in by_page[1].metadata and by_page[2].metadata["ocr"] and "trí tuệ nhân tạo" in by_page[1].text


def test_ocr_settings_and_index_staleness(manager, embedder, settings, ocr_settings, tmp_path):
    mixed, _ = manager.add_pdf("mixed.pdf", _mixed_pdf(tmp_path))
    plain, _ = manager.add_pdf("plain.pdf", make_pdf(tmp_path / "p.pdf", TEXTS["B"]))
    manager.process(mixed.document_id, embedder, settings)  # OCR tắt: trang 2 bị bỏ trống
    manager.process(plain.document_id, embedder, settings)
    m = manager.get(mixed.document_id)
    assert m.ingestion_status == "processed" and m.empty_pages == [2] and "bật OCR" in m.error
    assert manager.index_state(m, settings) == "current"
    # Bật OCR → tài liệu thiếu trang phải xử lý lại; tài liệu có chữ đầy đủ KHÔNG bị ảnh hưởng
    assert manager.index_state(m, ocr_settings) == "stale"
    assert manager.index_state(manager.get(plain.document_id), ocr_settings) == "current"
    use_engine(manager, FakeEngine())
    manager.process(mixed.document_id, embedder, ocr_settings)
    m = manager.get(mixed.document_id)
    assert m.ocr_pages == [2] and manager.index_state(m, ocr_settings) == "current"
    # Đổi ngôn ngữ OCR → index của tài liệu đã OCR lỗi thời; tài liệu thường vẫn hợp lệ
    other = Settings(**{**ocr_settings.__dict__, "ocr_lang": "eng"})
    assert manager.index_state(m, other) == "stale"
    assert manager.index_state(manager.get(plain.document_id), other) == "current"


def test_low_confidence_and_page_failure_warnings(manager, embedder, ocr_settings, tmp_path):
    meta, _ = manager.add_pdf("scan.pdf", make_pdf(tmp_path / "s.pdf", ["x", "y"], blank_all=True))
    use_engine(manager, FakeEngine(conf=41.0, fail_first=True))
    out = manager.process(meta.document_id, embedder, ocr_settings)
    assert out.ingestion_status == "processed" and out.ocr_pages == [2] and out.empty_pages == [1]
    assert "Độ tin cậy OCR thấp" in out.error and "OCR lỗi ở trang [1]" in out.error


def test_add_images_merge_order_dedupe_and_split(manager, embedder, ocr_settings):
    files = [("p10.png", png((300, 400))), ("p2.png", png((200, 400))), ("p1.png", png((100, 400)))]
    (meta, dup), = manager.add_images(files, merge=True)
    assert not dup and meta.page_count == 3 and meta.source_type == "image" and meta.title == ""
    eng = FakeEngine()
    use_engine(manager, eng)
    manager.process(meta.document_id, embedder, ocr_settings)
    assert [w for w, _ in eng.sizes] == [100, 200, 300]  # thứ tự tự nhiên p1, p2, p10
    assert manager.add_images(files, merge=True)[0][1] is True  # cùng bộ ảnh → trùng
    # chế độ không gộp: mỗi ảnh một tài liệu; cùng một ảnh thêm lần hai → trùng
    one = [("a.png", png((50, 50)))]
    assert manager.add_images(one, merge=False)[0][1] is False and manager.add_images(one, merge=False)[0][1] is True
    # ảnh đứng riêng khác hash với tài liệu gộp 3 ảnh → không bị coi là trùng
    assert manager.add_images([("p1.png", png((100, 400)))], merge=False)[0][1] is False


def test_settings_ocr_env(monkeypatch):
    monkeypatch.setenv("OCR_ENGINE", "none")
    monkeypatch.setenv("OCR_LANG", "vie")
    monkeypatch.setenv("OCR_DPI", "300")
    monkeypatch.setenv("TESSERACT_CMD", r"C:\\x\\tesseract.exe")
    s = Settings.from_env()
    assert (s.ocr_enabled, s.ocr_lang, s.ocr_dpi, s.tesseract_cmd) == (False, "vie", 300, r"C:\\x\\tesseract.exe")
    assert Settings(ocr_dpi=10).problems()


def test_frozen_app_uses_bundled_tesseract(monkeypatch, tmp_path):
    executable = tmp_path / "tesseract" / "tesseract.exe"
    executable.parent.mkdir()
    executable.touch()
    monkeypatch.setattr(ocr.sys, "frozen", True, raising=False)
    monkeypatch.setattr(ocr.sys, "_MEIPASS", str(tmp_path), raising=False)
    monkeypatch.setattr(ocr.shutil, "which", lambda _: None)
    monkeypatch.setattr(ocr, "WINDOWS_DEFAULT", str(tmp_path / "missing.exe"))
    monkeypatch.delenv("TESSDATA_PREFIX", raising=False)

    assert ocr.find_tesseract() == str(executable)
    assert os.environ["TESSDATA_PREFIX"] == str(executable.parent / "tessdata")


def test_explicit_tesseract_override_precedes_bundled_binary(monkeypatch, tmp_path):
    explicit = tmp_path / "custom-tesseract.exe"
    explicit.touch()
    bundled = tmp_path / "tesseract" / "tesseract.exe"
    bundled.parent.mkdir()
    bundled.touch()
    monkeypatch.setattr(ocr.sys, "frozen", True, raising=False)
    monkeypatch.setattr(ocr.sys, "_MEIPASS", str(tmp_path), raising=False)

    assert ocr.find_tesseract(str(explicit)) == str(explicit)


# ---------- Tesseract THẬT (bỏ qua nếu máy không có Tesseract + dữ liệu tiếng Việt) ----------
REAL = detect("vie+eng").available
SAMPLE = ["Ứng dụng trí tuệ nhân tạo trong giáo dục đại học giúp cá nhân hóa việc học của sinh viên.",
          "Nghiên cứu khảo sát 300 sinh viên bằng bảng hỏi và phỏng vấn sâu 20 giảng viên."]


def _render_text_image(lines, size=30) -> bytes:
    font = ImageFont.truetype(FONT, size)
    img = Image.new("RGB", (1500, 80 + 60 * len(lines)), "white")
    d = ImageDraw.Draw(img)
    for i, ln in enumerate(lines):
        d.text((40, 40 + 60 * i), ln, fill="black", font=font)
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()


def _norm(t, strip_marks=False):
    t = unicodedata.normalize("NFC", " ".join(t.split())).casefold()
    if strip_marks:
        t = "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn").replace("đ", "d")
    return t


@pytest.mark.skipif(not REAL, reason="Cần Tesseract + dữ liệu ngôn ngữ vie/eng")
def test_real_tesseract_vietnamese_image_end_to_end(manager, embedder, ocr_settings, capsys):
    (meta, _), = manager.add_images([("anh_scan.png", _render_text_image(SAMPLE))])
    out = manager.process(meta.document_id, embedder, ocr_settings)  # engine thật
    assert out.ingestion_status == "processed" and out.ocr_pages == [1], out.error
    text = " ".join(c.text for c in manager.store.chunks(meta.document_id))
    truth = " ".join(SAMPLE)
    ratio = difflib.SequenceMatcher(None, _norm(truth), _norm(text)).ratio()
    ratio_nomark = difflib.SequenceMatcher(None, _norm(truth, True), _norm(text, True)).ratio()
    with capsys.disabled():
        print(f"\n[OCR thật] độ giống ký tự: {ratio:.3f} (bỏ dấu: {ratio_nomark:.3f}) · tin cậy Tesseract: {out.ocr_confidence}%\n  → {text[:140]}")
    assert ratio >= 0.85 and ratio_nomark >= 0.9 and out.ocr_confidence >= 60
    # văn bản OCR dùng được cho truy xuất như PDF thường
    hits, _ = manager.store.search(embedder.embed_query("khảo sát 300 sinh viên bảng hỏi"), [meta.document_id], 1,
                                   manager.expected_keys(ocr_settings))
    assert hits and hits[0][0].page == 1


# ---------- Giao diện: tải ảnh → gộp → OCR ----------
ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent


def _app(monkeypatch, tmp_path, ocr):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("RESEARCH_DEMO_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("OCR_ENGINE", ocr)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_ui_image_upload_warns_when_ocr_off(monkeypatch, tmp_path):
    at = _app(monkeypatch, tmp_path, "none")
    at.file_uploader(key="uploader_0").upload("scan1.png", png((300, 200)), "image/png").run()
    assert any("OCR đang tắt" in w.value for w in at.warning)
    next(b for b in at.button if b.label == "Thêm vào thư viện").click().run()
    assert not at.exception and any("Đã thêm ảnh" in s.value for s in at.success)
    status = lambda: [r["Trạng thái"] for df in at.dataframe for r in df.value.to_dict("records")]
    assert status() == ["Chưa xử lý"]
    next(b for b in at.button if b.label.startswith("Xử lý 1 tài liệu")).click().run()
    assert not at.exception and status() == ["Cần OCR"]  # OCR tắt → báo rõ, không im lặng bỏ qua


@pytest.mark.skipif(not REAL, reason="Cần Tesseract + dữ liệu ngôn ngữ vie/eng")
def test_ui_image_upload_merge_and_real_ocr(monkeypatch, tmp_path):
    at = _app(monkeypatch, tmp_path, "tesseract")
    assert any("Tesseract" in s.value for s in at.sidebar.success)  # Sidebar báo OCR sẵn sàng
    up = at.file_uploader(key="uploader_0")
    up.upload("trang2.png", _render_text_image(SAMPLE[1:]), "image/png")
    up.upload("trang1.png", _render_text_image(SAMPLE[:1]), "image/png").run()
    assert at.checkbox(key="merge_images").value is True  # nhiều ảnh → mặc định gộp thành một tài liệu
    next(b for b in at.button if b.label == "Thêm vào thư viện").click().run()
    next(b for b in at.button if b.label.startswith("Xử lý 1 tài liệu")).click().run()
    assert not at.exception, [e.value for e in at.exception]
    from src.document_manager import DocumentManager
    from src.storage import Paths
    m = DocumentManager(Paths(tmp_path / "data"))
    (d,) = m.list()
    assert d.source_type == "image" and d.page_count == 2 and d.ingestion_status == "processed" and d.ocr_pages == [1, 2]
    pages = {c.page: c.text for c in m.store.chunks(d.document_id)}
    assert "trí tuệ nhân tạo" in pages[1] and "khảo sát 300 sinh viên" in pages[2]  # trang1.png đứng trước dù tải lên sau
    assert any("do **OCR** tạo ra" in i.value for i in at.info)
