import pytest

from src.chunking import chunk_pages, split_at_words
from src.ingestion import DocumentPage, extract_pdf_info, load_pdf, normalize_text, sha256_bytes
from tests.conftest import TEXTS, make_pdf


def test_pdf_parsing_keeps_vietnamese_and_physical_pages(tmp_path):
    p = tmp_path / "a.pdf"
    make_pdf(p, TEXTS["A"])
    pages = load_pdf(p, "P001")
    assert [x.page for x in pages] == [1, 2]
    assert "trí tuệ nhân tạo" in pages[0].text and "sinh viên" in pages[0].text
    assert not any(x.empty for x in pages)


def test_empty_pdf_pages_flagged(tmp_path):
    p = tmp_path / "blank.pdf"
    make_pdf(p, ["x", "y"], blank_all=True)
    pages = load_pdf(p, "P001")
    assert all(x.empty for x in pages) and len(pages) == 2


def test_normalize_preserves_paragraphs_and_accents():
    out = normalize_text("Dòng một\ntiếp tục\n\nĐoạn   hai  ")
    assert out == "Dòng một tiếp tục\n\nĐoạn hai"


def test_pdf_info_does_not_invent_metadata(tmp_path):
    p = tmp_path / "a.pdf"
    make_pdf(p, TEXTS["A"])
    info = extract_pdf_info(p)
    assert info.page_count == 2 and info.authors == [] and info.doi == ""


def test_chunk_keeps_page_and_ids():
    pages = [DocumentPage("P001", 1, "Đoạn một. " * 60), DocumentPage("P001", 3, "Đoạn ba. " * 60)]
    chunks = chunk_pages(pages, size=200, overlap=30, strategy="fixed")
    assert chunks and {c.page for c in chunks} == {1, 3}
    assert all(len(c.text) <= 200 for c in chunks)
    assert [c.chunk_id for c in chunks][:2] == ["P001_C001", "P001_C002"]
    assert all(c.document_id == "P001" for c in chunks)


def test_chunk_overlap_present():
    words = " ".join(f"từ{i}" for i in range(200))
    parts = split_at_words(words, 100, 30)
    assert len(parts) > 2
    assert set(parts[0].split()[-2:]) & set(parts[1].split()[:6])


def test_paragraph_strategy_packs_and_splits_long():
    text = "A" * 50 + "\n\n" + "B " * 400
    pg = DocumentPage("P002", 2, text)
    ch = chunk_pages([pg], size=300, overlap=20, strategy="paragraph")
    assert all(len(c.text) <= 300 for c in ch) and len(ch) >= 3


def test_chunk_invalid_params():
    with pytest.raises(ValueError):
        chunk_pages([], size=100, overlap=100)


def test_sha256_stable():
    assert sha256_bytes(b"abc") == sha256_bytes(b"abc") != sha256_bytes(b"abd")
