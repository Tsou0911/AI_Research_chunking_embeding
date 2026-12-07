import numpy as np

from src.config import Settings
from src.vector_store import cosine_similarity, make_index_key


def test_cosine_similarity_basic():
    m = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=np.float32)
    s = cosine_similarity(np.array([1, 0]), m)
    assert np.allclose(s[:3], [1, 0, 0.7071], atol=1e-3) and s[3] == 0


def test_vector_retrieval_finds_relevant_chunk(corpus, embedder, settings):
    keys = corpus.expected_keys(settings)
    hits, skipped = corpus.store.search(embedder.embed_query("khảo sát 300 sinh viên bằng bảng hỏi"),
                                        ["P001", "P002"], 2, keys)
    assert not skipped and hits[0][0].document_id == "P001"
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)


def test_search_respects_document_scope(corpus, embedder, settings):
    hits, _ = corpus.store.search(embedder.embed_query("giảng viên"), ["P001"], 5, corpus.expected_keys(settings))
    assert hits and all(c.document_id == "P001" for c, _ in hits)


def test_duplicate_detection_sha256(corpus, pdf_bytes):
    meta, dup = corpus.add_pdf("copy_of_A.pdf", pdf_bytes["A"])
    assert dup and meta.document_id == "P001" and len(corpus.list()) == 2


def test_embedding_cache_reuse_and_invalidation(corpus, embedder, settings):
    msgs = []
    corpus.process("P001", embedder, settings, progress=lambda f, m: msgs.append(m))
    assert any("cache" in m for m in msgs)  # dùng lại index
    new = Settings(**{**settings.__dict__, "chunk_size": 600})
    meta = corpus.get("P001")
    assert corpus.index_state(meta, settings) == "current"
    assert corpus.index_state(meta, new) == "stale"
    hits, skipped = corpus.store.search(embedder.embed_query("x"), ["P001"], 3, corpus.expected_keys(new))
    assert skipped == ["P001"] and hits == []


def test_index_key_depends_on_all_parts():
    base = make_index_key("h", 1200, 150, "paragraph", "m", "b")
    assert base != make_index_key("h2", 1200, 150, "paragraph", "m", "b")
    assert base != make_index_key("h", 1000, 150, "paragraph", "m", "b")
    assert base != make_index_key("h", 1200, 150, "paragraph", "m2", "b")


def test_needs_ocr_status(manager, embedder, settings, tmp_path):
    from tests.conftest import make_pdf
    data = make_pdf(tmp_path / "blank.pdf", ["a", "b"], blank_all=True)
    meta, _ = manager.add_pdf("blank.pdf", data)
    out = manager.process(meta.document_id, embedder, settings)
    assert out.ingestion_status == "needs_ocr" and "OCR" in out.error


def test_metadata_update_and_search(corpus):
    corpus.update_meta("P001", title="Bài A", authors=["Nguyễn Văn A"], year=2024, tags=["chatgpt"])
    assert [d.document_id for d in corpus.search("nguyễn")] == ["P001"]
    assert [d.document_id for d in corpus.search(tags=["chatgpt"])] == ["P001"]
    assert corpus.get("P001").year == 2024


def test_delete_cascades(corpus, llm):
    from src.note_generator import generate_document_note
    from src.storage import NoteStore, TripletStore
    from src.models import Triplet
    ns = NoteStore(corpus.paths)
    ns.upsert(generate_document_note("P001", "A", corpus.store, llm))
    TripletStore(corpus.paths).save([Triplet(subject="a", relation="r", object="b", document_id="P001", page=1,
                                             chunk_id="P001_C001", evidence="e")], {})
    rep = corpus.delete("P001")
    assert rep["notes_deleted"] == 1 and rep["triplets_removed"] == 1
    assert corpus.get("P001") is None and not corpus.pdf_path("P001").exists()
    assert corpus.store.chunks("P001") == [] and ns.all() == []
