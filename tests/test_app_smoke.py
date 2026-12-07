"""Smoke test giao diện Streamlit bằng AppTest. LLM là MOCK, embedding là băm (offline) → KHÔNG phải kiểm thử tích hợp thật."""
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src.config import Settings  # noqa: E402
from src.document_manager import DocumentManager  # noqa: E402
from src.embeddings import HashingEmbedder  # noqa: E402
from src.llm_client import LLMClient  # noqa: E402
from src.storage import NoteStore, Paths, TripletStore  # noqa: E402
from tests.conftest import ScriptedLLM, TEXTS, make_pdf  # noqa: E402

ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("RESEARCH_DEMO_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("OCR_ENGINE", "none")
    for k in ("GROQ_API_KEY", "GROQ_MODEL", "GEMINI_API_KEY", "GEMINI_MODEL"):
        monkeypatch.delenv(k, raising=False)
    paths = Paths(tmp_path / "data")
    mgr = DocumentManager(paths)
    s = Settings.from_env()
    for k in ("A", "B"):
        meta, _ = mgr.add_pdf(f"{k}.pdf", make_pdf(tmp_path / f"{k}.pdf", TEXTS[k]))
        mgr.process(meta.document_id, HashingEmbedder(), s)
    monkeypatch.setattr("src.llm_client.build_client",
                        lambda st: LLMClient(st.provider, st.api_key, st.model, backend=ScriptedLLM(), sleep=lambda x: None))
    return paths


def new_app():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def click(at, label):
    b = next(b for b in at.button if b.label == label)
    b.click().run()
    assert not at.exception, [e.value for e in at.exception]


def test_multiple_notes_and_ai_evidence_for_student_note(env):
    at = new_app()
    at.selectbox(key="manual_note_doc").set_value("P001")
    at.text_input(key="manual_note_title").set_value("My observation")
    at.text_area(key="manual_note_body").set_value("ChatGPT and student motivation")
    click(at, "Lưu ghi chú của học viên")
    store = NoteStore(env)
    student = store.all()[0]
    assert student.kind == "student" and student.source_references == ["P001"]

    at.sidebar.text_input(key="api_key_groq").set_value("gsk_UI_SECRET").run()
    at.sidebar.text_input(key="model_groq").set_value("mock-model").run()
    click(at, "AI tìm dẫn chứng và bổ sung")
    updated = store.get(student.note_id)
    assert updated.researcher_comment == student.researcher_comment
    assert any(e.verified and e.document_id == "P001" for e in updated.evidence)

    at.multiselect(key="note_docs").set_value(["P001"]).run()
    at.multiselect(key="note_focuses").set_value(["", "Phương pháp"]).run()
    click(at, "Tạo ghi chú bằng AI")
    assert len(store.all()) == 3
    assert {n.focus for n in store.all() if n.kind == "document"} == {"", "Phương pháp"}
    assert all(n.source_references == ["P001"] for n in store.all())
    assert at.selectbox(key="note_sel").value == store.all()[-1].note_id
    assert any("Đã lưu 2 ghi chú" in message.value for message in at.success)


def test_full_ui_flow_with_mock_llm_and_restart(env):
    at = new_app()
    assert len(at.tabs) == 5 and "Quản lý tài liệu" in at.tabs[0].label
    # Live mà chưa có key → báo lỗi, không gọi LLM
    at.multiselect(key="note_docs").set_value(["P001"]).run()
    click(at, "Tạo ghi chú bằng AI")
    assert any("API key" in e.value for e in at.error)
    # Nhập key + model trong sidebar
    at.sidebar.text_input(key="api_key_groq").set_value("gsk_UI_SECRET").run()
    at.sidebar.text_input(key="model_groq").set_value("mock-model").run()
    at.multiselect(key="note_docs").set_value(["P001", "P002"]).run()
    click(at, "Tạo ghi chú bằng AI")
    notes = NoteStore(env).all()
    assert len(notes) == 2 and all(n.unverified_count == 1 for n in notes)
    # Tổng hợp
    at = new_app()
    at.sidebar.text_input(key="api_key_groq").set_value("gsk_UI_SECRET").run()
    at.sidebar.text_input(key="model_groq").set_value("mock-model").run()
    click(at, "AI so sánh & đề xuất")
    assert any("AI đề xuất" in m.value for m in at.markdown)
    # Graph
    click(at, "Xây dựng Knowledge Graph bằng AI")
    trips, stats = TripletStore(env).load()
    assert trips and stats["evidence_missing"] > 0
    assert (env.graphs / "graph.json").exists()
    # Hỏi đáp so sánh
    at.text_area(key="qa_question").set_value("ChatGPT tác động đến động lực học tập như thế nào?").run()
    at.radio(key="qa_method").set_value("So sánh cả hai").run()
    click(at, "Chạy")
    methods = [m.value for m in at.markdown if m.value.startswith("##### ")]
    assert any("Flat RAG" in m for m in methods) and any("GraphRAG" in m for m in methods)
    assert not any("P999" in m.value for m in at.markdown)  # citation bịa đã bị loại
    assert len(list((env.cache).glob("*.json"))) >= 6
    # Không rò rỉ API key ra đĩa/cache
    for p in env.base.rglob("*"):
        if p.is_file() and p.suffix in (".json", ".jsonl"):
            assert "gsk_UI_SECRET" not in p.read_text(encoding="utf-8")

    # Khởi động lại: dữ liệu còn nguyên
    at2 = new_app()
    assert len(NoteStore(env).all()) == 2
    # Demo Cache: không key, vẫn xem được kết quả đã lưu, không gọi LLM
    at2.sidebar.radio[0].set_value("Demo Cache").run()
    assert not at2.exception
    at2.text_area(key="qa_question").set_value("ChatGPT tác động đến động lực học tập như thế nào?").run()
    at2.radio(key="qa_method").set_value("Flat RAG").run()
    click(at2, "Xem kết quả từ Demo Cache")
    # Chưa nhập Model ID → không khớp cache; thông báo phải chỉ ra model đang có cache
    assert any("mock-model" in w.value for w in at2.warning)
    at2.sidebar.text_input(key="model_groq").set_value("mock-model").run()
    click(at2, "Xem kết quả từ Demo Cache")
    assert any("Từ Demo Cache" in m.value for m in at2.markdown)
    # Câu hỏi khác → không có cache
    at2.text_area(key="qa_question").set_value("Một câu hỏi chưa từng được hỏi").run()
    click(at2, "Xem kết quả từ Demo Cache")
    assert any("Chưa có cache hợp lệ" in w.value for w in at2.warning)
