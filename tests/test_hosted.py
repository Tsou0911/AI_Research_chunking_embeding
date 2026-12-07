from src.hosted import HostedSession, hosted_settings
from src.config import ROOT, Settings
from streamlit.testing.v1 import AppTest


def test_hosted_sessions_have_separate_temporary_storage():
    first = HostedSession()
    second = HostedSession()
    try:
        (first.paths.documents / "example.pdf").write_bytes(b"example")
        assert not list(second.paths.documents.iterdir())
        assert first.paths.base != second.paths.base
    finally:
        first.close()
        second.close()
    assert not first.paths.base.exists()
    assert not second.paths.base.exists()


def test_hosted_settings_require_visitor_keys_and_use_fixed_providers():
    configured = Settings(provider="openai_compat", groq_api_key="groq",
                          gemini_api_key="gemini", openai_api_key="other",
                          openai_base_url="http://localhost:11434/v1")
    settings = hosted_settings(configured)
    assert settings.provider == "groq"
    assert not settings.groq_api_key
    assert not settings.gemini_api_key
    assert not settings.openai_api_key
    assert not settings.openai_base_url


def test_public_entry_point_keeps_each_visitors_files_separate(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai_compat")
    monkeypatch.setenv("OCR_ENGINE", "none")
    first = AppTest.from_file(ROOT / "web_app.py").run()
    second = AppTest.from_file(ROOT / "web_app.py").run()

    assert not first.exception
    assert not second.exception
    assert tuple(first.selectbox(key="provider").options) == ("Groq", "Google Gemini")
    assert "tesseract_cmd" not in [widget.key for widget in first.text_input]
    assert first.session_state["hosted_session"].paths.base != second.session_state["hosted_session"].paths.base
