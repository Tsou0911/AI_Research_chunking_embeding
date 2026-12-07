import json

import httpx
import pytest
from pydantic import BaseModel
from streamlit.testing.v1 import AppTest

from src.config import Settings
from src.llm_client import AuthError, LLMClient, ModelNotFoundError, build_client
from src.presets import CHUNK_PRESETS, ENDPOINT_PRESETS
from tests.conftest import ScriptedLLM

ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent


def client(handler, key="", **kw):
    return LLMClient("openai_compat", key, "llama3", base_url="http://localhost:11434/v1/", sleep=lambda s: None,
                     transport=httpx.MockTransport(handler), **kw)


def ok_body(text='{"a": 1}'):
    return {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 11, "completion_tokens": 7}}


def test_openai_compat_request_shape_no_key_needed():
    seen = {}

    def handler(req: httpx.Request):
        seen["url"], seen["auth"], seen["body"] = str(req.url), req.headers.get("authorization"), json.loads(req.content)
        return httpx.Response(200, json=ok_body("xin chào"))

    r = client(handler).complete("sys", "user", json_mode=True)
    assert seen["url"] == "http://localhost:11434/v1/chat/completions"  # base_url bỏ dấu / cuối
    assert seen["auth"] is None  # server local không cần key
    assert seen["body"]["model"] == "llama3" and seen["body"]["response_format"] == {"type": "json_object"}
    assert (r.text, r.input_tokens, r.output_tokens) == ("xin chào", 11, 7)


def test_openai_compat_sends_bearer_when_key_given():
    got = {}
    client(lambda req: (got.setdefault("a", req.headers["authorization"]), httpx.Response(200, json=ok_body()))[1],
           key="sk-xyz").complete("s", "u")
    assert got["a"] == "Bearer sk-xyz"


def test_openai_compat_drops_response_format_if_unsupported():
    calls = []

    def handler(req):
        body = json.loads(req.content)
        calls.append("response_format" in body)
        if "response_format" in body:
            return httpx.Response(400, text="unknown field response_format")
        return httpx.Response(200, json=ok_body())

    assert client(handler).complete("s", "u", json_mode=True).text == '{"a": 1}'
    assert calls == [True, False]


def test_openai_compat_error_mapping_and_key_scrub():
    with pytest.raises(AuthError) as e:
        client(lambda r: httpx.Response(401, text="bad key sk-SECRET"), key="sk-SECRET").complete("s", "u")
    assert "sk-SECRET" not in str(e.value)
    with pytest.raises(ModelNotFoundError):
        client(lambda r: httpx.Response(404, text="model not found")).complete("s", "u")


def test_openai_compat_retries_transient_then_succeeds():
    n = {"i": 0}

    def handler(req):
        n["i"] += 1
        return httpx.Response(503, text="busy") if n["i"] < 3 else httpx.Response(200, json=ok_body())

    assert client(handler).complete("s", "u").text and n["i"] == 3


def test_openai_compat_list_models_and_connection():
    h = lambda r: httpx.Response(200, json={"data": [{"id": "b"}, {"id": "a"}]})
    assert client(h).list_models() == ["a", "b"]
    ok, msg = client(lambda r: httpx.Response(200, json=ok_body("OK"))).test_connection()
    assert ok


def test_settings_openai_compat(monkeypatch):
    monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", "http://x/v1")
    monkeypatch.setenv("LLM_PROVIDER", "openai_compat")
    s = Settings.from_env()
    assert s.provider == "openai_compat" and s.base_url == "http://x/v1" and not s.needs_key
    assert build_client(s).base_url == "http://x/v1"
    assert Settings(provider="openai_compat").problems()  # thiếu base URL
    s2 = s.with_session_key("openai_compat", "k", "m", "http://y/v1")
    assert (s2.api_key, s2.model, s2.base_url) == ("k", "m", "http://y/v1")
    assert "k" not in str(s2.public().get("api_key", "")) and "api_key" not in s2.public()


def test_presets_are_valid():
    for name, (size, overlap, strat, top_k, ctx) in CHUNK_PRESETS.items():
        assert Settings(chunk_size=size, chunk_overlap=overlap, chunk_strategy=strat, top_k=top_k).problems() == [], name
        assert strat in ("paragraph", "fixed") and ctx >= 1000
    assert "http://localhost:11434/v1" in ENDPOINT_PRESETS.values()


@pytest.fixture
def app_env(tmp_path, monkeypatch):
    monkeypatch.setenv("RESEARCH_DEMO_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("EMBEDDING_BACKEND", "hash")
    monkeypatch.setenv("OCR_ENGINE", "none")
    for k in ("GROQ_API_KEY", "GROQ_MODEL", "GEMINI_API_KEY", "GEMINI_MODEL", "LLM_PROVIDER", "OPENAI_COMPAT_BASE_URL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("src.llm_client.build_client",
                        lambda st: LLMClient(st.provider, st.api_key, st.model, backend=ScriptedLLM(), sleep=lambda x: None))


def test_ui_chunk_preset_fills_fields_and_provider_switch(app_env):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.sidebar.number_input(key="chunk_size").value == 1200 and at.sidebar.number_input(key="top_k").value == 5
    at.sidebar.selectbox(key="chunk_preset").set_value("Nhanh & tiết kiệm token").run()
    assert not at.exception
    assert (at.sidebar.number_input(key="chunk_size").value, at.sidebar.number_input(key="chunk_overlap").value,
            at.sidebar.number_input(key="top_k").value) == (800, 100, 4)
    at.sidebar.number_input(key="top_k").set_value(7).run()  # vẫn chỉnh tay được
    assert at.sidebar.number_input(key="top_k").value == 7
    # chuyển sang provider OpenAI-compatible: có Base URL, chọn preset endpoint, không bắt buộc key
    at.sidebar.selectbox(key="provider").set_value("openai_compat").run()
    assert not at.exception
    assert at.sidebar.text_input(key="base_url").value == "http://localhost:11434/v1"
    at.sidebar.selectbox(key="endpoint_preset").set_value("OpenRouter (nhiều model, có bản free)").run()
    assert at.sidebar.text_input(key="base_url").value == "https://openrouter.ai/api/v1"
    assert any("Bắt đầu nhanh" in e.label for e in at.expander)
