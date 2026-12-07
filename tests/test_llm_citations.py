import pytest
from pydantic import BaseModel

from src.citations import extract_citations, quote_in_text, sanitize_answer, validate_citations
from src.config import Settings
from src.llm_client import (AuthError, InvalidJSONError, LLMClient, MissingKeyError, MissingModelError,
                            ModelNotFoundError, NetworkError, QuotaError, RateLimitError, parse_json_text)


class Schema(BaseModel):
    a: int


def client(backend, **kw):
    delays = []
    c = LLMClient("groq", "gsk_SECRET123", "m", backend=backend, sleep=delays.append, **kw)
    c.delays = delays
    return c


def test_parse_json_variants():
    assert parse_json_text('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_text('Đây là kết quả: {"a": 2} hết') == {"a": 2}
    with pytest.raises(InvalidJSONError):
        parse_json_text("không phải json")


def test_complete_json_repairs_once():
    seq = iter(["rác", '{"a": 3}'])
    c = client(lambda *a: (next(seq), 10, 5))
    obj, resp = c.complete_json("s", "u", Schema)
    assert obj.a == 3 and resp.input_tokens == 20


def test_complete_json_fails_after_repair():
    c = client(lambda *a: ("rác", 1, 1))
    with pytest.raises(InvalidJSONError):
        c.complete_json("s", "u", Schema)


def test_retry_exponential_backoff_limited():
    n = {"i": 0}

    def backend(*a):
        n["i"] += 1
        raise NetworkError("down")

    c = client(backend, max_retries=3, base_delay=1.0)
    with pytest.raises(NetworkError):
        c.complete("s", "u")
    assert n["i"] == 4 and c.delays == [1.0, 2.0, 4.0]  # có giới hạn, không retry vô hạn


def test_rate_limit_then_success():
    seq = [RateLimitError("429"), RateLimitError("429")]

    def backend(*a):
        if seq:
            raise seq.pop()
        return "ok", 1, 1

    c = client(backend)
    assert c.complete("s", "u").text == "ok" and len(c.delays) == 2


@pytest.mark.parametrize("exc", [AuthError("x"), QuotaError("x"), ModelNotFoundError("x")])
def test_non_retryable_errors_not_retried(exc):
    n = {"i": 0}

    def backend(*a):
        n["i"] += 1
        raise exc

    c = client(backend)
    with pytest.raises(type(exc)):
        c.complete("s", "u")
    assert n["i"] == 1 and c.delays == []


def test_missing_key_and_model():
    with pytest.raises(MissingKeyError):
        LLMClient("groq", "", "m").complete("s", "u")
    with pytest.raises(MissingModelError):
        LLMClient("groq", "k", "").complete("s", "u")
    ok, msg = LLMClient("groq", "", "m").test_connection()
    assert not ok and "API key" in msg


def test_error_mapping_scrubs_key():
    c = LLMClient("groq", "gsk_SECRET123", "m")

    class E(Exception):
        status_code = 401

    err = c._map(E("invalid key gsk_SECRET123"))
    assert isinstance(err, AuthError) and "gsk_SECRET123" not in str(err)
    q = type("Q", (Exception,), {"status_code": 429})("You exceeded your current quota")
    assert isinstance(c._map(q), QuotaError)
    r = type("R", (Exception,), {"status_code": 429})("Rate limit reached")
    assert isinstance(c._map(r), RateLimitError)
    t = type("APITimeoutError", (Exception,), {})("t")
    assert c._map(t).code == "timeout"


# ---- API key configuration ----
def test_session_key_overrides_env_without_leaking(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "env-key")
    monkeypatch.setenv("GROQ_MODEL", "env-model")
    s = Settings.from_env()
    assert s.api_key == "env-key"
    s2 = s.with_session_key("groq", "ui-key", "")
    assert s2.api_key == "ui-key" and s2.model == "env-model"
    assert s.with_session_key("groq", "", "").api_key == "env-key"  # ô trống → giữ .env
    assert "key" not in " ".join(s2.public().keys()).lower() and "ui-key" not in str(s2.public())
    g = s.with_session_key("gemini", "gk", "gm")
    assert g.provider == "gemini" and g.api_key == "gk" and g.model == "gm"


def test_settings_validation():
    assert Settings(chunk_overlap=2000).problems()
    assert not Settings().problems()


# ---- citations ----
def test_extract_and_validate_citations():
    t = "A [P001, trang 3]. B [P002, trang 5; P001, trang 2]."
    assert extract_citations(t) == [("P001", 3), ("P002", 5), ("P001", 2)]
    valid, invalid = validate_citations(t, {("P001", 3), ("P002", 5)})
    assert invalid == [("P001", 2)] and len(valid) == 2


def test_sanitize_replaces_fake_sources():
    out, bad = sanitize_answer("Đúng [P001, trang 3]. Sai [P999, trang 1].", {("P001", 3)})
    assert "[P001, trang 3]" in out and "P999" not in out and bad == [("P999", 1)]


def test_quote_in_text_matching():
    src = "Kết quả cho thấy  ChatGPT làm tăng động lực học tập, của sinh viên."
    assert quote_in_text("chatgpt làm tăng động lực học tập của sinh viên", src)
    assert not quote_in_text("ChatGPT làm giảm động lực", src)
    assert not quote_in_text("ngắn", "ngắn")


def test_quote_in_text_allows_pdf_spacing_without_changing_figures():
    source = "Tìm kiế m thông tin m ở rộng (72,73%) và soạ n t r ò c h ơ i (57, 02%)."
    assert quote_in_text("Tìm kiếm thông tin mở rộng (72,73%) và soạn trò chơi (57,02%).", source)
    assert not quote_in_text("Tìm kiếm thông tin mở rộng (73,73%)", source)
    assert not quote_in_text("khảo sát 121 sinh viên", "khảo sát 1 21 sinh viên")


def test_connection_rejects_empty_provider_response():
    from src.llm_client import LLMClient

    client = LLMClient("gemini", "", "mock", backend=lambda *args: (" ", 10, 0))
    ok, _ = client.test_connection()
    assert not ok
