"""LLM Client dùng chung (Groq mặc định, Gemini bổ sung). Retry có giới hạn + exponential backoff,
phân loại lỗi, che API key trong thông báo lỗi, parse JSON an toàn."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Callable, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    code = "llm_error"
    retryable = False


class MissingKeyError(LLMError): code = "missing_key"
class MissingModelError(LLMError): code = "missing_model"
class AuthError(LLMError): code = "auth"
class ModelNotFoundError(LLMError): code = "model_not_found"
class RateLimitError(LLMError): code, retryable = "rate_limit", True
class QuotaError(LLMError): code = "quota"
class LLMTimeoutError(LLMError): code, retryable = "timeout", True
class NetworkError(LLMError): code, retryable = "network", True
class ServerError(LLMError): code, retryable = "server", True
class InvalidJSONError(LLMError): code = "invalid_json"


class _HttpError(Exception):
    """Lỗi HTTP từ endpoint OpenAI-compatible (mang status_code để phân loại)."""

    def __init__(self, status_code: int, body: str):
        super().__init__(f"HTTP {status_code}: {body}")
        self.status_code = status_code

# Lỗi không thể tự khắc phục bằng cách thử tiếp → dừng cả tác vụ hàng loạt
FATAL = (MissingKeyError, MissingModelError, AuthError, ModelNotFoundError, QuotaError)

USER_MESSAGES = {
    "missing_key": "Chưa có API key. Nhập key ở Sidebar hoặc đặt trong file .env.",
    "missing_model": "Chưa nhập Model ID. Nhập ở Sidebar hoặc đặt GROQ_MODEL/GEMINI_MODEL trong .env.",
    "auth": "API key không hợp lệ hoặc không có quyền.",
    "model_not_found": "Model không khả dụng (sai ID hoặc đã ngừng hoạt động). Hãy chọn Model ID khác.",
    "rate_limit": "Bị giới hạn tốc độ (rate limit) — đã thử lại nhưng vẫn lỗi. Đợi rồi thử lại.",
    "quota": "Hết quota/hạn mức của tài khoản API.",
    "timeout": "API phản hồi quá lâu (timeout).",
    "network": "Lỗi kết nối mạng tới API.",
    "server": "Máy chủ API báo lỗi tạm thời.",
    "invalid_json": "Mô hình trả về JSON không hợp lệ (đã thử sửa 1 lần).",
}


def user_message(exc: Exception) -> str:
    if isinstance(exc, LLMError):
        return f"{USER_MESSAGES.get(exc.code, 'Lỗi LLM')} ({exc})" if str(exc) else USER_MESSAGES.get(exc.code, "Lỗi LLM")
    return f"Lỗi không xác định: {exc}"


@dataclass
class LLMResponse:
    text: str
    model: str
    provider: str
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    latency_s: float = 0.0


Backend = Callable[[str, str, bool, float, int], tuple[str, Optional[int], Optional[int]]]


def parse_json_text(text: str):
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.IGNORECASE).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (t.find("{"), t.find("[")) if i != -1]
    if starts:
        s = min(starts)
        e = max(t.rfind("}"), t.rfind("]"))
        if e > s:
            try:
                return json.loads(t[s:e + 1])
            except json.JSONDecodeError:
                pass
    raise InvalidJSONError("không phân tích được JSON")


class LLMClient:
    def __init__(self, provider: str, api_key: str, model: str, *, max_retries: int = 3,
                 base_delay: float = 1.0, timeout: float = 60.0, backend: Optional[Backend] = None,
                 sleep: Callable[[float], None] = time.sleep, base_url: str = "", transport=None):
        self.provider, self.api_key, self.model = provider, api_key or "", model or ""
        self.base_url, self._transport = (base_url or "").rstrip("/"), transport
        self.max_retries, self.base_delay, self.timeout = max_retries, base_delay, timeout
        self._backend, self._sleep = backend, sleep

    # ---- lỗi ----
    def _scrub(self, msg: str) -> str:
        return msg.replace(self.api_key, "***") if self.api_key else msg

    def _map(self, exc: Exception) -> LLMError:
        if isinstance(exc, LLMError):
            return exc
        msg = self._scrub(str(exc))[:300]
        low = msg.lower()
        name = type(exc).__name__
        code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        if "Timeout" in name:
            return LLMTimeoutError(msg)
        if "Connection" in name or "Connect" in name:
            return NetworkError(msg)
        if code in (401, 403):
            return AuthError(msg)
        if code == 404 or "decommission" in low or "model_not_found" in low or ("model" in low and "not found" in low):
            return ModelNotFoundError(msg)
        if code == 429 or "rate limit" in low or "resource_exhausted" in low:
            return QuotaError(msg) if ("quota" in low or "billing" in low or "exceeded your current" in low) else RateLimitError(msg)
        if code in (408, 504):
            return LLMTimeoutError(msg)
        if isinstance(code, int) and code >= 500:
            return ServerError(msg)
        return LLMError(msg)

    # ---- gọi provider ----
    def _call(self, system: str, user: str, json_mode: bool, temperature: float, max_tokens: int):
        if self._backend:
            return self._backend(system, user, json_mode, temperature, max_tokens)
        if not self.api_key and self.provider != "openai_compat":
            raise MissingKeyError()
        if not self.model:
            raise MissingModelError()
        if self.provider == "openai_compat":
            return self._call_openai_compat(system, user, json_mode, temperature, max_tokens)
        if self.provider == "groq":
            from groq import Groq
            client = Groq(api_key=self.api_key, timeout=self.timeout, max_retries=0)
            kw = {"response_format": {"type": "json_object"}} if json_mode else {}
            r = client.chat.completions.create(
                model=self.model, temperature=temperature, max_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **kw)
            u = getattr(r, "usage", None)
            return (r.choices[0].message.content or "", getattr(u, "prompt_tokens", None),
                    getattr(u, "completion_tokens", None))
        if self.provider == "gemini":
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=self.api_key,
                                  http_options=types.HttpOptions(timeout=int(self.timeout * 1000)))
            cfg = types.GenerateContentConfig(
                system_instruction=system, temperature=temperature, max_output_tokens=max_tokens,
                response_mime_type="application/json" if json_mode else None)
            r = client.models.generate_content(model=self.model, contents=user, config=cfg)
            u = getattr(r, "usage_metadata", None)
            return (r.text or "", getattr(u, "prompt_token_count", None),
                    getattr(u, "candidates_token_count", None))
        raise LLMError(f"Provider không hỗ trợ: {self.provider}")

    def _http(self):
        import httpx
        return httpx.Client(timeout=self.timeout, transport=self._transport)

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _call_openai_compat(self, system, user, json_mode, temperature, max_tokens):
        """Chat Completions chuẩn OpenAI: Ollama (/v1), OpenRouter, LM Studio, vLLM, LiteLLM, 9router…"""
        if not self.base_url:
            raise LLMError("Chưa nhập Base URL (vd http://localhost:11434/v1)")
        body = {"model": self.model, "temperature": temperature, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        with self._http() as c:
            r = c.post(f"{self.base_url}/chat/completions", json=body, headers=self._headers())
            if r.status_code == 400 and json_mode and "response_format" in r.text.lower():
                body.pop("response_format")  # một số server không hỗ trợ JSON mode → bỏ và dựa vào prompt
                r = c.post(f"{self.base_url}/chat/completions", json=body, headers=self._headers())
        if r.status_code >= 400:
            raise _HttpError(r.status_code, r.text[:300])
        data = r.json()
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise LLMError("Phản hồi không đúng định dạng OpenAI (thiếu choices[0].message.content)") from None
        u = data.get("usage") or {}
        return text, u.get("prompt_tokens"), u.get("completion_tokens")

    def complete(self, system: str, user: str, *, json_mode: bool = False, temperature: float = 0.2,
                 max_tokens: int = 2048) -> LLMResponse:
        t0 = time.perf_counter()
        attempt = 0
        while True:
            try:
                text, i, o = self._call(system, user, json_mode, temperature, max_tokens)
                break
            except Exception as exc:  # noqa: BLE001 — phân loại rồi quyết định retry
                err = self._map(exc)
                if not err.retryable or attempt >= self.max_retries:
                    raise err from None
                self._sleep(self.base_delay * (2 ** attempt))
                attempt += 1
        return LLMResponse(text, self.model, self.provider, i, o, time.perf_counter() - t0)

    def complete_json(self, system: str, user: str, schema: Type[T], **kw) -> tuple[T, LLMResponse]:
        resp = self.complete(system, user, json_mode=True, **kw)
        try:
            return schema.model_validate(parse_json_text(resp.text)), resp
        except (InvalidJSONError, ValidationError) as first:
            repair = (user + "\n\nLần trả lời trước KHÔNG hợp lệ (" + str(first)[:200] +
                      "). Chỉ trả về MỘT đối tượng JSON đúng schema, không kèm giải thích.")
            resp2 = self.complete(system, repair, json_mode=True, **kw)
            resp2.input_tokens = (resp.input_tokens or 0) + (resp2.input_tokens or 0) or None
            resp2.output_tokens = (resp.output_tokens or 0) + (resp2.output_tokens or 0) or None
            resp2.latency_s += resp.latency_s
            try:
                return schema.model_validate(parse_json_text(resp2.text)), resp2
            except (InvalidJSONError, ValidationError) as exc:
                raise InvalidJSONError(str(exc)[:200]) from None

    def test_connection(self) -> tuple[bool, str]:
        try:
            r = self.complete("Trả lời ngắn gọn.", "Chỉ trả lời đúng một từ: OK", max_tokens=16)
            if not r.text.strip():
                return False, f"API phản hồi nhưng model {r.model} không sinh văn bản."
            return True, f"Kết nối thành công ({r.model}, {r.latency_s:.1f}s)"
        except LLMError as exc:
            return False, user_message(exc)

    def list_models(self) -> list[str]:
        """Liệt kê model khả dụng để người dùng chọn (Model ID thay đổi theo thời gian)."""
        if not self.api_key and self.provider != "openai_compat":
            raise MissingKeyError()
        try:
            if self.provider == "openai_compat":
                if not self.base_url:
                    raise LLMError("Chưa nhập Base URL")
                with self._http() as c:
                    r = c.get(f"{self.base_url}/models", headers=self._headers())
                if r.status_code >= 400:
                    raise _HttpError(r.status_code, r.text[:300])
                return sorted(m["id"] for m in r.json().get("data", []))
            if self.provider == "groq":
                from groq import Groq
                r = Groq(api_key=self.api_key, timeout=self.timeout, max_retries=0).models.list()
                return sorted(m.id for m in r.data)
            from google import genai
            client = genai.Client(api_key=self.api_key)
            return sorted(m.name.replace("models/", "") for m in client.models.list()
                          if "generateContent" in (getattr(m, "supported_actions", None) or ["generateContent"]))
        except Exception as exc:  # noqa: BLE001
            raise self._map(exc) from None


def build_client(settings) -> LLMClient:
    return LLMClient(settings.provider, settings.api_key, settings.model, base_url=settings.base_url)
