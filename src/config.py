"""Cấu hình ứng dụng: đọc từ .env / biến môi trường; API key từ UI chỉ giữ trong session."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
APP_DIRECTORY_NAME = "AIResearchKnowledgeAssistant"
load_dotenv(ROOT / ".env")

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
PROVIDERS = ("groq", "gemini", "openai_compat")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "") or default)
    except ValueError:
        return default


@dataclass
class Settings:
    provider: str = "groq"
    groq_api_key: str = ""
    groq_model: str = ""
    gemini_api_key: str = ""
    gemini_model: str = ""
    openai_base_url: str = ""  # vd http://localhost:11434/v1 (Ollama), https://openrouter.ai/api/v1
    openai_api_key: str = ""
    openai_model: str = ""
    ocr_engine: str = "tesseract"  # "tesseract" | "none"
    ocr_lang: str = "vie+eng"
    ocr_dpi: int = 200
    tesseract_cmd: str = ""  # đường dẫn tesseract nếu không có trong PATH
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    # "sentence-transformers" (mặc định) hoặc "hash" (chỉ để test/offline, không có ngữ nghĩa thật)
    embedding_backend: str = "sentence-transformers"
    chunk_size: int = 1200  # đơn vị: KÝ TỰ, không phải token
    chunk_overlap: int = 150  # đơn vị: KÝ TỰ
    chunk_strategy: str = "paragraph"  # "paragraph" | "fixed"
    top_k: int = 5
    graph_hops: int = 2
    max_context_chars: int = 6000
    mode: str = "live"  # "live" | "demo_cache"

    @classmethod
    def from_env(cls) -> "Settings":
        provider = (os.getenv("LLM_PROVIDER") or "groq").lower()
        return cls(
            provider=provider if provider in PROVIDERS else "groq",
            groq_api_key=os.getenv("GROQ_API_KEY", ""),
            groq_model=os.getenv("GROQ_MODEL", ""),
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            gemini_model=os.getenv("GEMINI_MODEL", ""),
            openai_base_url=os.getenv("OPENAI_COMPAT_BASE_URL", ""),
            openai_api_key=os.getenv("OPENAI_COMPAT_API_KEY", ""),
            openai_model=os.getenv("OPENAI_COMPAT_MODEL", ""),
            ocr_engine=(os.getenv("OCR_ENGINE") or "tesseract").lower(),
            ocr_lang=os.getenv("OCR_LANG") or "vie+eng",
            ocr_dpi=_int("OCR_DPI", 200),
            tesseract_cmd=os.getenv("TESSERACT_CMD", ""),
            embedding_model=os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL,
            embedding_backend=os.getenv("EMBEDDING_BACKEND", "sentence-transformers"),
            chunk_size=_int("CHUNK_SIZE", 1200),
            chunk_overlap=_int("CHUNK_OVERLAP", 150),
            chunk_strategy=os.getenv("CHUNK_STRATEGY", "paragraph"),
            top_k=_int("TOP_K", 5),
            graph_hops=_int("GRAPH_HOPS", 2),
            max_context_chars=_int("MAX_CONTEXT_CHARS", 6000),
        )

    @property
    def api_key(self) -> str:
        return {"groq": self.groq_api_key, "gemini": self.gemini_api_key}.get(self.provider, self.openai_api_key)

    @property
    def model(self) -> str:
        return {"groq": self.groq_model, "gemini": self.gemini_model}.get(self.provider, self.openai_model)

    @property
    def ocr_enabled(self) -> bool:
        return self.ocr_engine == "tesseract"

    @property
    def base_url(self) -> str:
        return self.openai_base_url if self.provider == "openai_compat" else ""

    @property
    def needs_key(self) -> bool:
        """Endpoint OpenAI-compatible tự host (Ollama, LM Studio…) thường không cần key."""
        return self.provider in ("groq", "gemini")

    def with_session_key(self, provider: str, api_key: str, model: str, base_url: str = "") -> "Settings":
        """Ghi đè key/model/base URL từ UI (chỉ trong bộ nhớ). Ô trống = giữ giá trị từ .env."""
        if provider == "groq":
            return replace(self, provider=provider, groq_api_key=api_key or self.groq_api_key,
                           groq_model=model or self.groq_model)
        if provider == "gemini":
            return replace(self, provider=provider, gemini_api_key=api_key or self.gemini_api_key,
                           gemini_model=model or self.gemini_model)
        return replace(self, provider=provider, openai_api_key=api_key or self.openai_api_key,
                       openai_model=model or self.openai_model, openai_base_url=base_url or self.openai_base_url)

    def problems(self) -> list[str]:
        out = []
        if self.chunk_size < 100:
            out.append("CHUNK_SIZE phải ≥ 100 ký tự.")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            out.append("CHUNK_OVERLAP phải nằm trong [0, CHUNK_SIZE).")
        if self.provider == "openai_compat" and not self.openai_base_url:
            out.append("Provider OpenAI-compatible cần Base URL (vd http://localhost:11434/v1).")
        if not 72 <= self.ocr_dpi <= 600:
            out.append("OCR_DPI nên nằm trong 72–600.")
        if self.top_k < 1:
            out.append("TOP_K phải ≥ 1.")
        if self.graph_hops not in (1, 2, 3):
            out.append("GRAPH_HOPS nên là 1–3.")
        return out

    def public(self) -> dict:
        """Cấu hình KHÔNG chứa API key — dùng cho cache và log."""
        return {
            "provider": self.provider, "model": self.model, "base_url": self.base_url,
            "embedding_model": self.embedding_model, "embedding_backend": self.embedding_backend,
            "chunk_size": self.chunk_size, "chunk_overlap": self.chunk_overlap,
            "chunk_strategy": self.chunk_strategy, "top_k": self.top_k,
            "graph_hops": self.graph_hops, "max_context_chars": self.max_context_chars,
        }


def data_dir() -> Path:
    override = os.getenv("RESEARCH_DEMO_DATA")
    if override:
        return Path(override)
    if getattr(sys, "frozen", False):
        local_app_data = os.getenv("LOCALAPPDATA")
        if not local_app_data:
            raise RuntimeError("LOCALAPPDATA is required to store application data safely.")
        return Path(local_app_data) / APP_DIRECTORY_NAME / "data"
    return ROOT / "data"


def configure_runtime_paths() -> None:
    if not getattr(sys, "frozen", False):
        return

    app_data = data_dir()
    model_cache = Path(os.getenv("HF_HOME") or app_data.parent / "models")
    app_data.mkdir(parents=True, exist_ok=True)
    model_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("RESEARCH_DEMO_DATA", str(app_data))
    if not os.getenv("HF_HOME"):
        os.environ["HF_HOME"] = str(model_cache)
