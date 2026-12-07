"""Tiện ích dùng chung cho giao diện Streamlit."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Callable

import streamlit as st

from .cache import DemoCache, corpus_fingerprint
from .config import Settings
from .document_manager import DocumentManager
from .embeddings import Embedder, get_embedder
from .llm_client import LLMClient
from .storage import NoteStore, Paths, TripletStore

CSS = """
<style>
:root { --navy:#12284c; --teal:#1aa6a6; }
.stApp { background:#f7f9fc; }
h1,h2,h3,h4 { color:var(--navy); }
[data-testid="stSidebar"] { background:#eef2f8; }
.stButton>button[kind="primary"], .stDownloadButton>button[kind="primary"] { background:var(--teal); border-color:var(--teal); color:#fff; }
.stTabs [aria-selected="true"] { color:var(--navy); border-bottom-color:var(--teal); }
.cache-badge { background:#e3f6f6; border-left:4px solid var(--teal); padding:6px 10px; border-radius:4px; font-size:0.9em; }
</style>
"""


@st.cache_resource(show_spinner="Đang tải embedding model local (lần đầu có thể mất vài phút)…")
def load_embedder(backend: str, model: str) -> Embedder:
    return get_embedder(backend, model)


@dataclass
class Ctx:
    settings: Settings
    paths: Paths
    mgr: DocumentManager
    notes: NoteStore
    trips: TripletStore
    cache: DemoCache
    llm: LLMClient

    @property
    def live(self) -> bool:
        return self.settings.mode == "live"

    def embedder(self) -> Embedder | None:
        try:
            return load_embedder(self.settings.embedding_backend, self.settings.embedding_model)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Không tải được embedding model: {exc}\n\nKiểm tra kết nối Internet (cần tải model từ Hugging Face "
                     "lần đầu) hoặc đặt EMBEDDING_BACKEND=hash để chạy thử offline (không có ngữ nghĩa thật).")
            return None

    def need_live_ready(self) -> bool:
        if not self.live:
            return True
        if self.settings.needs_key and not self.settings.api_key:
            st.error("Chưa có API key. Nhập key ở Sidebar hoặc đặt trong .env (hoặc chuyển sang chế độ Demo Cache).")
            return False
        if not self.settings.model:
            st.error("Chưa nhập Model ID ở Sidebar.")
            return False
        if self.settings.provider == "openai_compat" and not self.settings.openai_base_url:
            st.error("Chưa nhập Base URL cho provider OpenAI-compatible.")
            return False
        return True

    def corpus_fp(self, doc_ids: list[str] | None = None) -> str:
        metas = [m for m in self.mgr.list() if doc_ids is None or m.document_id in doc_ids]
        return corpus_fingerprint(metas)

    def graph_fp(self) -> str:
        t, _ = self.trips.load()
        return hashlib.sha256(json.dumps([x.model_dump() for x in t], sort_keys=True).encode()).hexdigest()[:12]

    def processed_docs(self):
        return [m for m in self.mgr.list() if self.mgr.index_state(m, self.settings) == "current"]


def show_html(html: str, height: int = 680) -> None:
    """Hiển thị HTML tự chứa (đồ thị Pyvis). Nội dung đã được làm sạch ở graph_builder.render_pyvis."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:  # Streamlit cũ
        import streamlit.components.v1 as components
        components.html(html, height=height, scrolling=False)


def progress_cb(bar, prefix: str = "") -> Callable[[float, str], None]:
    return lambda frac, msg: bar.progress(min(1.0, max(0.0, frac)), text=prefix + msg)


def cache_badge(info: dict) -> None:
    st.markdown(f"<div class='cache-badge'>⚡ <b>Từ Demo Cache</b> — model <code>{info.get('model','?')}</code>, "
                f"tạo lúc {info.get('created_at','?')}, thời gian xử lý gốc {info.get('elapsed_s','?')}s</div>",
                unsafe_allow_html=True)


def no_cache_msg(ctx: "Ctx | None" = None, *kinds: str) -> None:
    msg = ("Chưa có cache hợp lệ cho đúng corpus / model / cấu hình / câu hỏi này. Hãy chạy ở chế độ Live trước "
           "(cache chỉ chứa kết quả thật từ lần chạy trước).")
    if ctx is not None and kinds:
        models = sorted({e.get("model") or "?" for k in kinds for e in ctx.cache.list(k)})
        if models:
            msg += (f" Cache hiện có được tạo bởi model: {', '.join(models)} — cache gắn với Model ID, "
                    "hãy nhập đúng Model ID đó ở Sidebar.")
    st.warning(msg)
