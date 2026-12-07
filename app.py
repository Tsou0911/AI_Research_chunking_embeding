"""AI Research Knowledge Assistant — Trợ lý AI quản lý ghi chú và xây dựng bản đồ tri thức nghiên cứu khoa học."""
import streamlit as st

from src.cache import DemoCache
from src.config import PROVIDERS, Settings
from src.document_manager import DocumentManager
from src.hosted import DOWNLOAD_URL, HOSTED_PROVIDERS, HostedSession, hosted_settings
from src.llm_client import LLMError, build_client, user_message
from src.ocr import detect
from src.presets import CHUNK_PRESETS, ENDPOINT_PRESETS, PROVIDER_LABELS
from src.storage import NoteStore, Paths, TripletStore
from src.ui_common import CSS, Ctx
from src import ui_docs, ui_graph, ui_notes, ui_qa

@st.cache_data(ttl=120, show_spinner=False)
def _ocr_status(lang: str, cmd: str):
    return detect(lang, cmd)


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(v)))


def _apply_chunk_preset() -> None:
    ss = st.session_state
    ss["chunk_size"], ss["chunk_overlap"], ss["chunk_strategy"], ss["top_k"], ss["max_ctx"] = CHUNK_PRESETS[ss["chunk_preset"]]


def _apply_endpoint_preset() -> None:
    url = ENDPOINT_PRESETS[st.session_state["endpoint_preset"]]
    if url:
        st.session_state["base_url"] = url


def sidebar(base: Settings, paths: Paths, mgr: DocumentManager, hosted: bool = False) -> Settings:
    ss = st.session_state
    sb = st.sidebar
    ss.setdefault("chunk_size", _clamp(base.chunk_size, 100, 10000))
    ss.setdefault("chunk_overlap", _clamp(base.chunk_overlap, 0, 5000))
    ss.setdefault("chunk_strategy", base.chunk_strategy if base.chunk_strategy in ("paragraph", "fixed") else "paragraph")
    ss.setdefault("top_k", _clamp(base.top_k, 1, 20))
    ss.setdefault("max_ctx", _clamp(base.max_context_chars, 1000, 30000))
    ss.setdefault("graph_hops", base.graph_hops if base.graph_hops in (1, 2, 3) else 2)
    ss.setdefault("ocr_engine", base.ocr_engine if base.ocr_engine in ("tesseract", "none") else "tesseract")
    ss.setdefault("ocr_lang", base.ocr_lang)
    ss.setdefault("ocr_dpi", _clamp(base.ocr_dpi, 72, 600))
    ss.setdefault("tesseract_cmd", base.tesseract_cmd)
    ss.setdefault("base_url", base.openai_base_url or ENDPOINT_PRESETS["Ollama (chạy local, miễn phí)"])

    sb.title("⚙️ Cấu hình")
    # ---------------- LLM ----------------
    sb.markdown("**1. Mô hình ngôn ngữ (LLM)**")
    providers = HOSTED_PROVIDERS if hosted else PROVIDERS
    provider = sb.selectbox("Provider", providers, index=providers.index(base.provider), key="provider",
                            format_func=PROVIDER_LABELS.get)
    base_url = ""
    if provider == "openai_compat":
        sb.selectbox("Endpoint có sẵn", list(ENDPOINT_PRESETS), key="endpoint_preset", on_change=_apply_endpoint_preset)
        base_url = sb.text_input("Base URL", key="base_url", help="Địa chỉ API chuẩn OpenAI, kết thúc bằng /v1")
        if "localhost" in base_url or "127.0.0.1" in base_url:
            sb.caption("Ollama: chạy `ollama serve` và `ollama pull <model>` trước, rồi bấm *Lấy DS model*. Không cần API key.")
    env_key = {"groq": base.groq_api_key, "gemini": base.gemini_api_key}.get(provider, base.openai_api_key)
    env_model = {"groq": base.groq_model, "gemini": base.gemini_model}.get(provider, base.openai_model)
    key_label = "API key" if provider != "openai_compat" else "API key (bỏ trống nếu server local)"
    api_key = sb.text_input(key_label, type="password", key=f"api_key_{provider}",
                            help=("Chỉ giữ trong phiên làm việc." if hosted else
                                  "Chỉ giữ trong phiên làm việc. Để trống = dùng key trong .env."))
    if env_key and not api_key:
        sb.caption("Đang dùng key từ .env")
    elif api_key:
        sb.caption("Key nhập từ giao diện (chỉ trong phiên)")
    elif provider != "openai_compat":
        sb.caption("⚠️ Chưa có API key")
    model = sb.text_input("Model ID", value=env_model, key=f"model_{provider}",
                          help="Nhập Model ID hiện hành của nhà cung cấp, hoặc bấm ‘Lấy DS model’ để chọn.")
    s = base.with_session_key(provider, api_key, model, base_url)
    listed = ss.get("models", {}).get(provider)
    if listed:
        chosen = sb.selectbox("Chọn từ danh sách model", [""] + listed, key=f"pick_{provider}")
        if chosen:
            s = base.with_session_key(provider, api_key, chosen, base_url)
    b1, b2 = sb.columns(2)
    if b1.button("Kiểm tra kết nối"):
        with st.spinner("Đang kiểm tra…"):
            ok, msg = build_client(s).test_connection()
        ss["conn"] = (ok, msg, provider)
    if b2.button("Lấy DS model"):
        try:
            with st.spinner("Đang lấy danh sách…"):
                ss.setdefault("models", {})[provider] = build_client(s).list_models()
            st.rerun()
        except LLMError as exc:
            ss["conn"] = (False, user_message(exc), provider)
    conn = ss.get("conn")
    if conn and conn[2] == provider:
        (sb.success if conn[0] else sb.error)(conn[1])
    else:
        sb.caption("Trạng thái kết nối: chưa kiểm tra")

    # ---------------- Chunking / truy xuất ----------------
    sb.divider()
    sb.markdown("**2. Chunking & truy xuất**")
    sb.selectbox("Cấu hình nhanh", list(CHUNK_PRESETS), key="chunk_preset", on_change=_apply_chunk_preset,
                 help="Chỉ điền sẵn các ô bên dưới; bạn vẫn chỉnh tay được. Đổi chunk size/overlap cần xử lý lại tài liệu.")
    c1, c2 = sb.columns(2)
    size = c1.number_input("Chunk size (ký tự)", 100, 10000, step=100, key="chunk_size")
    overlap = c2.number_input("Overlap (ký tự)", 0, 5000, step=10, key="chunk_overlap")
    strat = sb.selectbox("Chiến lược chunk", ["paragraph", "fixed"], key="chunk_strategy",
                         format_func=lambda x: {"paragraph": "Theo đoạn văn", "fixed": "Cửa sổ cố định"}[x])
    c3, c4 = sb.columns(2)
    top_k = c3.number_input("Top-K", 1, 20, key="top_k")
    hops = c4.selectbox("Graph hops", [1, 2, 3], key="graph_hops")
    ctxc = sb.number_input("Ngân sách ngữ cảnh (ký tự)", 1000, 30000, step=500, key="max_ctx",
                           help="Giới hạn ngữ cảnh đưa vào LLM — dùng chung cho Flat RAG và GraphRAG để so sánh công bằng.")
    with sb.expander("Embedding (local)"):
        st.text_input("Embedding model", base.embedding_model, disabled=True)
        backend = st.selectbox("Backend", ["sentence-transformers", "hash"],
                               index=0 if base.embedding_backend != "hash" else 1, key="emb_backend",
                               help="‘hash’ chỉ để chạy thử offline/test — không có ngữ nghĩa thật.")
        if backend == "hash":
            st.warning("Embedding băm (chỉ từ vựng): không dùng để đánh giá chất lượng retrieval.")
    with sb.expander("OCR cho PDF scan / ảnh"):
        st.selectbox("Engine OCR", ["tesseract", "none"], key="ocr_engine",
                     format_func=lambda x: {"tesseract": "Tesseract (chạy local)", "none": "Tắt OCR"}[x],
                     help="Tự động OCR các trang PDF không có lớp văn bản và mọi ảnh tải lên.")
        st.text_input("Ngôn ngữ OCR", key="ocr_lang", help="Mã Tesseract, nối bằng +. Vd: vie+eng (Việt + Anh), vie, eng.")
        st.number_input("DPI khi render trang", 72, 600, step=50, key="ocr_dpi",
                        help="Cao hơn = chính xác hơn nhưng chậm hơn. 200–300 thường đủ.")
        if not hosted:
            st.text_input("Đường dẫn tesseract (nếu không có trong PATH)", key="tesseract_cmd",
                          placeholder=r"C:\Program Files\Tesseract-OCR\tesseract.exe")
        if ss["ocr_engine"] == "tesseract":
            ss["ocr_status"] = _ocr_status(ss["ocr_lang"].strip() or "vie+eng", ss["tesseract_cmd"].strip())
            (st.success if ss["ocr_status"].available else st.warning)(ss["ocr_status"].message)
        else:
            ss["ocr_status"] = None
            st.caption("OCR đang tắt: PDF scan sẽ ở trạng thái *Cần OCR*.")
    backend = ss.get("emb_backend", "sentence-transformers" if base.embedding_backend != "hash" else "hash")

    # ---------------- Chế độ ----------------
    sb.divider()
    sb.markdown("**3. Chế độ chạy**")
    mode = sb.radio("Chế độ", ["Live", "Demo Cache"], horizontal=True, label_visibility="collapsed",
                    help="Live: gọi LLM thật. Demo Cache: nạp lại kết quả thật đã lưu, không gọi API.")
    s.embedding_backend, s.chunk_size, s.chunk_overlap, s.chunk_strategy = backend, int(size), int(overlap), strat
    s.top_k, s.graph_hops, s.max_context_chars = int(top_k), int(hops), int(ctxc)
    s.ocr_engine, s.ocr_lang = ss["ocr_engine"], (ss["ocr_lang"].strip() or "vie+eng")
    s.ocr_dpi, s.tesseract_cmd = int(ss["ocr_dpi"]), ss["tesseract_cmd"].strip()
    s.mode = "live" if mode == "Live" else "demo_cache"
    for p in s.problems():
        sb.error(p)

    sb.divider()
    docs = mgr.list()
    ready = [d for d in docs if mgr.index_state(d, s) == "current"]
    stale = [d for d in docs if mgr.index_state(d, s) == "stale"]
    sb.markdown("**Trạng thái hệ thống**")
    sb.caption(f"Tài liệu: {len(docs)} (index hợp lệ: {len(ready)}"
               + (f", lỗi thời: {len(stale)}" if stale else "") + ")")
    sb.caption(f"Ghi chú: {len(NoteStore(paths).all())} · Bộ ba đồ thị: {len(TripletStore(paths).load()[0])} · "
               f"Mục cache: {len(DemoCache(paths).list())}")
    sb.caption(f"Chế độ: {mode}" + ("" if mode == "Demo Cache" else f" · {s.provider}/{s.model or 'chưa chọn model'}"))
    return s


def main(hosted: bool = False) -> None:
    st.set_page_config(page_title="AI Research Knowledge Assistant", page_icon="🧭", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    ss = st.session_state
    if "base" not in ss:
        base = Settings.from_env()
        ss["base"] = hosted_settings(base) if hosted else base
    if hosted:
        if "hosted_session" not in ss:
            ss["hosted_session"] = HostedSession()
        paths = ss["hosted_session"].paths
    else:
        paths = Paths()
    mgr = DocumentManager(paths)
    settings = sidebar(ss["base"], paths, mgr, hosted=hosted)
    ctx = Ctx(settings, paths, mgr, NoteStore(paths), TripletStore(paths), DemoCache(paths), build_client(settings))
    st.title("🧭 AI Research Knowledge Assistant")
    st.caption("Trợ lý AI quản lý ghi chú và xây dựng bản đồ tri thức nghiên cứu khoa học")
    if hosted:
        st.info("Tài liệu trên web được xử lý trên máy chủ và lưu tạm theo phiên. "
                "Hãy xuất kết quả trước khi đóng phiên. Khi dùng AI, đoạn trích liên quan "
                "được gửi tới nhà cung cấp bạn chọn. Với tài liệu bí mật, dùng bản Windows với Ollama trên máy.")
        st.link_button("Tải bản Windows", DOWNLOAD_URL)
    if settings.mode == "demo_cache":
        st.info("Chế độ **Demo Cache**: chỉ hiển thị kết quả thật đã lưu từ lần chạy Live; không gọi LLM API.")
    t1, t2, t3, t4, t5 = st.tabs(["📚 Quản lý tài liệu", "📝 Ghi chú khoa học", "📊 Tổng hợp nghiên cứu",
                                  "🕸️ Bản đồ tri thức", "💬 RAG và GraphRAG"])
    with t1:
        ui_docs.render(ctx)
    with t2:
        ui_notes.render_notes(ctx)
    with t3:
        ui_notes.render_synthesis(ctx)
    with t4:
        ui_graph.render(ctx)
    with t5:
        ui_qa.render(ctx)


if __name__ == "__main__":
    main()
