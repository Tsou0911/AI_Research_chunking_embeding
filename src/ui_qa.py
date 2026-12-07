"""Tab 5 — Flat RAG, GraphRAG và so sánh."""
from __future__ import annotations

import json
import time

import streamlit as st

from .cache import make_key
from .graph_builder import build_graph
from .graphrag import graph_rag
from .llm_client import LLMError, user_message
from .rag import RAGResult, flat_rag
from .ui_common import Ctx, cache_badge, no_cache_msg

METHODS = ["Flat RAG", "GraphRAG", "So sánh cả hai"]


def _config(ctx: Ctx, hybrid: bool, docs: list[str]) -> dict:
    return {**ctx.settings.public(), "hybrid_vector_k": 2 if hybrid else 0, "docs": sorted(docs)}


def _run_one(ctx: Ctx, kind: str, question: str, docs: list[str], hybrid: bool,
             flat_result: RAGResult | None = None):
    """Trả (result_dict | None, cache_info | None)."""
    cfg = _config(ctx, hybrid, docs)
    extra = ctx.graph_fp() if kind == "graphrag" else ""
    fp = ctx.corpus_fp(docs)
    key = make_key(kind, fp, cfg, question, extra=extra)
    if not ctx.live:
        hit = ctx.cache.get(kind, key)
        if not hit:
            return None, "missing"
        return hit["payload"], {k: v for k, v in hit.items() if k != "payload"}
    emb = ctx.embedder()
    if emb is None:
        return None, "error"
    s = ctx.settings
    ek = ctx.mgr.expected_keys(s)
    t0 = time.perf_counter()
    if kind == "rag":
        res = flat_rag(question, store=ctx.mgr.store, embedder=emb, llm=ctx.llm, doc_ids=docs, expected_keys=ek,
                       top_k=s.top_k, max_context_chars=s.max_context_chars)
    else:
        triplets, _ = ctx.trips.load()
        res = graph_rag(question, graph=build_graph(triplets), store=ctx.mgr.store, embedder=emb, llm=ctx.llm,
                        doc_ids=docs, expected_keys=ek, top_k=s.top_k, hops=s.graph_hops,
                        max_context_chars=s.max_context_chars, hybrid_vector_k=2 if hybrid else 0,
                        flat_result=flat_result)
    payload = res.to_dict()
    ctx.cache.put(kind, key, payload, config=cfg, corpus_fp=fp, question=question, elapsed_s=time.perf_counter() - t0)
    return payload, None


def _show(ctx: Ctx, r: dict, info: dict | None) -> None:
    st.markdown(f"##### {r['method']}")
    if info:
        cache_badge(info)
    for w in r.get("warnings", []):
        st.warning(w)
    if r["trace"].get("fallback"):
        st.warning(f"Fallback sang Flat RAG: {r['trace'].get('fallback_reason')}")
    if r["trace"].get("reused_flat_result"):
        st.caption("Dùng chung câu trả lời và số đo của lượt Flat RAG.")
    if r["trace"].get("expanded_retrieval"):
        st.caption("Đã mở rộng truy xuất sau khi lượt đầu thiếu thông tin.")
    st.markdown(r["answer"])
    if r["invalid_citations"]:
        st.error(f"Đã loại {len(r['invalid_citations'])} citation không có trong ngữ cảnh: "
                 + ", ".join(f"[{d}, trang {p}]" for d, p in r["invalid_citations"]))
    tok = (f"{r['input_tokens']} / {r['output_tokens']}" if r["input_tokens"] is not None else "API không cung cấp")
    c1, c2, c3 = st.columns(3)
    c1.metric("Truy xuất (s)", f"{r['retrieval_s']:.3f}")
    c2.metric("Sinh câu trả lời (s)", f"{r['generation_s']:.2f}")
    c3.metric("Context (ký tự)", r["context_chars"])
    st.caption(f"Token vào/ra: {tok} · Model: {r['model'] or '—'}")
    tr = r["trace"]
    if tr.get("seed_entities"):
        st.markdown("**Seed entities:** " + ", ".join(f"{s['label']} ({s['method']}, {s['score']})" for s in tr["seed_entities"]))
        st.caption(f"Quan hệ truy xuất: {len(tr['retrieved_edges'])} · Node: {len(tr['retrieved_nodes'])} · "
                   f"Hop đã mở rộng: {tr['graph_hops']}/{tr['hops_requested']}")
    with st.expander(f"Đoạn văn bản truy xuất ({len(r['retrieved'])})"):
        for x in r["retrieved"]:
            st.markdown(f"**[{x['document_id']}, trang {x['page']}]** · chunk `{x['chunk_id']}` · điểm {x['score']} · {x['origin']}")
            st.write(x["text"])
    if tr.get("retrieved_edges"):
        with st.expander(f"Quan hệ đồ thị đã duyệt ({len(tr['retrieved_edges'])})"):
            st.dataframe(tr["retrieved_edges"], hide_index=True, width="stretch")
    with st.expander("Retrieval Trace (JSON)"):
        st.json(tr)
    for d in sorted({x["document_id"] for x in r["retrieved"]}):
        pdf = ctx.mgr.pdf_path(d)
        if pdf.exists():
            st.download_button(f"⬇️ Mở PDF gốc {d}", pdf.read_bytes(), file_name=ctx.mgr.get(d).filename,
                               mime="application/pdf", key=f"pdf_{r['method']}_{d}")


def render(ctx: Ctx) -> None:
    ss = st.session_state
    st.subheader("Hỏi đáp: Flat RAG và GraphRAG")
    st.caption("GraphRAG ở đây là **Lightweight GraphRAG / Graph-enhanced RAG** (local graph retrieval), không phải Microsoft GraphRAG. "
               "Hai phương pháp dùng cùng corpus, LLM, phạm vi tài liệu, ngân sách ngữ cảnh và quy tắc citation. "
               "Ứng dụng không kết luận phương pháp nào tốt hơn — chỉ hiển thị số đo thực tế.")
    docs = ss.get("qa_docs", [])
    if not docs:
        st.info("Chọn tài liệu đã xử lý ở Tab 1 (mục ‘Tài liệu được dùng khi hỏi đáp’).")
        return
    triplets, _ = ctx.trips.load()
    st.caption(f"Phạm vi: {', '.join(docs)} · Top-K = {ctx.settings.top_k} · Graph hops = {ctx.settings.graph_hops} · "
               f"Ngân sách ngữ cảnh = {ctx.settings.max_context_chars} ký tự · Graph: {len(triplets)} bộ ba")
    question = st.text_area("Câu hỏi", key="qa_question", height=80)
    c1, c2 = st.columns([2, 3])
    method = c1.radio("Phương pháp", METHODS, horizontal=True, key="qa_method")
    hybrid = c2.checkbox("GraphRAG: bổ sung 2 chunk từ vector retrieval", value=True, key="qa_hybrid",
                         help="Chunk bổ sung được gắn nhãn ‘vector-bổ-sung’ trong trace; chunk từ graph luôn được ưu tiên.")
    need_graph = method != "Flat RAG"
    if need_graph and not triplets:
        st.warning("Chưa có Knowledge Graph (Tab 4). GraphRAG sẽ tự fallback sang Flat RAG và ghi rõ.")
    if st.button("Chạy" if ctx.live else "Xem kết quả từ Demo Cache", type="primary", disabled=not question.strip()):
        if ctx.need_live_ready():
            out = []
            try:
                with st.spinner("Đang xử lý…"):
                    kinds = {"Flat RAG": ["rag"], "GraphRAG": ["graphrag"], "So sánh cả hai": ["rag", "graphrag"]}[method]
                    flat_result = None
                    for k in kinds:
                        result, info = _run_one(ctx, k, question.strip(), docs, hybrid, flat_result)
                        out.append((result, info))
                        if k == "rag" and ctx.live and result is not None:
                            flat_result = RAGResult(**result)
                ss["qa_view"] = {"q": question.strip(), "out": out, "method": method}
            except LLMError as exc:
                st.error(user_message(exc))
    view = ss.get("qa_view")
    if not view:
        return
    st.markdown(f"**Câu hỏi:** {view['q']}")
    if len(view["out"]) == 2:
        cols = st.columns(2)
        for col, (r, info) in zip(cols, view["out"]):
            with col:
                if r is None:
                    no_cache_msg(ctx, "rag", "graphrag") if info == "missing" else None
                else:
                    _show(ctx, r, info if isinstance(info, dict) else None)
    else:
        r, info = view["out"][0]
        if r is None:
            no_cache_msg(ctx, "rag", "graphrag") if info == "missing" else None
        else:
            _show(ctx, r, info if isinstance(info, dict) else None)
