"""Tab 4 — Bản đồ tri thức (Knowledge Graph)."""
from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from .cache import make_key
from .graph_builder import (build_graph, edges_table, extract_triplets, filter_graph, is_useful_chunk,
                            render_pyvis, save_graph_json)
from .llm_client import FATAL, LLMError, user_message
from .models import Triplet
from .ui_common import Ctx, cache_badge, no_cache_msg, progress_cb, show_html


def _sample(chunks, n):
    if len(chunks) <= n:
        return chunks
    step = len(chunks) / n
    return [chunks[int(i * step)] for i in range(n)]


def _save(ctx: Ctx, doc_ids: list[str], new: list[Triplet], stats: dict) -> None:
    old, _ = ctx.trips.load()
    ctx.trips.save([t for t in old if t.document_id not in doc_ids] + new, stats)
    save_graph_json(build_graph(ctx.trips.load()[0]), ctx.paths)


def render(ctx: Ctx) -> None:
    ss = st.session_state
    st.subheader("Bản đồ tri thức")
    st.caption("Thực thể và quan hệ do LLM trích xuất tự do (không ontology). Mỗi quan hệ chỉ được giữ khi câu bằng chứng "
               "xuất hiện nguyên văn trong chunk nguồn.")
    ready = ctx.processed_docs()
    if ready:
        fmt = lambda i: f"{i} — {ctx.mgr.get(i).display_title}"
        c1, c2 = st.columns([3, 1])
        docs = c1.multiselect("Tài liệu dùng để xây đồ thị", [m.document_id for m in ready], default=[m.document_id for m in ready],
                              format_func=fmt, key="graph_docs")
        max_chunks = c2.number_input("Số chunk tối đa / tài liệu", 5, 300, 40, step=5, key="graph_maxc",
                                     help="Lấy đều trong tài liệu; mỗi chunk = 1 lần gọi LLM")
        extra = f"{sorted(docs)}|{max_chunks}"
        key = make_key("graph", ctx.corpus_fp(docs), ctx.settings.public(), extra=extra)
        lbl = "Xây dựng Knowledge Graph bằng AI" if ctx.live else "Nạp Knowledge Graph từ Demo Cache"
        if st.button(lbl, type="primary", disabled=not docs) and ctx.need_live_ready():
            try:
                if ctx.live:
                    chunks = []
                    for d in docs:
                        useful = [c for c in ctx.mgr.store.chunks(d) if is_useful_chunk(c)]
                        chunks.extend(_sample(useful, int(max_chunks)))
                    if not chunks:
                        st.error("Không có chunk phù hợp để trích xuất.")
                    else:
                        bar = st.progress(0.0, text="Bắt đầu…")
                        t0 = time.perf_counter()
                        trips, stats = extract_triplets(chunks, ctx.llm, progress_cb(bar))
                        stats["documents"] = docs
                        _save(ctx, docs, trips, stats)
                        ctx.cache.put("graph", key, {"triplets": [t.model_dump() for t in trips], "stats": stats},
                                      config=ctx.settings.public(), corpus_fp=ctx.corpus_fp(docs),
                                      elapsed_s=time.perf_counter() - t0)
                        st.rerun()
                else:
                    hit = ctx.cache.get("graph", key)
                    if hit:
                        _save(ctx, docs, [Triplet.model_validate(t) for t in hit["payload"]["triplets"]], hit["payload"]["stats"])
                        ss["graph_cache"] = {k: v for k, v in hit.items() if k != "payload"}
                        st.rerun()
                    else:
                        no_cache_msg(ctx, "graph")
            except FATAL as exc:
                st.error(user_message(exc))
            except LLMError as exc:
                st.error(user_message(exc))
    if ss.get("graph_cache") and not ctx.live:
        cache_badge(ss["graph_cache"])

    triplets, stats = ctx.trips.load()
    if not triplets:
        st.info("Chưa có đồ thị. " + ("Chạy xây dựng ở trên." if ready else "Cần xử lý tài liệu ở Tab 1 trước."))
        return
    g = build_graph(triplets)
    m1, m2, m3 = st.columns(3)
    m1.metric("Node (thực thể)", g.number_of_nodes())
    m2.metric("Edge (quan hệ)", g.number_of_edges())
    m3.metric("Bằng chứng", sum(len(d["evidences"]) for *_, d in g.edges(keys=True, data=True)))
    if stats:
        with st.expander("Thống kê trích xuất (số liệu thực tế của lần chạy)"):
            st.json(stats)

    st.markdown("#### Lọc & khám phá")
    doc_opts = sorted({d for _, dd in g.nodes(data="doc_ids") for d in dd})
    f1, f2, f3 = st.columns(3)
    fdocs = f1.multiselect("Lọc theo tài liệu", doc_opts, default=doc_opts, key="g_docs")
    fent = f2.text_input("Tìm thực thể", key="g_ent")
    frel = f3.text_input("Tìm theo quan hệ", key="g_rel")
    sub = filter_graph(g, set(fdocs), fent, frel)
    labels = {n: sub.nodes[n]["label"] for n in sub.nodes}
    focus = st.selectbox("Chọn một thực thể để xem lân cận 1 hop", [""] + sorted(labels, key=lambda n: labels[n].casefold()),
                         format_func=lambda n: labels.get(n, "— toàn bộ đồ thị đã lọc —"), key="g_focus")
    if focus and focus in sub:
        inc = [(u, v, k) for u, v, k in sub.edges(keys=True) if focus in (u, v)]
        sub = sub.edge_subgraph(inc).copy()
    st.caption(f"Đang hiển thị: {sub.number_of_nodes()} node, {sub.number_of_edges()} edge "
               f"(toàn bộ đồ thị: {g.number_of_nodes()} node, {g.number_of_edges()} edge). Cuộn để zoom, kéo để di chuyển, rê chuột để xem bằng chứng.")
    if sub.number_of_edges():
        show_html(render_pyvis(sub), 680)
    else:
        st.warning("Không có quan hệ nào khớp bộ lọc.")

    st.markdown("#### Quan hệ & bằng chứng")
    rows = edges_table(sub)
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        pick = st.selectbox("Xem đoạn nguồn của một bằng chứng", range(len(rows)),
                            format_func=lambda i: f"{rows[i]['Chủ thể']} —[{rows[i]['Quan hệ']}]→ {rows[i]['Đối tượng']} "
                                                 f"[{rows[i]['Tài liệu']}, trang {rows[i]['Trang']}]", key="g_ev")
        r = rows[pick]
        chunk = ctx.mgr.store.chunk_lookup([r["Tài liệu"]]).get(r["Chunk"])
        st.markdown(f"**Bằng chứng:** “{r['Bằng chứng']}” — [{r['Tài liệu']}, trang {r['Trang']}] (chunk {r['Chunk']})")
        if chunk:
            with st.expander("Toàn văn chunk nguồn"):
                st.write(chunk.text)
        pdf = ctx.mgr.pdf_path(r["Tài liệu"])
        if pdf.exists():
            st.download_button(f"⬇️ Mở PDF gốc {r['Tài liệu']} (xem trang {r['Trang']})", pdf.read_bytes(),
                               file_name=ctx.mgr.get(r["Tài liệu"]).filename, mime="application/pdf", key="g_pdf")
