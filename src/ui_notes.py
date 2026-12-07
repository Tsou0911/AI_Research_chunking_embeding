"""Tab 2 — Ghi chú khoa học; Tab 3 — Tổng hợp nghiên cứu (Synthesis Matrix)."""
from __future__ import annotations

import hashlib
import json
import time
from itertools import product

import pandas as pd
import streamlit as st

from .cache import make_key
from .llm_client import LLMError, user_message
from .models import Note
from .note_generator import enrich_student_note, generate_document_note, generate_idea_note, note_to_markdown
from .synthesis import SynthesisResult, build_matrix, compare, matrix_to_csv, matrix_to_markdown
from .ui_common import Ctx, cache_badge, no_cache_msg

REVIEW = {"ai_draft": "Bản nháp AI", "edited": "Đã chỉnh sửa", "approved": "Đã duyệt", "rejected": "Loại bỏ"}
NOTE_KINDS = {"document": "AI theo bài báo", "idea": "AI theo chủ đề", "student": "Học viên tự viết"}
FOCUSES = ["", "Mục tiêu nghiên cứu", "Phương pháp", "Kết quả", "Hạn chế"]


def _cfg(ctx: Ctx) -> dict:
    return ctx.settings.public()


def _note_cache_key(ctx: Ctx, kind: str, doc_ids: list[str], extra: str) -> tuple[str, str]:
    fp = ctx.corpus_fp(doc_ids)
    return make_key(kind, fp, _cfg(ctx), extra=extra), fp


def _generate(ctx: Ctx, doc_ids: list[str], focuses: list[str]) -> list[str]:
    ready = ctx.processed_docs()
    ids = {m.document_id: m for m in ready}
    bar = st.progress(0.0, text="Bắt đầu…")
    created = []
    existing = {(n.source_references[0], n.focus) for n in ctx.notes.all()
                if n.kind == "document" and len(n.source_references) == 1}
    for i, (d, focus) in enumerate(product(doc_ids, focuses)):
        bar.progress(i / (len(doc_ids) * len(focuses)), text=f"{d} · {focus or 'Tổng quan'}…")
        key, fp = _note_cache_key(ctx, "notes", [d], f"{d}|{focus}" if focus else d)
        try:
            if ctx.live:
                t0 = time.perf_counter()
                note = generate_document_note(d, ids[d].display_title, ctx.mgr.store, ctx.llm, focus=focus)
                ctx.cache.put("notes", key, note.model_dump(), config=_cfg(ctx), corpus_fp=fp,
                              elapsed_s=time.perf_counter() - t0)
            else:
                hit = ctx.cache.get("notes", key)
                if not hit:
                    no_cache_msg(ctx, "notes")
                    st.caption(f"Thiếu cache cho {d}.")
                    continue
                if (d, focus) in existing:
                    st.info(f"{d} · {focus or 'Tổng quan'}: đã có ghi chú.")
                    continue
                note = Note.model_validate({**hit["payload"], "note_id": ""})
                cache_badge(hit)
            created.append(ctx.notes.upsert(note).note_id)
        except LLMError as exc:
            st.error(f"{d}: {user_message(exc)}")
            break
        except ValueError as exc:
            st.error(f"{d}: {exc}")
    bar.empty()
    return created


def _render_manual_note(ctx: Ctx) -> None:
    docs = {m.document_id: m.display_title for m in ctx.mgr.list()}
    if not docs:
        return
    with st.expander("Viết ghi chú của học viên"):
        with st.form("manual_note", clear_on_submit=True):
            doc = st.selectbox("Bài báo", list(docs), format_func=lambda d: f"{d} · {docs[d]}", key="manual_note_doc")
            title = st.text_input("Tiêu đề ghi chú", key="manual_note_title")
            body = st.text_area("Nội dung ghi chú của bạn", key="manual_note_body")
            if st.form_submit_button("Lưu ghi chú của học viên"):
                if title.strip() and body.strip():
                    ctx.notes.upsert(Note(title=title.strip(), kind="student", source_references=[doc],
                                          researcher_comment=body.strip(), review_status="edited"))
                    st.rerun()
                else:
                    st.error("Nhập tiêu đề và nội dung ghi chú.")


def render_notes(ctx: Ctx) -> None:
    ss = st.session_state
    st.subheader("Ghi chú khoa học")
    created = []
    ready = ctx.processed_docs()
    if not ready:
        st.info("Cần xử lý ít nhất một tài liệu ở Tab 1 trước.")
    else:
        titles = {m.document_id: m.display_title for m in ready}
        doc_options = list(titles)
        pick = st.multiselect("Chọn bài báo", doc_options, default=doc_options if len(doc_options) == 1 else [],
                              format_func=lambda d: f"{d} · {titles[d]}", key="note_docs")
        st.caption("Mặc định, mỗi bài báo có một bản ghi chú tổng quan kèm trích dẫn.")
        with st.expander("Tùy chọn tạo ghi chú"):
            selected = st.multiselect("Nội dung cần tách thành ghi chú riêng", FOCUSES, default=[""],
                                      format_func=lambda f: f or "Tổng quan", key="note_focuses")
            topic = st.text_input("Chủ đề cần tìm trong các tài liệu đã chọn ở Tab 1", key="idea_topic")
            if st.button("Tạo ghi chú ý tưởng", disabled=not topic.strip()) and ctx.need_live_ready():
                scope = ss.get("qa_docs") or [m.document_id for m in ready]
                key, fp = _note_cache_key(ctx, "notes_idea", scope, topic.strip() + "|" + ",".join(sorted(scope)))
                try:
                    if ctx.live:
                        emb = ctx.embedder()
                        if emb:
                            t0 = time.perf_counter()
                            n = generate_idea_note(topic.strip(), ctx.mgr.store, emb, ctx.llm, scope,
                                                   ctx.mgr.expected_keys(ctx.settings))
                            ctx.cache.put("notes_idea", key, n.model_dump(), config=_cfg(ctx), corpus_fp=fp,
                                          question=topic.strip(), elapsed_s=time.perf_counter() - t0)
                            created.append(ctx.notes.upsert(n).note_id)
                    else:
                        hit = ctx.cache.get("notes_idea", key)
                        if hit:
                            cache_badge(hit)
                            n = Note.model_validate({**hit["payload"], "note_id": ""})
                            created.append(ctx.notes.upsert(n).note_id)
                        else:
                            no_cache_msg(ctx, "notes_idea")
                except (LLMError, ValueError) as exc:
                    st.error(user_message(exc) if isinstance(exc, LLMError) else str(exc))
        lbl = "Tạo ghi chú bằng AI" if ctx.live else "Nạp ghi chú từ Demo Cache"
        if st.button(lbl, disabled=not pick, type="primary") and ctx.need_live_ready():
            created.extend(_generate(ctx, pick, selected or [""]))
        if created:
            ss["note_filter_doc"] = ""
            ss["note_q"] = ""
            ss["note_tag"] = ""
            ss["note_sel"] = created[-1]
            st.success(f"Đã lưu {len(created)} ghi chú.")

    _render_manual_note(ctx)
    st.divider()
    all_notes = ctx.notes.all()
    if not all_notes:
        st.info("Chưa có ghi chú.")
        return
    tags = sorted({t for n in all_notes for t in n.tags})
    a, b, c = st.columns([3, 2, 2])
    q = a.text_input("Tìm ghi chú", key="note_q")
    tg = b.selectbox("Lọc tag", [""] + tags, key="note_tag")
    doc_ids = sorted({d for note in all_notes for d in note.source_references})
    doc = c.selectbox("Lọc theo bài báo", [""] + doc_ids, format_func=lambda d: d or "Tất cả", key="note_filter_doc")
    found = [note for note in ctx.notes.search(q, tg) if not doc or doc in note.source_references]
    if not found:
        st.warning("Không có ghi chú phù hợp.")
        return
    st.download_button("⬇️ Xuất tất cả ghi chú (Markdown)",
                       "\n\n---\n\n".join(note_to_markdown(n, {m.document_id: m.display_title for m in ctx.mgr.list()},
                                                          {x.note_id: x.title for x in all_notes}) for n in found),
                       file_name="ghi_chu_nghien_cuu.md", mime="text/markdown")
    sel = st.selectbox("Chọn ghi chú", [n.note_id for n in found], key="note_sel",
                       format_func=lambda i: next(f"{n.note_id} · {n.title} · {n.focus or NOTE_KINDS[n.kind]} [{REVIEW[n.review_status]}]"
                                                  f"{' ⚠️' if n.unverified_count else ''}" for n in found if n.note_id == i))
    n = ctx.notes.get(sel)
    st.caption(f"{NOTE_KINDS[n.kind]} · Nguồn: {', '.join(n.source_references)} · Model: {n.model or '—'} · {n.coverage_note}")
    if n.kind == "student" and ctx.live:
        indexed = {m.document_id for m in ready}
        can_search = bool(n.researcher_comment.strip()) and set(n.source_references) <= indexed
        st.caption("Lưu nội dung trước khi yêu cầu AI tìm dẫn chứng. Bài báo cần được xử lý ở Tab 1.")
        if st.button("AI tìm dẫn chứng và bổ sung", disabled=not can_search) and ctx.need_live_ready():
            try:
                emb = ctx.embedder()
                if emb:
                    with st.spinner("Đang tìm dẫn chứng trong bài báo…"):
                        enriched = enrich_student_note(n, ctx.mgr.store, emb, ctx.llm,
                                                       ctx.mgr.expected_keys(ctx.settings))
                        ctx.notes.upsert(enriched)
                    st.rerun()
            except (LLMError, ValueError) as exc:
                st.error(user_message(exc) if isinstance(exc, LLMError) else str(exc))
    if n.unverified_count:
        st.warning(f"{n.unverified_count}/{len(n.evidence)} trích dẫn chưa khớp với đoạn nguồn. "
                   "Xem bảng Bằng chứng để biết từng trích dẫn cần đối chiếu.")
    with st.form(f"note_{sel}"):
        title = st.text_input("Tiêu đề", n.title)
        main = st.text_area("Ý chính (AI tổng hợp)", n.main_idea)
        obj = st.text_area("Mục tiêu nghiên cứu (theo tác giả)", n.research_objective)
        meth = st.text_area("Phương pháp (theo tác giả)", n.methodology)
        find = st.text_area("Kết quả / luận điểm (theo tác giả)", n.findings)
        lim = st.text_area("Hạn chế (tác giả nêu)", n.limitations)
        tg_in = st.text_input("Tag (ngăn cách bằng dấu phẩy)", ", ".join(n.tags))
        others = [x.note_id for x in all_notes if x.note_id != sel]
        rel = st.multiselect("Liên kết tới ghi chú khác", others, default=[r for r in n.related_note_ids if r in others],
                             format_func=lambda i: f"{i} · {next(x.title for x in all_notes if x.note_id == i)}")
        com = st.text_area("Nhận xét của người nghiên cứu (do bạn viết)", n.researcher_comment)
        status = st.selectbox("Trạng thái duyệt", list(REVIEW), index=list(REVIEW).index(n.review_status),
                              format_func=REVIEW.get)
        if st.form_submit_button("Lưu ghi chú", type="primary"):
            changed = (title, main, obj, meth, find, lim) != (n.title, n.main_idea, n.research_objective,
                                                              n.methodology, n.findings, n.limitations)
            n.title, n.main_idea, n.research_objective = title, main, obj
            n.methodology, n.findings, n.limitations = meth, find, lim
            n.tags = [t.strip() for t in tg_in.replace(";", ",").split(",") if t.strip()]
            n.related_note_ids, n.researcher_comment = rel, com
            n.review_status = "edited" if (changed and status == "ai_draft") else status
            ctx.notes.upsert(n)
            st.success("Đã lưu.")
            st.rerun()
    if n.evidence:
        with st.expander(f"Bằng chứng ({len(n.evidence)})", expanded=bool(n.unverified_count)):
            st.dataframe(pd.DataFrame([{"Xác minh": "✅" if e.verified else "⚠️ chưa", "Nhận định": e.claim,
                                        "Trích nguyên văn": e.quote,
                                        "Nguồn": f"[{e.document_id}, trang {e.page}]" if e.document_id else "?"}
                                       for e in n.evidence]), hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Xuất ghi chú này (Markdown)",
                       note_to_markdown(n, {m.document_id: m.display_title for m in ctx.mgr.list()},
                                        {x.note_id: x.title for x in all_notes}),
                       file_name=f"{n.note_id}.md", mime="text/markdown")
    if c2.button("🗑️ Xóa ghi chú này"):
        ctx.notes.delete(sel)
        st.rerun()


def render_synthesis(ctx: Ctx) -> None:
    ss = st.session_state
    st.subheader("Tổng hợp nghiên cứu — Synthesis Matrix")
    df = build_matrix(ctx.notes.all(), ctx.mgr.list())
    if df.empty:
        st.info("Chưa có ghi chú theo từng bài báo. Tạo ở Tab 2 rồi quay lại đây — bảng được dựng tự động từ ghi chú và bằng chứng đã lưu.")
        return
    st.caption("Bảng dựng trực tiếp từ ghi chú (không gọi LLM). ‘Hạn chế’ là hạn chế **do tác giả nêu**; "
               "‘Bằng chứng chưa xác minh’ cho biết số nhận định chưa đối chiếu được với nguồn.")
    st.dataframe(df, hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ CSV", matrix_to_csv(df), file_name="synthesis_matrix.csv", mime="text/csv")
    c2.download_button("⬇️ Markdown", matrix_to_markdown(df), file_name="synthesis_matrix.md", mime="text/markdown")

    st.markdown("#### So sánh điểm chung / khác biệt và câu hỏi nghiên cứu (AI)")
    tbl_hash = hashlib.sha256(df.to_json().encode()).hexdigest()[:12]
    ids = list(dict.fromkeys(df["Mã"]))
    key = make_key("synthesis", ctx.corpus_fp(ids), ctx.settings.public(), extra=tbl_hash)
    lbl = "AI so sánh & đề xuất" if ctx.live else "Nạp so sánh từ Demo Cache"
    if st.button(lbl, disabled=len(ids) < 2, type="primary") and ctx.need_live_ready():
        try:
            if ctx.live:
                t0 = time.perf_counter()
                res, meta = compare(df, ctx.llm)
                ctx.cache.put("synthesis", key, {"result": res.model_dump(), "meta": meta}, config=ctx.settings.public(),
                              corpus_fp=ctx.corpus_fp(ids), elapsed_s=time.perf_counter() - t0)
                ss["syn_view"] = {"result": res.model_dump(), "meta": meta, "cache": None, "key": key}
            else:
                hit = ctx.cache.get("synthesis", key)
                if hit:
                    ss["syn_view"] = {**hit["payload"], "cache": {k: v for k, v in hit.items() if k != "payload"}, "key": key}
                else:
                    no_cache_msg(ctx, "synthesis")
        except (LLMError, ValueError) as exc:
            st.error(user_message(exc) if isinstance(exc, LLMError) else str(exc))
    view = ss.get("syn_view")
    if view and view.get("key") == key:
        if view.get("cache"):
            cache_badge(view["cache"])
        r = SynthesisResult.model_validate(view["result"])
        if view["meta"].get("unknown_doc_ids"):
            st.warning(f"AI nhắc tới mã không có trong bảng: {view['meta']['unknown_doc_ids']} — hãy kiểm tra lại.")
        for title, items in (("Điểm chung (trong các tài liệu đã nạp)", r.common), ("Khác biệt", r.differences),
                             ("Câu hỏi nghiên cứu tiếp theo — *AI đề xuất, không phải hạn chế do tác giả công bố*", r.next_questions)):
            st.markdown(f"**{title}**")
            for it in items:
                st.markdown(f"- {it}")
