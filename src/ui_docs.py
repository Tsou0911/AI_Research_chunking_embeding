"""Tab 1 — Quản lý tài liệu."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .ingestion import IMAGE_EXTS
from .ui_common import Ctx, progress_cb

STATUS = {"uploaded": "Chưa xử lý", "processed": "Đã xử lý", "needs_ocr": "Cần OCR", "error": "Lỗi"}
INDEX = {"current": "✅ hợp lệ", "stale": "⚠️ lỗi thời (cấu hình đổi)", "none": "—"}


def _split(text: str) -> list[str]:
    return [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]


def quick_start(ctx: Ctx) -> None:
    """Checklist 3 bước cho người dùng mới."""
    s, docs = ctx.settings, ctx.mgr.list()
    llm_ok = (not ctx.live) or ((s.api_key or not s.needs_key) and bool(s.model)
                                and (s.provider != "openai_compat" or bool(s.openai_base_url)))
    ready = ctx.processed_docs()
    mark = lambda ok: "✅" if ok else "⬜"
    with st.expander("🚀 Bắt đầu nhanh (3 bước)", expanded=not (llm_ok and ready)):
        st.markdown(
            f"{mark(llm_ok)} **Bước 1 — Chọn LLM** ở Sidebar: provider → API key (hoặc Base URL nếu dùng Ollama) → Model ID → *Kiểm tra kết nối*. "
            "Chỉ muốn xem lại kết quả đã chạy? Chọn chế độ *Demo Cache*.\n\n"
            f"{mark(bool(docs))} **Bước 2 — Tải PDF** (có lớp văn bản) ở ngay bên dưới.\n\n"
            f"{mark(bool(ready))} **Bước 3 — Bấm ‘Xử lý’** để tạo chunk + embedding, rồi sang Tab 2–5. "
            "Chỉnh chunk size / Top-K nhanh bằng mục *Cấu hình nhanh* ở Sidebar.")


def render(ctx: Ctx) -> None:
    ss = st.session_state
    st.subheader("Quản lý tài liệu")
    for kind, msg in ss.pop("flash", []):
        getattr(st, kind)(msg)

    quick_start(ctx)
    ss.setdefault("uploader_n", 0)
    files = st.file_uploader("Tải lên PDF hoặc ảnh chụp/scan trang tài liệu (png, jpg, tif, webp, bmp)",
                             type=["pdf", "png", "jpg", "jpeg", "tif", "tiff", "webp", "bmp"],
                             accept_multiple_files=True, key=f"uploader_{ss.uploader_n}")
    imgs = [f for f in files if f.name.lower().endswith(IMAGE_EXTS)]
    merge = False
    if imgs:
        merge = st.checkbox(f"Gộp {len(imgs)} ảnh thành MỘT tài liệu (mỗi ảnh = một trang, theo thứ tự tên tệp)",
                            value=len(imgs) > 1, key="merge_images",
                            help="Dùng khi các ảnh là các trang của cùng một bài báo. Bỏ chọn để mỗi ảnh là một tài liệu riêng.")
        if not ctx.settings.ocr_enabled:
            st.warning("OCR đang tắt — ảnh sẽ được lưu nhưng chưa đọc được chữ. Bật OCR ở Sidebar (mục *OCR cho PDF scan / ảnh*).")
        elif ss.get("ocr_status") and not ss["ocr_status"].available:
            st.warning("OCR chưa sẵn sàng: " + ss["ocr_status"].message)
    if st.button("Thêm vào thư viện", disabled=not files, type="primary"):
        flash = []
        for f in files:
            if f.name.lower().endswith(IMAGE_EXTS):
                continue
            meta, dup = ctx.mgr.add_pdf(f.name, f.getvalue())
            if dup:
                flash.append(("warning", f"“{f.name}” trùng nội dung (SHA-256) với {meta.document_id} — không thêm lại."))
            elif meta.ingestion_status == "error":
                flash.append(("error", f"“{f.name}”: {meta.error}"))
            else:
                flash.append(("success", f"Đã thêm “{f.name}” → {meta.document_id} ({meta.page_count} trang)."))
        if imgs:
            try:
                for meta, dup in ctx.mgr.add_images([(f.name, f.getvalue()) for f in imgs], merge=merge,
                                                    dpi=ctx.settings.ocr_dpi):
                    if dup:
                        flash.append(("warning", f"Ảnh trùng nội dung (SHA-256) với {meta.document_id} — không thêm lại."))
                    else:
                        flash.append(("success", f"Đã thêm ảnh → {meta.document_id} ({meta.page_count} trang). Bấm ‘Xử lý’ để OCR + tạo chunk."))
            except ValueError as exc:
                flash.append(("error", str(exc)))
        ss.flash = flash
        ss.uploader_n += 1
        st.rerun()

    docs = ctx.mgr.list()
    if not docs:
        st.info("Chưa có tài liệu. Hãy tải lên PDF để bắt đầu.")
        return

    ocr_ok = bool(ss.get("ocr_status") and ss["ocr_status"].available)
    pending = [d for d in docs if ctx.mgr.index_state(d, ctx.settings) != "current"
               and (d.ingestion_status != "needs_ocr" or ocr_ok)]
    if pending:
        st.warning(f"{len(pending)} tài liệu chưa có index hợp lệ với cấu hình hiện tại: "
                   + ", ".join(d.document_id for d in pending))
        if st.button(f"Xử lý {len(pending)} tài liệu (chunk + embedding)", type="primary"):
            emb = ctx.embedder()
            if emb:
                bar = st.progress(0.0, text="Bắt đầu…")
                for i, d in enumerate(pending):
                    ctx.mgr.process(d.document_id, emb, ctx.settings,
                                    progress=lambda f, m, i=i: bar.progress((i + f) / len(pending), text=m))
                bar.progress(1.0, text="Hoàn tất")
                st.rerun()

    c1, c2 = st.columns([3, 2])
    query = c1.text_input("Tìm tài liệu (tên, tác giả, năm, tag…)", key="doc_query")
    tags = c2.multiselect("Lọc theo tag", ctx.mgr.all_tags(), key="doc_tags")
    shown = ctx.mgr.search(query, tags)
    st.dataframe(pd.DataFrame([{
        "Mã": d.document_id, "Tên tài liệu": d.display_title, "Tác giả": "; ".join(d.authors), "Năm": d.year or "",
        "Số trang": d.page_count, "Số chunk": d.chunk_count, "Trạng thái": STATUS[d.ingestion_status],
        "OCR": (f"{len(d.ocr_pages)} trang" + (f" · {d.ocr_confidence}%" if d.ocr_confidence is not None else "")) if d.ocr_pages else "",
        "Index": INDEX[ctx.mgr.index_state(d, ctx.settings)], "Tag": ", ".join(d.tags)} for d in shown]),
        width="stretch", hide_index=True)

    ready = [d.document_id for d in ctx.processed_docs()]
    ss["qa_docs"] = [x for x in ss.get("qa_docs", ready) if x in ready]
    st.multiselect("Tài liệu được dùng khi hỏi đáp / ghi chú theo ý tưởng", ready, key="qa_docs",
                   format_func=lambda i: f"{i} — {ctx.mgr.get(i).display_title}")

    st.divider()
    st.markdown("#### Chi tiết & metadata")
    sel = st.selectbox("Chọn tài liệu", [d.document_id for d in docs],
                       format_func=lambda i: f"{i} — {ctx.mgr.get(i).display_title}", key="doc_detail")
    d = ctx.mgr.get(sel)
    if d.error:
        (st.error if d.ingestion_status in ("error", "needs_ocr") else st.warning)(d.error)
    if d.ocr_pages:
        low = d.ocr_confidence is not None and d.ocr_confidence < 60
        (st.warning if low else st.info)(
            f"Văn bản các trang {d.ocr_pages} do **OCR** tạo ra (độ tin cậy trung bình "
            f"{d.ocr_confidence if d.ocr_confidence is not None else '?'}%). OCR có thể sai dấu/ký tự — "
            "kiểm tra bên dưới trước khi dùng cho ghi chú và trích dẫn.")
        with st.expander("Kiểm tra văn bản OCR"):
            pg = st.selectbox("Trang", d.ocr_pages, key=f"ocr_pg_{sel}")
            st.text("\n\n".join(c.text for c in ctx.mgr.store.chunks(sel) if c.page == pg) or "(không có chunk cho trang này)")
    st.caption(f"Tệp: {d.filename} · SHA-256: {d.file_hash[:16]}… · Thêm lúc: {d.added_at}")
    st.caption("Metadata chỉ lấy từ PDF nếu có; thông tin thiếu hãy bổ sung thủ công (hệ thống không tự suy đoán).")
    with st.form(f"meta_{sel}"):
        title = st.text_input("Tiêu đề", d.title)
        authors = st.text_input("Tác giả (ngăn cách bằng dấu phẩy hoặc ;)", "; ".join(d.authors))
        a, b = st.columns(2)
        year = a.number_input("Năm (0 = để trống)", 0, 2100, d.year or 0, step=1)
        doi = b.text_input("DOI", d.doi)
        source = st.text_input("Nguồn (tạp chí / hội thảo)", d.source)
        tg = st.text_input("Tag (ngăn cách bằng dấu phẩy)", ", ".join(d.tags))
        if st.form_submit_button("Lưu metadata", type="primary"):
            ctx.mgr.update_meta(sel, title=title.strip(), authors=_split(authors), year=int(year) or None,
                                doi=doi.strip(), source=source.strip(), tags=_split(tg))
            st.success("Đã lưu.")
            st.rerun()

    c1, c2, c3 = st.columns(3)
    pdf = ctx.mgr.pdf_path(sel)
    if pdf.exists():
        fname = d.filename if d.filename.lower().endswith(".pdf") else d.filename.rsplit(".", 1)[0] + ".pdf"
        c1.download_button("⬇️ Tải PDF gốc" if d.source_type == "pdf" else "⬇️ Tải PDF (tạo từ ảnh)",
                           pdf.read_bytes(), file_name=fname, mime="application/pdf")
    if c2.button("Xử lý lại (buộc)", help="Chunk + embedding lại, bỏ qua cache"):
        emb = ctx.embedder()
        if emb:
            bar = st.progress(0.0)
            ctx.mgr.process(sel, emb, ctx.settings, progress=progress_cb(bar), force=True)
            st.rerun()
    with c3:
        ok = st.checkbox("Xác nhận xóa", key=f"confirm_del_{sel}")
        if st.button("🗑️ Xóa tài liệu", disabled=not ok):
            rep = ctx.mgr.delete(sel)
            ss.flash = [("success", f"Đã xóa {sel}. Ghi chú xóa: {rep['notes_deleted']}, ghi chú chỉnh: "
                                    f"{rep['notes_edited']}, bộ ba đồ thị gỡ: {rep['triplets_removed']}.")]
            st.rerun()
