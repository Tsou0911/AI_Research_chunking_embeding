# Kịch bản demo 4–5 phút

**Chuẩn bị (trước giờ trình bày, ~15 phút):**
1. Chạy `run_demo.bat`, nhập API key + Model ID, bấm *Kiểm tra kết nối*.
2. Tab 1: upload ~4 PDF → *Xử lý* → điền tác giả/năm (nếu PDF thiếu) và vài tag.
3. **Chạy Live một lần cho toàn bộ luồng** (để có Demo Cache thật): Tab 2 tạo ghi chú cho từng bài; Tab 3 *AI so sánh*; Tab 4 *Xây dựng Knowledge Graph*; Tab 5 hỏi 2–3 câu bằng **So sánh cả hai** (đúng câu sẽ hỏi lúc demo, gõ y hệt).
4. Chuyển sang **Demo Cache**, chạy thử lại toàn bộ để chắc chắn mọi bước hiển thị “Từ Demo Cache”. Nếu mạng ổn, có thể trình bày bằng Live.

> Lưu ý: Demo Cache chỉ khớp khi **cùng tài liệu, Model ID, cấu hình Sidebar và nguyên văn câu hỏi**.

| Thời gian | Thao tác | Điểm cần nói |
|---|---|---|
| 0:00–0:40 | **Tab 1** — chỉ danh sách tài liệu, số trang, trạng thái, tag; upload thêm 1 PDF (hoặc thử upload file trùng để cho thấy phát hiện SHA-256) | Tương ứng **Zotero**: quản lý nguồn + metadata; hệ thống không tự bịa tác giả/DOI |
| 0:40–1:30 | **Tab 2** — mở 1 ghi chú AI; chỉ mục *tác giả công bố / AI tổng hợp / nhận xét của bạn*, bảng bằng chứng ✅/⚠️; thêm tag, liên kết sang ghi chú khác; xuất Markdown | Tương ứng **Obsidian**: ghi chú nguyên tử + liên kết `[[N002]]`; bằng chứng không khớp nguyên văn bị gắn “chưa xác minh” |
| 1:30–2:10 | **Tab 3** — Synthesis Matrix; bấm *AI so sánh* → điểm chung, khác biệt, câu hỏi nghiên cứu | Phân biệt *hạn chế tác giả nêu* với *đề xuất của AI*; chỉ nói về “các tài liệu đã nạp”, không khẳng định khoảng trống của cả lĩnh vực |
| 2:10–3:00 | **Tab 4** — bản đồ tri thức: số node/edge thực tế; zoom/pan; chọn 1 thực thể → lân cận 1 hop; chọn một quan hệ → câu bằng chứng, trang, chunk nguồn; mở PDF gốc | Mọi cạnh có bằng chứng nguyên văn; không có ontology; thống kê trích xuất (số bộ ba bị loại) minh bạch |
| 3:00–4:20 | **Tab 5** — gõ câu hỏi → **So sánh cả hai**; chỉ Flat RAG (chunk + điểm cosine) vs GraphRAG (seed entities, quan hệ đã duyệt, hop, chunk nguồn); đối chiếu citation `[P001, trang 3]`, latency, token | GraphRAG thật sự dùng kết quả duyệt đồ thị (xem *Retrieval Trace*); nếu không có seed sẽ fallback và nói rõ |
| 4:20–5:00 | Mở *PDF gốc* từ một citation; kết luận | Chỉ trình bày số đo thực tế; **không tuyên bố GraphRAG tốt hơn** nếu chưa có đánh giá thủ công |

## Gợi ý câu hỏi (chọn theo nội dung PDF của bạn)
- Một câu **nêu tên thực thể** có trong đồ thị (để GraphRAG có seed).
- Một câu **tổng hợp nhiều bài** (cho thấy khác biệt phạm vi truy xuất).
- Một câu **ngoài phạm vi tài liệu** (kỳ vọng: “Không đủ thông tin…”) — minh họa chống bịa.

## Phương án dự phòng
- Mất mạng/hết quota giữa buổi: chuyển **Demo Cache** (đúng Model ID, đúng câu hỏi đã chạy).
- Model embedding lỗi tải: đã có index trong `data/embeddings` thì vẫn xem được kết quả cache; không upload/xử lý PDF mới.
