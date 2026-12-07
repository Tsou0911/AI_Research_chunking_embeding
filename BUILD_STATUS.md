# BUILD STATUS

Cập nhật: 2026-12-07 · Môi trường build: sandbox Linux, Python 3.12.3 (khuyến nghị chạy Python 3.11 trên Windows), Streamlit 1.68.0.

## Milestones

| M | Nội dung | Trạng thái |
|---|---|---|
| M0 | Khảo sát & tái sử dụng Day06 | ✅ Clone repo Day06 (chỉ đọc, ngoài thư mục dự án, không sửa/push), đọc `models/ingestion/chunking/embeddings` |
| M1 | Khung Streamlit + cấu hình API key | ✅ |
| M2 | Quản lý tài liệu, PDF parsing, chunking, embedding, cache index | ✅ (embedding thật: xem “Chưa kiểm chứng”) |
| M3 | Flat RAG + citation | ✅ (mock LLM) |
| M4 | Ghi chú AI + Synthesis Matrix | ✅ (mock LLM) |
| M5 | Knowledge Graph + trực quan hóa | ✅ (mock LLM) |
| M6 | GraphRAG (traversal + fallback + trace) | ✅ (mock LLM) |
| M7 | Compare mode, Demo Cache, giao diện | ✅ |
| M8 | Test, README, DEMO_GUIDE, run_demo.bat | ✅ |

## Tái sử dụng từ Day06
- **Tái sử dụng/điều chỉnh**: logic `load_pdf` + `normalize_text` (ingestion), `split_at_words`/`by_paragraph` (chunking), wrapper `SentenceTransformerEmbedder` và model `paraphrase-multilingual-MiniLM-L12-v2`, ý tưởng provenance chunk→trang.
- **Không dùng**: PostgreSQL/pgvector (`store.py`), `evaluation.py`, `run.py`, `scripts/prepare_corpus.py` (logic đặc thù Lịch sử Việt Nam: giới hạn trang, section cố định).
- **Xây mới**: document manager (SHA-256, metadata, cascade xóa), vector store NumPy + cache index, LLM client (Groq/Gemini), citation validator, ghi chú, Synthesis, Knowledge Graph, GraphRAG, Demo Cache, toàn bộ UI.
- Repo Day06 không bị chỉnh sửa; không có commit/push/merge nào.

## Bổ sung (vòng 2): dễ dùng & mã nguồn mở
- Provider thứ 3 **OpenAI-compatible** (Ollama, LM Studio, OpenRouter, vLLM, LiteLLM…), key tùy chọn, `Lấy DS model` qua `/models`, tự bỏ `response_format` nếu server không hỗ trợ.
- Sidebar chia 3 mục (LLM / Chunking & truy xuất / Chế độ); preset chunking-Top-K-ngân sách; preset endpoint; checklist “Bắt đầu nhanh” ở Tab 1.
- `Dockerfile`, `docker-compose.yml`, `.streamlit/config.toml` (theme), `LICENSE` (MIT), mục triển khai web trong README.
- **Chưa kiểm chứng**: Dockerfile/compose chưa build; provider OpenAI-compatible chỉ test bằng HTTP giả lập (`httpx.MockTransport`), chưa gọi Ollama/OpenRouter thật; chưa deploy lên nền tảng web nào; chưa có xác thực / tách dữ liệu theo người dùng.

## Bổ sung (vòng 3): OCR cho PDF scan và ảnh
- Module `ocr.py` (Tesseract local + pypdfium2 render + pytesseract): OCR **chỉ các trang không có chữ**, giữ số trang vật lý, chunk gắn `ocr`/`ocr_confidence`; ảnh (png/jpg/tif/webp/bmp, đa khung TIFF) → PDF, gộp nhiều ảnh theo thứ tự tên tự nhiên, chống trùng SHA-256.
- Sidebar có mục cấu hình OCR + trạng thái Tesseract/ngôn ngữ; cache index phụ thuộc cấu hình OCR **chỉ** với tài liệu đã/cần OCR; cảnh báo độ tin cậy < 60%; xem lại văn bản OCR từng trang; `Dockerfile` cài sẵn Tesseract vie/eng.

### Số đo OCR thực tế (Tesseract 5.3.4 thật, gói `vie`+`eng` từ apt, ảnh **tổng hợp** font DejaVu)
| Ảnh | Độ giống ký tự với văn bản gốc | Độ tin cậy Tesseract |
|---|---|---|
| sạch 30px | 1.000 | 95.9% |
| chữ nhỏ 16px | 0.991 | 95.9% |
| nghiêng 2° | 1.000 | 95.8% |
| nhiễu + mờ nhẹ | 0.945 | 84.5% |
| rất xấu (14px, nghiêng, nhiễu, JPEG q25) | 0.443 | 48.3% → **có cảnh báo** |

Đây là ảnh máy tạo, một font, 2 câu — **không đại diện cho scan thật** (nhiều cột, bảng, công thức, giấy ố, chữ in cũ). Số liệu chỉ chứng minh đường OCR chạy đúng và cảnh báo hoạt động.

## Kết quả kiểm thử thực tế
`pytest tests -q` → **81 passed** (~9s; vòng 1: 57, vòng 2: +9, vòng 3: +15 test OCR). Trong đó: 13 test OCR/pipeline (engine giả tất định), 1 test Tesseract thật qua pipeline, 2 test giao diện tải ảnh (1 dùng Tesseract thật; tự bỏ qua nếu máy không có Tesseract). Test OCR chung không phụ thuộc máy: các test khác đặt `OCR_ENGINE=none`. Phân bổ: ingestion/chunking 9, vector/tài liệu/cache index/xóa cascade 9, LLM client + citation + cấu hình API key 15, graph/ghi chú/synthesis/cache 18, pipeline Flat RAG/GraphRAG (mock) 5, smoke UI (AppTest) 1.

Đã được test tự động: parse PDF tiếng Việt + giữ trang vật lý + trang trống; chunk size/overlap/ID; cosine & retrieval & phạm vi tài liệu; phát hiện trùng SHA-256; vô hiệu hóa index khi đổi cấu hình; parse JSON/repair 1 lần; retry+backoff có giới hạn, lỗi không retry; che API key trong lỗi; ghi đè key từ UI; citation hợp lệ/bịa; evidence & triplet validation; MultiDiGraph không gộp thực thể na ná; traversal 1/2/3 hop + giới hạn node/edge; GraphRAG dùng graph context thật + fallback; tính hợp lệ/cô lập của cache; không rò key ra đĩa/cache; khử markup trong HTML đồ thị.

**Smoke test giao diện** (AppTest, mock LLM + embedding băm): Live không key → báo lỗi; nhập key/model ở Sidebar; tạo ghi chú → so sánh → đồ thị → Compare Both; **khởi động lại app → dữ liệu còn**; Demo Cache hiển thị kết quả đã lưu, thiếu cache với câu hỏi khác. Server Streamlit thật khởi động (health 200). Đường gọi SDK thật (Groq, Gemini) dựng client được, lỗi mạng được phân loại đúng, không lộ key.

## Chưa kiểm chứng / BLOCKED
- **BLOCKED — API key required**: Live Integration Test với Groq/Gemini thật (chất lượng JSON, trích bộ ba, ghi chú, câu trả lời, token usage thật, mã lỗi thật của nhà cung cấp). Mock test KHÔNG thay thế mục này.
- **Chưa chạy embedding thật**: sandbox không truy cập được Hugging Face và chưa cài `sentence-transformers`; `SentenceTransformerEmbedder` được viết theo API Day06 (có fallback `encode` nếu thiếu `encode_document/encode_query`) nhưng chưa chạy. Mọi test dùng `HashingEmbedder` (chỉ từ vựng) → **chưa đo chất lượng retrieval ngữ nghĩa**.
- **Chưa chạy trên Windows / Python 3.11**; `run_demo.bat` chưa được chạy thử. Đặc biệt: dò đường dẫn Tesseract trên Windows, gói ngôn ngữ từ installer UB-Mannheim.
- **OCR chưa thử với scan thật** (nhiều cột, bảng, công thức, chữ mờ/ố). Chưa đo tốc độ OCR trên tài liệu dài; chưa có tiền xử lý ảnh (khử nghiêng/nhị phân hóa) và chưa có OCR bằng mô hình thị giác (vision LLM).
- **Chưa thử với 4 bài báo tiếng Việt thật** của bạn (test dùng PDF sinh tự động). Chất lượng trích xuất văn bản phụ thuộc từng PDF (cột, bảng, font).
- Không đánh giá Flat RAG vs GraphRAG; không có số liệu đánh giá thủ công. Ứng dụng chỉ hiển thị số đo thực tế mỗi lần chạy.
- Tải model danh sách (`Lấy DS model`) và `Kiểm tra kết nối` chưa thử với key thật.

## Hạn chế / lỗi đã biết
- OCR: chỉ Tesseract; không nhận dạng bố cục (cột/bảng), công thức, chữ viết tay; văn bản OCR sai dấu sẽ làm kiểm tra “bằng chứng nguyên văn” lệch so với ảnh gốc.
- Ghi chú dài: chỉ lấy mẫu đều trong ngân sách ~12.000 ký tự (có ghi chú “chưa bao phủ toàn bộ”); đồ thị: mỗi chunk = 1 lần gọi LLM, mặc định lấy tối đa 40 chunk/tài liệu — corpus lớn tốn quota.
- Evidence yêu cầu trích nguyên văn; LLM paraphrase sẽ bị loại (an toàn nhưng có thể làm đồ thị thưa).
- Tên thực thể không được hợp nhất ngữ nghĩa (“AI” vs “trí tuệ nhân tạo” là hai node) — theo yêu cầu không gộp tự động.
- Pyvis không phát sự kiện click về Streamlit → dùng bộ chọn thực thể/quan hệ + bảng bằng chứng bên cạnh.
- Cache gắn với Model ID: phải nhập đúng Model ID lúc demo.
- Nút *Mở PDF gốc* là tải về (Streamlit không mở trang cụ thể); trang nguồn hiển thị kèm citation.

## Thao tác tiếp theo cho bạn
1. `check_setup.py --embedding` để tải/kiểm tra embedding model (cần Internet).
2. Nhập API key + Model ID, **Kiểm tra kết nối**; chạy Live trên 4 bài báo thật rồi xem lại mục BLOCKED (cập nhật file này sau khi chạy).
3. Rà soát ghi chú/đồ thị do AI tạo (đặc biệt bằng chứng ⚠️), bổ sung tác giả/năm/DOI.
4. Chạy Live cho đúng câu hỏi sẽ demo để tạo Demo Cache; tập dượt theo `DEMO_GUIDE.md`.
