oàn than

# AI Research Knowledge Assistant

Trợ lý AI quản lý ghi chú và xây dựng bản đồ tri thức nghiên cứu khoa học — sản phẩm demo cho môn *Phương pháp nghiên cứu khoa học* (Thạc sĩ).

Ứng dụng Streamlit chạy local: nạp PDF → chunk + embedding local → ghi chú khoa học có bằng chứng → Synthesis Matrix → Knowledge Graph → **Flat RAG** và **Lightweight GraphRAG**, có chế độ **Demo Cache** cho buổi thuyết trình.

## Bản tải xuống cho người dùng Windows

Mục tiêu phát hành là một ZIP portable cho Windows 10/11 64-bit: giải nén và chạy ứng dụng, không cần Git, Python hay Docker. Bản này chạy trên máy người dùng; giao diện mở bằng trình duyệt nhưng không phải dịch vụ web hosted.

**Trạng thái:** chưa có repository công khai hoặc đường dẫn tải. Workflow phát hành đã được chuẩn bị nhưng cần được chạy trong repository GitHub thật; chưa có gói portable nào được build và kiểm tra trên máy Windows sạch.

Khi có bản phát hành:

- Ở lần đầu, cần Internet để tải model embedding (README hiện ước tính khoảng 470 MB); model được giữ cục bộ để dùng lại.
- Gói portable sẽ kèm Tesseract và dữ liệu OCR tiếng Việt/Anh.
- Người dùng tự nhập API key trong ứng dụng; key không được đóng gói. Khi dùng nhà cung cấp AI từ xa, nội dung liên quan của tài liệu/câu hỏi được gửi tới nhà cung cấp đó.
- Tài liệu, ghi chú, embedding và cache được lưu trên máy người dùng, không trên máy chủ của dự án.

Sau khi source được đưa lên GitHub, chủ repository có thể tạo và push tag dạng `v1.0.0`. Workflow `.github/workflows/release-windows.yml` sẽ chạy test, build ZIP trên Windows x64, kiểm tra khởi động/OCR rồi mới tạo GitHub Release và đính kèm ZIP. Không có release nào được publish từ workspace hiện tại.

## 1. Cài đặt trên Windows

Yêu cầu: Python 3.11 (`py -3.11 --version`).

```powershell
cd research_demo
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
.\.venv\Scripts\python.exe scripts\check_setup.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Hoặc bấm đúp `run_demo.bat` (tự tạo venv + cài dependency nếu chưa có, rồi khởi động ứng dụng tại http://localhost:8501).
Dùng đường dẫn trực tiếp `.venv\Scripts\python.exe` nên **không cần** kích hoạt venv, tránh lỗi PowerShell Execution Policy.

Lần đầu tạo embedding, `sentence-transformers` tải model `paraphrase-multilingual-MiniLM-L12-v2` (~470 MB) từ Hugging Face → cần Internet một lần, sau đó chạy offline. Kiểm tra trước: `scripts\check_setup.py --embedding`.

## 2. Cấu hình LLM / API key

Có 3 provider (chọn ở Sidebar, mục **1. Mô hình ngôn ngữ**):

| Provider                    | Cần                                              | Ghi chú                                                                                                                                                  |
| --------------------------- | ------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Groq                        | API key + Model ID                                | Có gói miễn phí giới hạn tốc độ                                                                                                                  |
| Google Gemini               | API key + Model ID                                |                                                                                                                                                           |
| **OpenAI-compatible** | Base URL (+ key nếu server yêu cầu) + Model ID | Gồm **Ollama** (chạy local, miễn phí, không cần key), LM Studio, OpenRouter, vLLM, LiteLLM… Sidebar có sẵn danh sách endpoint để chọn. |

**Đường nhanh nhất, không cần tài khoản/key (Ollama):** cài Ollama → `ollama pull <tên-model>` → ở Sidebar chọn provider *OpenAI-compatible* + endpoint *Ollama* → *Lấy DS model* → chọn model. Lưu ý model nhỏ chạy local thường trích JSON/bộ ba kém ổn định hơn model cloud (chưa được kiểm thử trong bản này).

**Cấu hình nhanh chunking/Top-K:** mục *2. Chunking & truy xuất* có 3 preset (Cân bằng / Nhanh & tiết kiệm token / Chi tiết) điền sẵn chunk size, overlap, Top-K, ngân sách ngữ cảnh; vẫn chỉnh tay từng ô được.

Hai cách (có thể dùng cả hai; ô nhập trên giao diện được ưu tiên):

1. **File `.env`** (đã có trong `.gitignore`, không bao giờ commit): điền `GROQ_API_KEY`, `GROQ_MODEL` (hoặc `GEMINI_*`).
2. **Sidebar**: chọn provider, nhập API key (dạng password — chỉ giữ trong phiên, **không ghi ra đĩa**), nhập Model ID.

- `Model ID` không hardcode vì tên model thay đổi theo thời gian: dùng nút **Lấy DS model** để xem model khả dụng với key của bạn, rồi **Kiểm tra kết nối**.
- Key không được ghi log, không đưa vào prompt, không lưu vào cache.
- Lỗi được phân loại và báo bằng tiếng Việt: thiếu/sai key, model không khả dụng, rate limit, hết quota, timeout, lỗi mạng, JSON không hợp lệ. Retry có giới hạn (tối đa 3 lần, exponential backoff) chỉ với lỗi tạm thời; không tự đổi provider.

## 2b. Chạy bằng Docker (tùy chọn)

```bash
docker compose up --build        # mở http://localhost:8501
```

Dữ liệu và model embedding được giữ trong `./data`. Dùng Ollama trên máy host: Base URL = `http://host.docker.internal:11434/v1`. *(Dockerfile/compose chưa được chạy thử trong môi trường build — hãy báo lỗi nếu có.)*

## 2c. Đưa lên web

Ứng dụng là một app Streamlit đơn (`app.py`) nên có thể deploy lên bất kỳ máy chủ chạy Docker/Python (VPS, Hugging Face Spaces kiểu Docker, Railway, Render…). Lưu ý:

- Ứng dụng **không có xác thực**: ai mở được URL đều dùng được tài liệu và key đã cấu hình. Khi public, đừng đặt key trong `.env` trên server dùng chung; để người dùng tự nhập key ở Sidebar (chỉ giữ trong phiên).
- Dữ liệu (PDF, ghi chú, cache) lưu trên đĩa của máy chủ và **dùng chung** cho mọi người truy cập — bản này là công cụ một người dùng, chưa tách dữ liệu theo người dùng.
- `sentence-transformers` + PyTorch + model đa ngôn ngữ cần khoảng vài GB đĩa và RAM đáng kể; gói miễn phí của một số nền tảng (vd Streamlit Community Cloud) **có thể không đủ** — chưa được kiểm thử.

## 3. Quy trình sử dụng

| Tab                        | Việc làm                                                                                                                                                                                                                                                                                                                                                                                                                             |
| -------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 📚 Quản lý tài liệu    | Upload nhiều PDF **hoặc ảnh scan/chụp trang** (png/jpg/tif/webp/bmp; gộp nhiều ảnh thành một tài liệu) → *Xử lý* (tự OCR trang không có chữ) (chunk + embedding) → sửa metadata (tiêu đề, tác giả, năm, DOI, nguồn, tag) → chọn tài liệu dùng khi hỏi đáp. Trùng SHA-256 bị chặn. Xóa tài liệu sẽ xóa luôn chunk, embedding, bộ ba đồ thị và gỡ bằng chứng khỏi ghi chú. |
| 📝 Ghi chú khoa học      | AI tạo ghi chú theo bài báo hoặc theo ý tưởng; sửa, tag, liên kết giữa ghi chú, duyệt, xuất Markdown (có `[[N002]]` kiểu Obsidian).                                                                                                                                                                                                                                                                                 |
| 📊 Tổng hợp nghiên cứu | Synthesis Matrix dựng từ ghi chú (CSV/Markdown); AI so sánh điểm chung/khác biệt và đề xuất câu hỏi nghiên cứu.                                                                                                                                                                                                                                                                                                        |
| 🕸️ Bản đồ tri thức   | LLM trích bộ ba → kiểm bằng chứng → đồ thị Pyvis (zoom/pan), lọc theo tài liệu/thực thể/quan hệ, xem bằng chứng + trang + chunk nguồn.                                                                                                                                                                                                                                                                              |
| 💬 RAG và GraphRAG        | Hỏi một câu → Flat RAG, GraphRAG hoặc **So sánh cả hai** (2 cột) kèm Retrieval Trace.                                                                                                                                                                                                                                                                                                                                   |

### Nạp các bài báo tiếng Việt

- PDF có **lớp văn bản** (copy được chữ) được đọc trực tiếp. PDF scan / ảnh được **OCR** (mục dưới); nếu OCR tắt hoặc chưa cài Tesseract, tài liệu ở trạng thái *Cần OCR* kèm hướng dẫn.
- Tải trực tiếp ở Tab 1, hoặc nạp hàng loạt: `.\.venv\Scripts\python.exe scripts\prepare_demo.py --pdf-dir D:\bai_bao`.
- Hệ thống **không tự bịa** tác giả/năm/DOI: chỉ lấy khi PDF có sẵn (metadata nhúng, DOI ở trang 1); còn lại hãy nhập tay.
- Đổi chunk size/overlap/model → index cũ bị đánh dấu *lỗi thời*, cần xử lý lại (cache dựa trên hash tài liệu + cấu hình chunk + model embedding).

## 3b. OCR cho PDF scan và ảnh

**Cách hoạt động:** khi *Xử lý*, trang PDF nào không có lớp văn bản sẽ được render (pypdfium2) và OCR bằng **Tesseract** chạy local; trang đã có chữ thì giữ nguyên (không OCR lại). Ảnh tải lên được đóng gói thành PDF (mỗi ảnh = một trang; nhiều ảnh có thể gộp thành một tài liệu theo thứ tự tên tệp tự nhiên: `p2` trước `p10`). Văn bản OCR đi qua đúng pipeline cũ — chunk, embedding, ghi chú, đồ thị, RAG — và **giữ số trang vật lý** nên citation `[P001, trang 3]` vẫn đúng. Chunk từ OCR có `metadata.ocr = true` và `ocr_confidence`.

**Cài đặt (ngoài `pip`, Tesseract là chương trình riêng):**

- Windows: `winget install UB-Mannheim.TesseractOCR` (hoặc installer UB-Mannheim; **tick gói ngôn ngữ Vietnamese**). Nếu không nằm trong PATH, nhập đường dẫn `tesseract.exe` ở Sidebar → *OCR cho PDF scan / ảnh* hoặc đặt `TESSERACT_CMD` trong `.env`. Đường dẫn mặc định `C:\Program Files\Tesseract-OCR\tesseract.exe` được tự dò.
- Linux: `sudo apt install tesseract-ocr tesseract-ocr-vie` · macOS: `brew install tesseract tesseract-lang` · Docker: đã cài sẵn trong `Dockerfile`.
- Kiểm tra: Sidebar hiện trạng thái xanh, hoặc `scripts\check_setup.py`.

**Cấu hình:** `OCR_ENGINE` (`tesseract`/`none`), `OCR_LANG` (mặc định `vie+eng`), `OCR_DPI` (mặc định 200; ảnh tải lên được lưu ở 200 dpi nên giữ nguyên số điểm ảnh gốc). Đổi ngôn ngữ/DPI chỉ làm lỗi thời index của các tài liệu **đã dùng OCR**; tài liệu có sẵn chữ không bị ảnh hưởng. Bật OCR sau khi đã xử lý tài liệu thiếu trang → tài liệu đó được đánh dấu *lỗi thời* để xử lý lại.

**Kiểm soát chất lượng:** tài liệu có OCR hiển thị số trang OCR + độ tin cậy trung bình; dưới 60% sẽ có cảnh báo; mục *Kiểm tra văn bản OCR* cho xem lại chữ đọc ra từng trang. **OCR có thể sai dấu/ký tự**, nên hãy rà lại trước khi dùng văn bản đó cho ghi chú và trích dẫn (bằng chứng vẫn phải khớp nguyên văn với *văn bản OCR*, không phải với ảnh gốc). Chất lượng phụ thuộc mạnh vào độ phân giải/độ nghiêng/nhiễu của ảnh; bảng biểu, nhiều cột, công thức và chữ viết tay chưa được hỗ trợ tốt.

## 4. Live Mode và Demo Cache

- **Live**: gọi LLM thật. Mỗi kết quả (ghi chú, đồ thị, so sánh, câu trả lời) được lưu vào `data/cache/` kèm model, thời gian xử lý, cấu hình.
- **Demo Cache**: chỉ nạp lại kết quả thật đã lưu, không gọi API. Khóa cache gồm *corpus (hash tài liệu + index) + provider/model + cấu hình truy xuất + câu hỏi (+ phạm vi tài liệu, phiên bản đồ thị)*; đổi bất kỳ yếu tố nào → không có cache hợp lệ và hiển thị thông báo. Không bao giờ dùng câu trả lời của câu hỏi khác.
- Cache gắn với **Model ID**: ở Demo Cache hãy nhập đúng Model ID đã dùng lúc Live (thông báo sẽ liệt kê model đang có cache).
- **Chuẩn bị buổi demo**: chạy Live một lần cho đúng bộ tài liệu, các câu hỏi bạn sẽ hỏi (cả Flat RAG, GraphRAG và So sánh), rồi chuyển sang Demo Cache để tập dượt. Xem `DEMO_GUIDE.md`.

## 5. Thiết kế kỹ thuật tóm tắt

- **Chunking**: theo đoạn văn (mặc định) hoặc cửa sổ cố định; kích thước/overlap tính bằng **ký tự** (mặc định 1200/150); chunk không vượt ranh giới trang → mỗi chunk có đúng 1 trang PDF vật lý. `chunk_id = P001_C001`.
- **Vector store**: NumPy + cosine similarity, lưu `.npy` + `.jsonl` theo tài liệu.
- **Citation**: định dạng `[P001, trang 3]`; mọi citation trong câu trả lời được đối chiếu với các chunk thực sự có trong ngữ cảnh, citation lạ bị thay bằng `[nguồn không hợp lệ]` và báo lỗi.
- **Ghi chú**: mỗi *evidence* phải là trích nguyên văn khớp chunk nguồn, nếu không bị gắn *chưa xác minh*. Nội dung tác giả / AI tổng hợp / nhận xét người nghiên cứu tách thành các mục riêng.
- **Knowledge Graph**: `networkx.MultiDiGraph`; không ontology; không gộp thực thể “na ná” (chỉ chuẩn hóa khoảng trắng/chữ hoa-thường); không sinh quan hệ thêm; nhiều bằng chứng cho cùng một quan hệ được giữ lại.
- **GraphRAG (Lightweight / Graph-enhanced RAG)**: seed entity (khớp từ khóa + embedding tên thực thể) → mở rộng 1–3 hop (giới hạn node/edge) → lấy chunk bằng chứng của các quan hệ đã duyệt → đưa *quan hệ + đoạn văn* vào LLM. Không có seed → **fallback Flat RAG** và hiển thị rõ. Tùy chọn bổ sung 2 chunk vector (gắn nhãn riêng trong trace).
- **Công bằng khi so sánh**: cùng corpus, LLM, câu hỏi, phạm vi tài liệu, ngân sách ngữ cảnh (ký tự), quy tắc citation. Ứng dụng chỉ hiển thị số đo thực tế, không kết luận phương pháp nào tốt hơn.

## 6. Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

Unit test dùng **mock LLM** và embedding băm offline, không tốn quota API. Mock test **không thay thế** kiểm thử với API/model thật — xem `BUILD_STATUS.md`. Workflow phát hành còn chạy smoke test gói Windows và xác nhận OCR tiếng Việt/Anh trước khi upload.

## 7. Khắc phục lỗi thường gặp

| Hiện tượng                                              | Cách xử lý                                                                                                                                   |
| ---------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `Không tải được embedding model`                    | Cần Internet lần đầu (Hugging Face). Hoặc tải trước bằng `scripts\check_setup.py --embedding`.                                       |
| Tài liệu *Cần OCR*                                    | PDF/ảnh chưa có chữ: bật OCR và cài Tesseract (mục 3b), rồi bấm *Xử lý*. Nếu báo thiếu ngôn ngữ, cài thêm gói Vietnamese. |
| OCR ra nhiều ký tự sai / cảnh báo độ tin cậy thấp | Dùng ảnh rõ hơn (≥200 dpi, thẳng, ít nhiễu), tăng *DPI khi render*, kiểm tra `OCR_LANG`, hoặc tải bản PDF gốc có chữ.       |
| *Chưa có API key / Model ID*                           | Nhập ở Sidebar hoặc `.env`; bấm *Lấy DS model* để chọn Model ID hợp lệ.                                                           |
| *Rate limit / hết quota*                                | Giảm “Số chunk tối đa / tài liệu” ở Tab 4, chờ rồi thử lại, hoặc đổi model.                                                     |
| Index *lỗi thời*                                       | Cấu hình chunk/embedding đã đổi → bấm *Xử lý* ở Tab 1.                                                                             |
| Demo Cache báo chưa có cache                            | Chạy Live trước với đúng tài liệu, Model ID, cấu hình, câu hỏi.                                                                     |
| PowerShell chặn script                                    | Dùng đường dẫn trực tiếp `.\.venv\Scripts\python.exe …` như hướng dẫn.                                                            |
| Đồ thị quá rối                                        | Lọc theo tài liệu/thực thể/quan hệ hoặc chọn một thực thể để xem lân cận 1 hop.                                                  |
| Cổng 8501 bận                                            | `…streamlit run app.py --server.port 8502`                                                                                                   |

## 8. Cấu trúc thư mục

```
app.py                 Streamlit (sidebar + 5 tab)
src/                   config, models, storage, ingestion, chunking, embeddings, vector_store, document_manager,
                       llm_client, prompts, citations, rag, graph_builder, graph_retriever, graphrag,
                       note_generator, synthesis, cache, ocr, ui_*.py
.github/workflows/      release-windows.yml (build/test/release on version tag)
Dockerfile, docker-compose.yml, .streamlit/config.toml, LICENSE (MIT)
prompts/               4 prompt tiếng Việt (ghi chú, tổng hợp, trích bộ ba, trả lời)
scripts/               check_setup.py, prepare_demo.py, build_portable.py, smoke_test_portable.py
tests/                 pytest suite
data/                  documents, chunks, embeddings, notes, graphs, cache (git-ignored)
```
