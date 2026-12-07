"""Nạp hàng loạt PDF từ một thư mục và tạo chunk + embedding (dùng cùng cấu hình .env như ứng dụng).
  python scripts/prepare_demo.py --pdf-dir D:\\bai_bao
Sau đó mở ứng dụng, chạy chế độ Live MỘT LẦN (ghi chú, đồ thị, câu hỏi) để tạo Demo Cache cho buổi thuyết trình."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Settings  # noqa: E402
from src.document_manager import DocumentManager  # noqa: E402
from src.embeddings import get_embedder  # noqa: E402
from src.storage import Paths  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", required=True, type=Path)
    a = ap.parse_args()
    pdfs = sorted(a.pdf_dir.glob("*.pdf"))
    if not pdfs:
        print("Không tìm thấy PDF trong", a.pdf_dir)
        return 1
    s = Settings.from_env()
    mgr = DocumentManager(Paths())
    emb = get_embedder(s.embedding_backend, s.embedding_model)
    for f in pdfs:
        meta, dup = mgr.add_pdf(f.name, f.read_bytes())
        if dup:
            print(f"= {f.name}: trùng với {meta.document_id}, bỏ qua thêm mới")
        meta = mgr.process(meta.document_id, emb, s, progress=lambda fr, m: print("  ", m))
        print(f"✓ {f.name} → {meta.document_id} [{meta.ingestion_status}] {meta.page_count} trang, {meta.chunk_count} chunk"
              + (f" — {meta.error}" if meta.error else ""))
    print("Xong. Hãy bổ sung tác giả/năm/DOI trong ứng dụng (Tab 1) nếu PDF không có sẵn.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
