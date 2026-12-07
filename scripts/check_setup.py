"""Kiểm tra môi trường: python check_setup.py [--embedding] [--api]
--embedding : thử tải embedding model local (cần Internet lần đầu)
--api       : thử gọi LLM thật (cần key + model trong .env)"""
import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Settings, data_dir  # noqa: E402

PACKAGES = ["streamlit", "pypdf", "sentence_transformers", "numpy", "pandas", "networkx", "pyvis", "pydantic",
            "groq", "google.genai", "dotenv", "pytest", "pytesseract", "pypdfium2", "PIL"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedding", action="store_true")
    ap.add_argument("--api", action="store_true")
    a = ap.parse_args()
    bad = 0
    v = sys.version_info
    print(f"Python {v.major}.{v.minor}.{v.micro}", "OK" if (v.major, v.minor) >= (3, 11) else "⚠ khuyến nghị 3.11+")
    for p in PACKAGES:
        try:
            m = importlib.import_module(p)
            print(f"  [OK]   {p} {getattr(m, '__version__', '')}")
        except ImportError:
            print(f"  [MISS] {p}  → pip install -r requirements.txt")
            bad += 1
    s = Settings.from_env()
    d = data_dir()
    d.mkdir(parents=True, exist_ok=True)
    print(f"Thư mục dữ liệu: {d} (ghi được: {d.exists()})")
    print(f"Provider: {s.provider} | model: {s.model or '(chưa đặt)'} | key: {'có' if s.api_key else 'chưa có (nhập ở Sidebar cũng được)'}")
    for pr in s.problems():
        print("  ⚠", pr)
    if s.ocr_enabled:
        from src.ocr import detect
        st = detect(s.ocr_lang, s.tesseract_cmd)
        print(f"OCR: {'OK' if st.available else 'CHƯA SẴN SÀNG'} — {st.message}")
    else:
        print("OCR: tắt (OCR_ENGINE=none) — PDF scan sẽ ở trạng thái 'Cần OCR'")
    if a.embedding:
        try:
            from src.embeddings import get_embedder
            e = get_embedder("sentence-transformers", s.embedding_model)
            print(f"Embedding OK: {e.model_name} ({e.dimensions} chiều)")
        except Exception as exc:  # noqa: BLE001
            print("Embedding LỖI:", exc)
            bad += 1
    if a.api:
        from src.llm_client import build_client
        ok, msg = build_client(s).test_connection()
        print("API:", "OK" if ok else "LỖI", "-", msg)
        bad += 0 if ok else 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
