"""Cấu hình nhanh cho người dùng mới: preset chunking/truy xuất và preset endpoint OpenAI-compatible."""

# tên → (chunk_size ký tự, overlap ký tự, chiến lược, top_k, ngân sách ngữ cảnh ký tự)
CHUNK_PRESETS = {
    "Cân bằng (mặc định)": (1200, 150, "paragraph", 5, 6000),
    "Nhanh & tiết kiệm token": (800, 100, "paragraph", 4, 3500),
    "Chi tiết (nhiều ngữ cảnh)": (1800, 250, "paragraph", 8, 12000),
}

# tên → Base URL (OpenAI-compatible). Model ID & key nhập riêng.
ENDPOINT_PRESETS = {
    "Ollama (chạy local, miễn phí)": "http://localhost:11434/v1",
    "LM Studio (local)": "http://localhost:1234/v1",
    "OpenRouter (nhiều model, có bản free)": "https://openrouter.ai/api/v1",
    "Tùy chỉnh (vLLM, LiteLLM, 9router…)": "",
}

PROVIDER_LABELS = {
    "groq": "Groq",
    "gemini": "Google Gemini",
    "openai_compat": "OpenAI-compatible (Ollama / OpenRouter / vLLM…)",
}
