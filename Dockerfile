FROM python:3.11-slim
WORKDIR /app
# Tesseract OCR + dữ liệu tiếng Việt/Anh cho PDF scan và ảnh
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-vie tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*
# torch bản CPU để image nhẹ hơn nhiều so với bản CUDA mặc định
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV HF_HOME=/app/data/hf_cache
EXPOSE 8501
VOLUME ["/app/data"]
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
