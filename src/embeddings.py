"""Embedding local đa ngôn ngữ (giữ model của Day06). HashingEmbedder chỉ dành cho test/offline."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    model_name: str
    dimensions: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Chưa cài sentence-transformers: pip install -r requirements.txt") from exc
        self.model_name = model_name
        self._m = SentenceTransformer(model_name)
        getter = getattr(self._m, "get_embedding_dimension", None) or self._m.get_sentence_embedding_dimension
        self.dimensions = int(getter())

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        enc = getattr(self._m, "encode_document", self._m.encode)
        return np.asarray(enc(texts, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        enc = getattr(self._m, "encode_query", self._m.encode)
        return np.asarray(enc(text, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)


class HashingEmbedder:
    """Embedding băm n-gram ký tự: tất định, không cần tải model. CHỈ mang tính từ vựng (không ngữ nghĩa);
    dùng cho unit test và chạy thử offline. Không dùng để đánh giá chất lượng retrieval."""

    def __init__(self, dimensions: int = 384, model_name: str = "hashing-ngram-offline"):
        self.model_name = model_name
        self.dimensions = dimensions

    def _vec(self, text: str) -> np.ndarray:
        t = unicodedata.normalize("NFKC", text).casefold()
        t = re.sub(r"\s+", " ", t)
        v = np.zeros(self.dimensions, dtype=np.float32)
        for n in (2, 3, 4):
            for i in range(len(t) - n + 1):
                h = int.from_bytes(hashlib.md5(t[i:i + n].encode("utf-8")).digest()[:4], "little")
                v[h % self.dimensions] += 1.0
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


def get_embedder(backend: str, model_name: str) -> Embedder:
    if backend == "hash":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(model_name)
