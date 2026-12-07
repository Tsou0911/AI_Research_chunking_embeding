"""Vector store NumPy + cosine similarity. Embedding lưu đĩa, cache theo (hash tài liệu, cấu hình chunk, model)."""
from __future__ import annotations

import hashlib

import numpy as np

from .models import Chunk
from .storage import Paths, read_json, read_jsonl, write_json, write_jsonl


def make_index_key(file_hash: str, size: int, overlap: int, strategy: str, model: str, backend: str = "") -> str:
    raw = f"{file_hash}|{size}|{overlap}|{strategy}|{model}|{backend}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine giữa 1 vector truy vấn và từng hàng của matrix (an toàn với vector 0)."""
    q = np.asarray(query, dtype=np.float32).ravel()
    m = np.asarray(matrix, dtype=np.float32)
    if m.size == 0:
        return np.zeros(0, dtype=np.float32)
    qn = np.linalg.norm(q)
    mn = np.linalg.norm(m, axis=1)
    denom = qn * mn
    sims = np.zeros(m.shape[0], dtype=np.float32)
    ok = denom > 0
    sims[ok] = (m[ok] @ q) / denom[ok]
    return sims


class VectorStore:
    def __init__(self, paths: Paths):
        self.paths = paths

    def _c(self, doc_id: str):
        return self.paths.chunks / f"{doc_id}.jsonl"

    def _e(self, doc_id: str):
        return self.paths.embeddings / f"{doc_id}.npy"

    def _k(self, doc_id: str):
        return self.paths.embeddings / f"{doc_id}.json"

    def save(self, doc_id: str, chunks: list[Chunk], vectors: np.ndarray, index_key: str) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("Số chunk và số vector không khớp")
        write_jsonl(self._c(doc_id), (c.model_dump() for c in chunks))
        np.save(self._e(doc_id), np.asarray(vectors, dtype=np.float32))
        write_json(self._k(doc_id), {"index_key": index_key, "count": len(chunks)})

    def index_key(self, doc_id: str) -> str:
        return (read_json(self._k(doc_id), {}) or {}).get("index_key", "")

    def is_valid(self, doc_id: str, expected_key: str) -> bool:
        return bool(expected_key) and self.index_key(doc_id) == expected_key and self._e(doc_id).exists()

    def chunks(self, doc_id: str) -> list[Chunk]:
        return [Chunk.model_validate(r) for r in read_jsonl(self._c(doc_id))]

    def chunks_for(self, doc_ids: list[str]) -> list[Chunk]:
        out: list[Chunk] = []
        for d in doc_ids:
            out.extend(self.chunks(d))
        return out

    def chunk_lookup(self, doc_ids: list[str]) -> dict[str, Chunk]:
        return {c.chunk_id: c for c in self.chunks_for(doc_ids)}

    def delete(self, doc_id: str) -> None:
        for p in (self._c(doc_id), self._e(doc_id), self._k(doc_id)):
            if p.exists():
                p.unlink()

    def search(self, query_vec: np.ndarray, doc_ids: list[str], top_k: int,
               expected_keys: dict[str, str] | None = None) -> tuple[list[tuple[Chunk, float]], list[str]]:
        """Trả (kết quả [(chunk, score)], danh sách tài liệu bị bỏ qua vì index không còn tương thích)."""
        all_chunks: list[Chunk] = []
        mats: list[np.ndarray] = []
        skipped: list[str] = []
        for d in doc_ids:
            if expected_keys is not None and not self.is_valid(d, expected_keys.get(d, "")):
                skipped.append(d)
                continue
            if not self._e(d).exists():
                skipped.append(d)
                continue
            ch = self.chunks(d)
            mat = np.load(self._e(d))
            if len(ch) != len(mat):
                skipped.append(d)
                continue
            all_chunks.extend(ch)
            mats.append(mat)
        if not all_chunks:
            return [], skipped
        sims = cosine_similarity(query_vec, np.vstack(mats))
        order = np.argsort(-sims)[: max(1, top_k)]
        return [(all_chunks[i], float(sims[i])) for i in order], skipped
