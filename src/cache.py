"""Demo Cache: lưu kết quả LIVE thật, gắn với corpus + model + cấu hình + câu hỏi. Không chứa API key."""
from __future__ import annotations

import hashlib
import json

from .models import now_iso
from .storage import Paths, read_json, write_json

SECRET_HINTS = ("key", "token", "secret", "password")


def corpus_fingerprint(metas) -> str:
    rows = sorted((m.document_id, m.file_hash, m.index_key) for m in metas)
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16]


def _clean(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if not any(h in k.lower() for h in SECRET_HINTS)}


def make_key(kind: str, corpus_fp: str, config: dict, question: str = "", extra: str = "") -> str:
    raw = json.dumps({"kind": kind, "corpus": corpus_fp, "config": _clean(config), "q": question.strip(),
                      "extra": extra}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


class DemoCache:
    def __init__(self, paths: Paths):
        self.dir = paths.cache

    def _f(self, kind: str, key: str):
        return self.dir / f"{kind}_{key}.json"

    def get(self, kind: str, key: str) -> dict | None:
        return read_json(self._f(kind, key), None)

    def put(self, kind: str, key: str, payload: dict, *, config: dict, corpus_fp: str,
            question: str = "", elapsed_s: float = 0.0) -> None:
        cfg = _clean(config)
        write_json(self._f(kind, key), {
            "kind": kind, "key": key, "created_at": now_iso(), "corpus": corpus_fp, "config": cfg,
            "model": cfg.get("model", ""), "provider": cfg.get("provider", ""), "question": question,
            "elapsed_s": round(elapsed_s, 2), "payload": payload})

    def list(self, kind: str | None = None) -> list[dict]:
        out = []
        for p in sorted(self.dir.glob("*.json")):
            d = read_json(p, None)
            if d and (kind is None or d.get("kind") == kind):
                out.append({k: v for k, v in d.items() if k != "payload"})
        return out
