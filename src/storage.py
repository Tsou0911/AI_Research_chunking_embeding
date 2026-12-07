"""Lưu trữ JSON/JSONL bền vững (ghi nguyên tử) + kho ghi chú + kho triplet."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

from .config import data_dir
from .models import Note, Triplet


class Paths:
    def __init__(self, base: str | Path | None = None):
        self.base = Path(base) if base else data_dir()
        self.documents = self.base / "documents"
        self.chunks = self.base / "chunks"
        self.notes = self.base / "notes"
        self.graphs = self.base / "graphs"
        self.embeddings = self.base / "embeddings"
        self.cache = self.base / "cache"
        for p in (self.documents, self.chunks, self.notes, self.graphs, self.embeddings, self.cache):
            p.mkdir(parents=True, exist_ok=True)


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(path: Path, data: Any) -> None:
    write_text_atomic(Path(path), json.dumps(data, ensure_ascii=False, indent=2))


def read_jsonl(path: Path) -> list[dict]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    write_text_atomic(Path(path), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


class NoteStore:
    def __init__(self, paths: Paths):
        self.file = paths.notes / "notes.json"

    def _load(self) -> dict:
        return read_json(self.file, {"next": 1, "notes": []})

    def all(self) -> list[Note]:
        return [Note.model_validate(n) for n in self._load()["notes"]]

    def get(self, note_id: str) -> Note | None:
        return next((n for n in self.all() if n.note_id == note_id), None)

    def upsert(self, note: Note) -> Note:
        data = self._load()
        if not note.note_id:
            note.note_id = f"N{data['next']:03d}"
            data["next"] += 1
        rows = [n for n in data["notes"] if n["note_id"] != note.note_id]
        rows.append(note.model_dump())
        rows.sort(key=lambda n: n["note_id"])
        data["notes"] = rows
        write_json(self.file, data)
        return note

    def delete(self, note_id: str) -> None:
        data = self._load()
        data["notes"] = [n for n in data["notes"] if n["note_id"] != note_id]
        for n in data["notes"]:
            n["related_note_ids"] = [r for r in n.get("related_note_ids", []) if r != note_id]
        write_json(self.file, data)

    def replace_all(self, notes: list[Note]) -> None:
        data = self._load()
        data["notes"] = [n.model_dump() for n in notes]
        write_json(self.file, data)

    def search(self, query: str = "", tag: str = "") -> list[Note]:
        q = query.strip().casefold()
        out = []
        for n in self.all():
            hay = " ".join([n.title, n.focus, n.main_idea, n.research_objective, n.methodology,
                            n.findings, n.limitations, n.researcher_comment, " ".join(n.tags)]).casefold()
            if q and q not in hay:
                continue
            if tag and tag not in n.tags:
                continue
            out.append(n)
        return out


class TripletStore:
    """Triplet đã được kiểm chứng + thống kê trích xuất. Đồ thị được dựng lại từ đây."""

    def __init__(self, paths: Paths):
        self.file = paths.graphs / "triplets.json"

    def load(self) -> tuple[list[Triplet], dict]:
        d = read_json(self.file, {"triplets": [], "stats": {}})
        return [Triplet.model_validate(t) for t in d.get("triplets", [])], d.get("stats", {})

    def save(self, triplets: list[Triplet], stats: dict) -> None:
        write_json(self.file, {"triplets": [t.model_dump() for t in triplets], "stats": stats})

    def remove_document(self, document_id: str) -> int:
        triplets, stats = self.load()
        kept = [t for t in triplets if t.document_id != document_id]
        removed = len(triplets) - len(kept)
        if removed:
            self.save(kept, stats)
        return removed
