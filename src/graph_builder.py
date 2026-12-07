"""Knowledge Graph: LLM trích triplet tự do → Pydantic → kiểm evidence trong chunk → chuẩn hóa → NetworkX MultiDiGraph → Pyvis.
Không ontology, không tự gộp thực thể 'na ná', không sinh quan hệ thêm."""
from __future__ import annotations

import re
import unicodedata
from typing import Callable, Optional

import networkx as nx
from pydantic import ValidationError

from .citations import quote_in_text
from .llm_client import FATAL, LLMClient, LLMError
from .models import Chunk, ExtractionResult, Triplet
from .prompts import render
from .storage import Paths, write_json

MAX_ENTITY, MAX_RELATION = 120, 80


def clean_label(name: str) -> str:
    s = " ".join(unicodedata.normalize("NFKC", name).split())
    return s.strip(" .,;:\"'()[]“”‘’")


def entity_key(name: str) -> str:
    return clean_label(name).casefold()


def is_useful_chunk(c: Chunk, min_chars: int = 150) -> bool:
    t = c.text.strip()
    if len(t) < min_chars:
        return False
    head = t[:60].casefold()
    if head.startswith(("tài liệu tham khảo", "references", "danh mục tài liệu")):
        return False
    digits = sum(ch.isdigit() for ch in t)
    return digits / max(1, len(t)) < 0.3


def validate_triplets(raw: ExtractionResult, chunk: Chunk) -> tuple[list[Triplet], dict]:
    """Điền id nguồn từ chunk thật, kiểm cấu trúc + evidence phải nằm trong chunk."""
    stats = {"raw": len(raw.triplets), "invalid": 0, "evidence_missing": 0, "id_corrected": 0, "accepted": 0}
    out: list[Triplet] = []
    for r in raw.triplets:
        if (r.document_id, r.page, r.chunk_id) != (chunk.document_id, chunk.page, chunk.chunk_id):
            stats["id_corrected"] += 1  # LLM thiếu/sai id → dùng id thật của chunk đang xử lý
        try:
            t = Triplet(subject=clean_label(r.subject), relation=" ".join(r.relation.split()), object=clean_label(r.object),
                        document_id=chunk.document_id, page=chunk.page, chunk_id=chunk.chunk_id, evidence=r.evidence)
        except ValidationError:
            stats["invalid"] += 1
            continue
        if (len(t.subject) > MAX_ENTITY or len(t.object) > MAX_ENTITY or len(t.relation) > MAX_RELATION
                or entity_key(t.subject) == entity_key(t.object)):
            stats["invalid"] += 1
            continue
        if not quote_in_text(t.evidence, chunk.text):
            stats["evidence_missing"] += 1
            continue
        out.append(t)
        stats["accepted"] += 1
    return out, stats


def dedupe_triplets(triplets: list[Triplet]) -> list[Triplet]:
    seen, out = set(), []
    for t in triplets:
        k = (entity_key(t.subject), t.relation.casefold(), entity_key(t.object), t.chunk_id, t.evidence.casefold())
        if k not in seen:
            seen.add(k)
            out.append(t)
    return out


def extract_triplets(chunks: list[Chunk], llm: LLMClient, progress: Optional[Callable[[float, str], None]] = None
                     ) -> tuple[list[Triplet], dict]:
    total = {"chunks": len(chunks), "raw": 0, "invalid": 0, "evidence_missing": 0, "id_corrected": 0,
             "accepted": 0, "errors": 0, "model": llm.model}
    result: list[Triplet] = []
    for i, ch in enumerate(chunks, start=1):
        system, user = render("extract_triplets", document_id=ch.document_id, page=ch.page,
                              chunk_id=ch.chunk_id, text=ch.text)
        try:
            raw, _ = llm.complete_json(system, user, ExtractionResult, max_tokens=1200)
        except FATAL:
            raise
        except LLMError:
            total["errors"] += 1
            continue
        ok, st = validate_triplets(raw, ch)
        for k in ("raw", "invalid", "evidence_missing", "id_corrected", "accepted"):
            total[k] += st[k]
        result.extend(ok)
        if progress:
            progress(i / len(chunks), f"Trích xuất {i}/{len(chunks)} chunk — {len(result)} bộ ba hợp lệ")
    result = dedupe_triplets(result)
    total["after_dedupe"] = len(result)
    return result, total


def build_graph(triplets: list[Triplet], include_inferred: bool = False) -> nx.MultiDiGraph:
    """Một cạnh cho mỗi (chủ thể, quan hệ, đối tượng); nhiều bằng chứng gộp trong edge['evidences']."""
    g = nx.MultiDiGraph()
    for t in triplets:
        if t.inferred and not include_inferred:
            continue
        s, o = entity_key(t.subject), entity_key(t.object)
        for key, label in ((s, t.subject), (o, t.object)):
            if key not in g:
                g.add_node(key, label=label, doc_ids=set())
            g.nodes[key]["doc_ids"].add(t.document_id)
        ek = t.relation.casefold()
        ev = {"document_id": t.document_id, "page": t.page, "chunk_id": t.chunk_id, "evidence": t.evidence}
        if g.has_edge(s, o, key=ek):
            evs = g[s][o][ek]["evidences"]
            if not any(e["chunk_id"] == ev["chunk_id"] and e["evidence"] == ev["evidence"] for e in evs):
                evs.append(ev)
        else:
            g.add_edge(s, o, key=ek, relation=t.relation, evidences=[ev], inferred=t.inferred)
    return g


def filter_graph(g: nx.MultiDiGraph, doc_ids: set[str] | None = None, entity_query: str = "",
                 relation_query: str = "") -> nx.MultiDiGraph:
    """Lọc theo tài liệu (giữ đúng bằng chứng của tài liệu đó), theo chuỗi thực thể/quan hệ."""
    out = nx.MultiDiGraph()
    eq, rq = entity_query.strip().casefold(), relation_query.strip().casefold()
    for u, v, k, d in g.edges(keys=True, data=True):
        evs = [e for e in d["evidences"] if doc_ids is None or e["document_id"] in doc_ids]
        if not evs:
            continue
        if rq and rq not in d["relation"].casefold():
            continue
        if eq and eq not in g.nodes[u]["label"].casefold() and eq not in g.nodes[v]["label"].casefold():
            continue
        for n in (u, v):
            if n not in out:
                out.add_node(n, label=g.nodes[n]["label"], doc_ids=set(g.nodes[n]["doc_ids"]) & (doc_ids or g.nodes[n]["doc_ids"]))
        out.add_edge(u, v, key=k, relation=d["relation"], evidences=evs, inferred=d.get("inferred", False))
    return out


def graph_to_json(g: nx.MultiDiGraph) -> dict:
    return {
        "nodes": [{"id": n, "label": d["label"], "doc_ids": sorted(d["doc_ids"]), "degree": g.degree(n)} for n, d in g.nodes(data=True)],
        "edges": [{"source": u, "target": v, "relation": d["relation"], "inferred": d.get("inferred", False),
                   "evidences": d["evidences"]} for u, v, _, d in g.edges(keys=True, data=True)],
    }


def save_graph_json(g: nx.MultiDiGraph, paths: Paths) -> None:
    write_json(paths.graphs / "graph.json", graph_to_json(g))


def edges_table(g: nx.MultiDiGraph) -> list[dict]:
    rows = []
    for u, v, _, d in g.edges(keys=True, data=True):
        for e in d["evidences"]:
            rows.append({"Chủ thể": g.nodes[u]["label"], "Quan hệ": d["relation"], "Đối tượng": g.nodes[v]["label"],
                         "Tài liệu": e["document_id"], "Trang": e["page"], "Chunk": e["chunk_id"], "Bằng chứng": e["evidence"]})
    return rows


def _safe(text: str) -> str:
    """Nhãn/tooltip đến từ LLM+PDF không đáng tin: bỏ '<' '>' để không thể đóng thẻ <script> hoặc chèn HTML."""
    return str(text).replace("<", "‹").replace(">", "›")


def render_pyvis(g: nx.MultiDiGraph, height: str = "640px", max_nodes: int = 150) -> str:
    """HTML tự chứa (không cần CDN) — zoom/pan có sẵn; hover xem bằng chứng."""
    from pyvis.network import Network

    net = Network(height=height, width="100%", directed=True, bgcolor="#ffffff", font_color="#12284c",
                  cdn_resources="in_line")
    nodes = sorted(g.nodes, key=lambda n: -g.degree(n))[:max_nodes]
    ids = {n: f"n{i}" for i, n in enumerate(nodes)}  # ID nội bộ: khóa thực thể đến từ LLM, không đưa vào HTML
    for n in nodes:
        d = g.nodes[n]
        net.add_node(ids[n], label=_safe(d["label"]), title=_safe(f"{d['label']} — tài liệu: {', '.join(sorted(d['doc_ids']))}"),
                     color="#12284c" if g.degree(n) >= 3 else "#1aa6a6", size=14 + 3 * min(g.degree(n), 8),
                     font={"color": "#12284c", "size": 14})
    for u, v, _, d in g.edges(keys=True, data=True):
        if u in ids and v in ids:
            e0 = d["evidences"][0]
            title = f"{d['relation']}\n[{e0['document_id']}, trang {e0['page']}] {e0['evidence'][:160]}"
            net.add_edge(ids[u], ids[v], label=_safe(d["relation"]), title=_safe(title), color="#8aa0c0",
                         font={"size": 10, "align": "middle"})
    net.set_options('{"physics":{"stabilization":{"iterations":150}},"interaction":{"hover":true,"navigationButtons":true}}')
    return net.generate_html(notebook=False)
