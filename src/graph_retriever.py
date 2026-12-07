"""Truy xuất trên đồ thị: tìm seed node → mở rộng 1–2 hop (có giới hạn) → gom quan hệ → xếp hạng chunk bằng chứng."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from .citations import normalize_for_match
from .embeddings import Embedder
from .vector_store import cosine_similarity

STOP = {"và", "của", "là", "các", "những", "một", "có", "cho", "trong", "với", "được", "để", "về", "the", "of", "and", "ở", "từ", "này"}


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", normalize_for_match(text))


@dataclass
class GraphRetrieval:
    seeds: list[dict] = field(default_factory=list)
    nodes: dict[str, int] = field(default_factory=dict)  # node → hop
    edges: list[dict] = field(default_factory=list)
    ranked_chunks: list[dict] = field(default_factory=list)  # chunk_id, score, evidences
    hops_used: int = 0


def find_seeds(question: str, g: nx.MultiDiGraph, embedder: Embedder | None = None,
               max_seeds: int = 5, emb_threshold: float = 0.6) -> list[dict]:
    qn = normalize_for_match(question)
    qtok = {t for t in _tokens(question) if t not in STOP}
    found: dict[str, dict] = {}
    for n, d in g.nodes(data=True):
        label = normalize_for_match(d["label"])
        if len(label) >= 2 and re.search(rf"(?<!\w){re.escape(label)}(?!\w)", qn):
            found[n] = {"node": n, "label": d["label"], "score": 1.0, "method": "lexical-exact"}
            continue
        ntok = [t for t in _tokens(label) if t not in STOP]
        if ntok:
            ov = len(set(ntok) & qtok) / len(ntok)
            if ov >= 0.6 and any(len(t) >= 3 for t in set(ntok) & qtok):
                found[n] = {"node": n, "label": d["label"], "score": round(0.5 + 0.4 * ov, 3), "method": "lexical-token"}
    if embedder is not None and g.number_of_nodes():
        nodes = list(g.nodes)
        mat = embedder.embed_documents([g.nodes[n]["label"] for n in nodes])
        sims = cosine_similarity(embedder.embed_query(question), mat)
        for i in np.argsort(-sims)[:max_seeds]:
            if sims[i] >= emb_threshold and nodes[i] not in found:
                found[nodes[i]] = {"node": nodes[i], "label": g.nodes[nodes[i]]["label"],
                                   "score": round(float(sims[i]), 3), "method": "embedding"}
    seeds = sorted(found.values(), key=lambda s: (-s["score"], -g.degree(s["node"])))
    return seeds[:max_seeds]


def expand(g: nx.MultiDiGraph, seeds: list[str], hops: int, max_nodes: int = 40, max_edges: int = 60) -> GraphRetrieval:
    r = GraphRetrieval()
    r.nodes = {s: 0 for s in seeds}
    frontier, seen = list(seeds), set()
    for h in range(1, max(1, hops) + 1):
        nxt: list[str] = []
        for n in frontier:
            incident = list(g.out_edges(n, keys=True, data=True)) + list(g.in_edges(n, keys=True, data=True))
            for u, v, k, d in incident:
                eid = (u, v, k)
                if eid in seen:
                    continue
                other = v if u == n else u
                if other not in r.nodes and len(r.nodes) >= max_nodes:
                    continue
                if len(r.edges) >= max_edges:
                    break
                seen.add(eid)
                r.edges.append({"u": u, "v": v, "key": k, "relation": d["relation"], "hop": h,
                                "evidences": d["evidences"], "touches_seed": u in seeds or v in seeds})
                if other not in r.nodes:
                    r.nodes[other] = h
                    nxt.append(other)
        frontier = nxt
        r.hops_used = h
        if not frontier:
            break
    return r


def rank_chunks(r: GraphRetrieval) -> list[dict]:
    """Chunk bằng chứng của các cạnh đã duyệt; điểm = tổng 1/hop (+0.5 nếu cạnh chạm seed); khử trùng theo chunk_id."""
    scores: dict[str, dict] = {}
    for e in r.edges:
        w = 1.0 / e["hop"] + (0.5 if e["touches_seed"] else 0.0)
        for ev in e["evidences"]:
            s = scores.setdefault(ev["chunk_id"], {"chunk_id": ev["chunk_id"], "document_id": ev["document_id"],
                                                     "page": ev["page"], "score": 0.0, "relations": []})
            s["score"] += w
            s["relations"].append(e["relation"])
    return sorted(scores.values(), key=lambda s: -s["score"])


def retrieve(question: str, g: nx.MultiDiGraph, hops: int, embedder: Embedder | None = None,
             max_nodes: int = 40, max_edges: int = 60) -> GraphRetrieval:
    seeds = find_seeds(question, g, embedder)
    if not seeds:
        return GraphRetrieval()
    r = expand(g, [s["node"] for s in seeds], hops, max_nodes, max_edges)
    r.seeds = seeds
    r.ranked_chunks = rank_chunks(r)
    return r
