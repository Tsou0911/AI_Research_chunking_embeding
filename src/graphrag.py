"""Lightweight GraphRAG (Graph-enhanced RAG): ngữ cảnh = quan hệ từ graph traversal + chunk bằng chứng của các quan hệ đó
(+ tùy chọn vài chunk vector bổ sung). Không seed → fallback Flat RAG và ghi rõ."""
from __future__ import annotations

import time
from dataclasses import replace

from .citations import format_citation
from .embeddings import Embedder
from .graph_builder import filter_graph
from .graph_retriever import retrieve
from .llm_client import LLMClient
from .rag import INSUFFICIENT, RAGResult, build_context, flat_rag, generate_answer
from .vector_store import VectorStore

GRAPH_NOTE = ("- Phần 'QUAN HỆ ĐỒ THỊ' do AI trích xuất, chỉ là gợi ý định hướng. Chỉ khẳng định một quan hệ khi có đoạn "
              "văn bản bằng chứng trong ngữ cảnh chứng minh nó.")


def graph_rag(question: str, *, graph, store: VectorStore, embedder: Embedder, llm: LLMClient, doc_ids: list[str],
              expected_keys: dict[str, str] | None, top_k: int, hops: int, max_context_chars: int,
              hybrid_vector_k: int = 2, flat_result: RAGResult | None = None) -> RAGResult:
    res = RAGResult(method="GraphRAG", question=question)
    t0 = time.perf_counter()
    g = filter_graph(graph, set(doc_ids))
    gr = retrieve(question, g, hops, embedder)
    lookup = store.chunk_lookup(doc_ids)
    graph_chunks = [(lookup[c["chunk_id"]], c) for c in gr.ranked_chunks if c["chunk_id"] in lookup][:top_k]

    if not gr.seeds or not graph_chunks:
        if not g.number_of_nodes():
            reason = "không có Knowledge Graph trong phạm vi tài liệu đã chọn"
        else:
            reason = "không tìm thấy seed entity" if not gr.seeds else "graph không có chunk bằng chứng"
        fb = flat_result or flat_rag(question, store=store, embedder=embedder, llm=llm, doc_ids=doc_ids,
                                     expected_keys=expected_keys, top_k=top_k, max_context_chars=max_context_chars)
        return replace(fb, method="GraphRAG → fallback Flat RAG",
                       trace={**fb.trace, "fallback": True, "fallback_reason": reason, "query": question,
                              "seed_entities": [], "reused_flat_result": flat_result is not None})

    # ngữ cảnh: quan hệ đồ thị (tối đa ~25% ngân sách) + chunk bằng chứng
    fact_lines, fact_budget, used_budget = [], int(max_context_chars * 0.25), 0
    allowed_extra: set[tuple[str, int]] = set()
    node_label = lambda n: g.nodes[n]["label"]
    for e in gr.edges:
        ev = e["evidences"][0]
        line = f"- {node_label(e['u'])} —[{e['relation']}]→ {node_label(e['v'])} {format_citation(ev['document_id'], ev['page'])}"
        if used_budget + len(line) > fact_budget:
            break
        fact_lines.append(line)
        used_budget += len(line) + 1
    blocks = [(ch, f", graph score {c['score']:.2f}") for ch, c in graph_chunks]
    vec_hits = []
    if hybrid_vector_k > 0:
        hits, skipped = store.search(embedder.embed_query(question), doc_ids, top_k + hybrid_vector_k, expected_keys)
        have = {c.chunk_id for c, _ in graph_chunks}
        vec_hits = [(c, s) for c, s in hits if c.chunk_id not in have][:hybrid_vector_k]
        blocks += [(c, f", vector {s:.2f}") for c, s in vec_hits]
    res.retrieval_s = time.perf_counter() - t0
    text_ctx, used = build_context(blocks, max_context_chars - used_budget - 60)
    context = "QUAN HỆ ĐỒ THỊ (gợi ý):\n" + "\n".join(fact_lines) + "\n\nĐOẠN VĂN BẢN BẰNG CHỨNG:\n" + text_ctx
    res.context_chars = len(context)
    used_ids = {u.chunk_id for u in used}
    vec_ids = {c.chunk_id for c, _ in vec_hits}
    score_of = {c["chunk_id"]: c["score"] for _, c in graph_chunks}
    res.retrieved = [{"chunk_id": u.chunk_id, "document_id": u.document_id, "page": u.page,
                      "score": round(score_of.get(u.chunk_id, 0.0), 4), "text": u.text,
                      "origin": "vector-bổ-sung" if u.chunk_id in vec_ids else "graph"} for u in used]
    # citation trong dòng quan hệ cũng hợp lệ nếu chunk bằng chứng đã nằm trong ngữ cảnh
    allowed_extra = {(u.document_id, u.page) for u in used}
    answer, invalid, resp, gen_s = generate_answer(llm, question, context, used, GRAPH_NOTE, allowed_extra)
    res.answer, res.invalid_citations = answer, invalid
    res.insufficient = answer.startswith("Không đủ thông tin")
    res.generation_s, res.model = gen_s, resp.model
    res.input_tokens, res.output_tokens = resp.input_tokens, resp.output_tokens
    res.trace = {
        "query": question, "fallback": False,
        "seed_entities": [{k: s[k] for k in ("label", "score", "method")} for s in gr.seeds],
        "retrieved_nodes": [{"label": node_label(n), "hop": h} for n, h in gr.nodes.items()],
        "retrieved_edges": [{"subject": node_label(e["u"]), "relation": e["relation"], "object": node_label(e["v"]),
                             "hop": e["hop"], "evidence_count": len(e["evidences"])} for e in gr.edges],
        "graph_hops": gr.hops_used, "hops_requested": hops, "source_chunks": [u.chunk_id for u in used],
        "graph_facts_in_context": len(fact_lines), "context_size": len(context),
    }
    return res
