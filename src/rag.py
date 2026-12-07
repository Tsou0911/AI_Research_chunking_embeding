"""Flat RAG: câu hỏi → embedding → cosine top-k → ngữ cảnh → LLM → kiểm chứng citation."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Optional

from .citations import format_citation, sanitize_answer
from .embeddings import Embedder
from .llm_client import LLMClient, LLMError
from .models import Chunk
from .prompts import render
from .vector_store import VectorStore

INSUFFICIENT = "Không đủ thông tin trong tài liệu đã chọn để trả lời câu hỏi này."


@dataclass
class RAGResult:
    method: str
    question: str
    answer: str = ""
    insufficient: bool = False
    retrieved: list[dict] = field(default_factory=list)  # chunk + score + origin
    invalid_citations: list[tuple[str, int]] = field(default_factory=list)
    context_chars: int = 0
    retrieval_s: float = 0.0
    generation_s: float = 0.0
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    model: str = ""
    trace: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def build_context(blocks: list[tuple[Chunk, str]], max_chars: int) -> tuple[str, list[Chunk]]:
    """blocks: (chunk, nhãn phụ). Cắt theo ngân sách ký tự; chunk đầu tiên luôn được giữ (cắt ngắn nếu cần)."""
    parts, used, total = [], [], 0
    for ch, tag in blocks:
        head = f"{format_citation(ch.document_id, ch.page)} (chunk {ch.chunk_id}{tag})\n"
        body = ch.text
        room = max_chars - total - len(head)
        if room < 80 and used:
            break
        if len(body) > room:
            if used and room < len(body) * 0.5:
                break
            body = body[: max(room, 80)].rstrip() + " …"
        parts.append(head + body)
        used.append(ch)
        total += len(head) + len(body) + 2
    return "\n\n".join(parts), used


def generate_answer(llm: LLMClient, question: str, context: str, used: list[Chunk],
                    graph_note: str = "", extra_allowed: set[tuple[str, int]] | None = None):
    system, user = render("answer_question", context=context, question=question, graph_note=graph_note)
    t0 = time.perf_counter()
    resp = llm.complete(system, user, temperature=0.1, max_tokens=900)
    gen_s = time.perf_counter() - t0
    if not resp.text.strip():
        raise LLMError(f"Model {resp.model} trả về phản hồi trống. Hãy thử lại hoặc kiểm tra giới hạn đầu ra của model.")
    allowed = {(c.document_id, c.page) for c in used} | (extra_allowed or set())
    answer, invalid = sanitize_answer(resp.text.strip(), allowed)
    return answer, invalid, resp, gen_s


def flat_rag(question: str, *, store: VectorStore, embedder: Embedder, llm: LLMClient, doc_ids: list[str],
             expected_keys: dict[str, str] | None, top_k: int, max_context_chars: int) -> RAGResult:
    res = RAGResult(method="Flat RAG", question=question)
    t0 = time.perf_counter()
    qv = embedder.embed_query(question)
    hits, skipped = store.search(qv, doc_ids, top_k, expected_keys)
    res.retrieval_s = time.perf_counter() - t0
    if skipped:
        res.warnings.append(f"Bỏ qua tài liệu chưa có index hợp lệ: {', '.join(skipped)} (hãy xử lý lại).")
    if not hits:
        res.answer, res.insufficient = INSUFFICIENT, True
        return res
    context, used = build_context([(c, "") for c, _ in hits], max_context_chars)
    answer, invalid, resp, gen_s = generate_answer(llm, question, context, used)
    expanded = False
    if answer.startswith("Không đủ thông tin"):
        started = time.perf_counter()
        wider_hits, _ = store.search(qv, doc_ids, max(64, top_k), expected_keys)
        wider_context, wider_used = build_context([(c, "") for c, _ in wider_hits],
                                                   max(50_000, max_context_chars))
        res.retrieval_s += time.perf_counter() - started
        if wider_context != context:
            answer, invalid, retry_resp, retry_s = generate_answer(llm, question, wider_context, wider_used)
            input_tokens = (resp.input_tokens + retry_resp.input_tokens
                            if resp.input_tokens is not None and retry_resp.input_tokens is not None else None)
            output_tokens = (resp.output_tokens + retry_resp.output_tokens
                             if resp.output_tokens is not None and retry_resp.output_tokens is not None else None)
            resp, gen_s = retry_resp, gen_s + retry_s
            hits, context, used = wider_hits, wider_context, wider_used
            expanded = True
    scores = {c.chunk_id: s for c, s in hits}
    res.context_chars = len(context)
    res.retrieved = [{"chunk_id": c.chunk_id, "document_id": c.document_id, "page": c.page,
                      "score": round(scores[c.chunk_id], 4), "text": c.text, "origin": "vector"} for c in used]
    res.answer, res.invalid_citations = answer, invalid
    res.insufficient = answer.startswith("Không đủ thông tin")
    res.generation_s, res.model = gen_s, resp.model
    res.input_tokens, res.output_tokens = (input_tokens, output_tokens) if expanded else (resp.input_tokens, resp.output_tokens)
    res.trace = {"query": question, "top_k": top_k, "expanded_retrieval": expanded,
                 "chunks": [r["chunk_id"] for r in res.retrieved]}
    return res
