"""Tích hợp luồng đầu-cuối với MOCK LLM + embedding băm. KHÔNG thay thế kiểm thử với API/Model thật."""
from src.graph_builder import build_graph, extract_triplets
from src.graphrag import graph_rag
from src.rag import flat_rag
from src.storage import TripletStore


def test_flat_rag_retries_with_more_evidence(monkeypatch):
    from types import SimpleNamespace

    from src.models import Chunk
    from src.rag import INSUFFICIENT

    chunks = [Chunk(chunk_id=f"C{i}", document_id="P001", page=i, text=text)
              for i, text in enumerate(["Giới thiệu", "Tìm thông tin 72,73%", "Ý tưởng giảng dạy 57,02%"], 1)]

    def search(_query, ids, limit, expected):
        assert ids == ["P001"] and expected == {"P001": "current"}
        return [(c, 1 / c.page) for c in chunks[:limit]], []

    def reply(_llm, _question, context, used):
        answer = "Học tập 72,73%; giảng dạy 57,02%." if "57,02%" in context else INSUFFICIENT
        return answer, [], SimpleNamespace(model="mock", input_tokens=10, output_tokens=10), 0.1

    monkeypatch.setattr("src.rag.generate_answer", reply)
    result = flat_rag("So sánh hai mục đích", store=SimpleNamespace(search=search),
                      embedder=SimpleNamespace(embed_query=lambda q: [1]), llm=None,
                      doc_ids=["P001"], expected_keys={"P001": "current"}, top_k=1, max_context_chars=300)
    assert not result.insufficient and "57,02%" in result.answer
    assert [r["page"] for r in result.retrieved] == [1, 2, 3]
    assert result.trace["expanded_retrieval"]


def test_graphrag_reuses_flat_answer_when_graph_is_empty(monkeypatch):
    from types import SimpleNamespace
    from src.rag import RAGResult

    def unexpected_call(*args, **kwargs):
        raise AssertionError("GraphRAG fallback already has a Flat RAG answer")

    monkeypatch.setattr("src.graphrag.flat_rag", unexpected_call)
    flat = RAGResult(method="Flat RAG", question="Q", answer="A")
    result = graph_rag("Q", graph=build_graph([]), store=SimpleNamespace(chunk_lookup=lambda _: {}),
                       embedder=None, llm=None, doc_ids=["P001"], expected_keys=None,
                       top_k=4, hops=2, max_context_chars=4000, flat_result=flat)
    assert result.answer == "A" and result.trace["reused_flat_result"]
    assert flat.method == "Flat RAG" and not flat.trace


def _graph(corpus, llm):
    trips, stats = extract_triplets(corpus.store.chunks_for(["P001", "P002"]), llm)
    TripletStore(corpus.paths).save(trips, stats)
    return build_graph(TripletStore(corpus.paths).load()[0])


def test_flat_rag_flow(corpus, llm, embedder, settings):
    r = flat_rag("ChatGPT ảnh hưởng động lực học tập?", store=corpus.store, embedder=embedder, llm=llm,
                 doc_ids=["P001", "P002"], expected_keys=corpus.expected_keys(settings), top_k=3,
                 max_context_chars=3000)
    assert len(r.retrieved) <= 3 and r.retrieved[0]["score"] >= r.retrieved[-1]["score"]
    assert "P999" not in r.answer and r.invalid_citations == [("P999", 9)]  # nguồn bịa bị loại
    assert r.input_tokens == 300 and r.retrieval_s >= 0 and r.context_chars <= 3200


def test_flat_rag_scope_and_stale_warning(corpus, llm, embedder, settings):
    from src.config import Settings
    r = flat_rag("giảng viên", store=corpus.store, embedder=embedder, llm=llm, doc_ids=["P002"],
                 expected_keys=corpus.expected_keys(settings), top_k=5, max_context_chars=3000)
    assert {x["document_id"] for x in r.retrieved} == {"P002"}
    new = Settings(**{**settings.__dict__, "chunk_size": 900})
    r2 = flat_rag("giảng viên", store=corpus.store, embedder=embedder, llm=llm, doc_ids=["P002"],
                  expected_keys=corpus.expected_keys(new), top_k=5, max_context_chars=3000)
    assert r2.insufficient and r2.warnings and not r2.model  # index lỗi thời → không gọi LLM


def test_graphrag_uses_graph_traversal_not_just_vectors(corpus, llm, embedder, settings):
    g = _graph(corpus, llm)
    r = graph_rag("ChatGPT tác động thế nào đến động lực học tập?", graph=g, store=corpus.store, embedder=embedder,
                  llm=llm, doc_ids=["P001", "P002"], expected_keys=corpus.expected_keys(settings), top_k=3, hops=2,
                  max_context_chars=4000, hybrid_vector_k=0)
    assert r.method == "GraphRAG" and not r.trace["fallback"]
    assert r.trace["seed_entities"] and r.trace["retrieved_edges"] and r.trace["source_chunks"]
    assert r.trace["graph_hops"] >= 1 and r.trace["context_size"] == r.context_chars
    assert all(x["origin"] == "graph" for x in r.retrieved)
    system, user = llm._backend.calls[-1]
    assert "QUAN HỆ ĐỒ THỊ" in user and "—[tác động đến]→" in user  # graph context thật sự vào prompt


def test_graphrag_fallback_is_explicit(corpus, llm, embedder, settings):
    g = _graph(corpus, llm)
    r = graph_rag("thời tiết hôm nay thế nào", graph=g, store=corpus.store, embedder=embedder, llm=llm,
                  doc_ids=["P001", "P002"], expected_keys=corpus.expected_keys(settings), top_k=3, hops=2,
                  max_context_chars=3000)
    assert "fallback" in r.method.lower() and r.trace["fallback"] and r.trace["fallback_reason"]


def test_graphrag_respects_document_scope(corpus, llm, embedder, settings):
    g = _graph(corpus, llm)
    r = graph_rag("ChatGPT tác động đến động lực học tập", graph=g, store=corpus.store, embedder=embedder, llm=llm,
                  doc_ids=["P002"], expected_keys=corpus.expected_keys(settings), top_k=3, hops=2,
                  max_context_chars=3000, hybrid_vector_k=0)
    assert all(x["document_id"] == "P002" for x in r.retrieved)
