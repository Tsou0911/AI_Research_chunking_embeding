import networkx as nx

from src.cache import DemoCache, corpus_fingerprint, make_key
from src.graph_builder import (build_graph, dedupe_triplets, entity_key, extract_triplets, filter_graph,
                               graph_to_json, is_useful_chunk, validate_triplets)
from src.graph_retriever import expand, find_seeds, retrieve
from src.models import Chunk, ExtractionResult, RawTriplet, Triplet
from src.note_generator import generate_document_note, generate_idea_note, note_to_markdown, select_chunks
from src.synthesis import build_matrix, compare, matrix_to_csv, matrix_to_markdown


def T(s, r, o, doc="P001", page=1, cid="P001_C001", ev="bằng chứng đủ dài"):
    return Triplet(subject=s, relation=r, object=o, document_id=doc, page=page, chunk_id=cid, evidence=ev)


CH = Chunk(chunk_id="P001_C001", document_id="P001", page=2,
           text="ChatGPT làm tăng động lực học tập của sinh viên đại học trong nghiên cứu này.")


def test_triplet_validation_evidence_and_ids():
    raw = ExtractionResult(triplets=[
        RawTriplet(subject="ChatGPT", relation="làm tăng", object="động lực học tập",
                   evidence="ChatGPT làm tăng động lực học tập", document_id="P009", page=7, chunk_id="X"),
        RawTriplet(subject="A", relation="gây ra", object="B", evidence="câu bịa không có trong chunk"),
        RawTriplet(subject="  ", relation="r", object="B", evidence="ChatGPT làm tăng động lực học tập"),
        RawTriplet(subject="Same", relation="r", object="same", evidence="ChatGPT làm tăng động lực học tập")])
    ok, st = validate_triplets(raw, CH)
    assert len(ok) == 1 and st["evidence_missing"] == 1 and st["invalid"] == 2
    assert (ok[0].document_id, ok[0].page, ok[0].chunk_id) == ("P001", 2, "P001_C001")  # id lấy từ chunk thật


def test_entity_not_fuzzy_merged_but_case_normalized():
    g = build_graph([T("ChatGPT", "hỗ trợ", "sinh viên"), T("chatgpt", "hỗ trợ", "Sinh viên", cid="P001_C002"),
                     T("ChatGPT 4", "hỗ trợ", "sinh viên")])
    assert entity_key("ChatGPT") == entity_key(" chatgpt ")
    assert g.number_of_nodes() == 3  # "ChatGPT 4" KHÔNG bị gộp với "ChatGPT"
    assert g.number_of_edges() == 2
    e = g["chatgpt"]["sinh viên"]["hỗ trợ"]
    assert len(e["evidences"]) == 2  # giữ nhiều bằng chứng cho cùng quan hệ


def test_multidigraph_keeps_multiple_relations_between_same_pair():
    g = build_graph([T("A", "gây ra", "B"), T("A", "phụ thuộc vào", "B")])
    assert isinstance(g, nx.MultiDiGraph) and g.number_of_edges() == 2


def test_inferred_relations_excluded_by_default():
    t = T("A", "r", "B"); t.inferred = True
    assert build_graph([t]).number_of_edges() == 0 and build_graph([t], include_inferred=True).number_of_edges() == 1


def test_dedupe_triplets():
    assert len(dedupe_triplets([T("A", "r", "B"), T("a", "R", "b")])) == 1


def test_useful_chunk_filter():
    assert not is_useful_chunk(Chunk(chunk_id="c", document_id="P1", page=1, text="ngắn"))
    assert not is_useful_chunk(Chunk(chunk_id="c", document_id="P1", page=1, text="Tài liệu tham khảo " + "x" * 300))
    assert is_useful_chunk(CH.model_copy(update={"text": CH.text * 3}))


def _graph():
    return build_graph([
        T("ChatGPT", "tác động đến", "động lực học tập", cid="C1", page=1),
        T("động lực học tập", "ảnh hưởng đến", "kết quả học tập", cid="C2", page=2),
        T("kết quả học tập", "đo bằng", "điểm số", cid="C3", page=3),
        T("Chatbot", "hỗ trợ", "giảng viên", doc="P002", cid="C4", page=1),
        T("giảng viên", "lo ngại về", "đạo văn", doc="P002", cid="C5", page=2)])


def test_find_seeds_lexical():
    g = _graph()
    seeds = find_seeds("ChatGPT ảnh hưởng thế nào?", g)
    assert seeds and seeds[0]["label"] == "ChatGPT" and seeds[0]["method"] == "lexical-exact"
    assert find_seeds("thời tiết hôm nay", g) == []


def test_graph_traversal_respects_hops():
    g = _graph()
    r1 = expand(g, ["chatgpt"], 1)
    assert set(r1.nodes) == {"chatgpt", "động lực học tập"} and r1.hops_used == 1
    r2 = expand(g, ["chatgpt"], 2)
    assert "kết quả học tập" in r2.nodes and "điểm số" not in r2.nodes
    r3 = expand(g, ["chatgpt"], 3)
    assert "điểm số" in r3.nodes
    assert "chatbot" not in r3.nodes  # thành phần liên thông khác không bị kéo vào


def test_graph_traversal_limits():
    g = nx.MultiDiGraph()
    for i in range(30):
        g.add_node(f"n{i}", label=f"n{i}", doc_ids={"P001"})
        if i:
            g.add_edge("n0", f"n{i}", key="r", relation="r", evidences=[{"document_id": "P001", "page": 1, "chunk_id": f"C{i}", "evidence": "e"}])
    r = expand(g, ["n0"], 2, max_nodes=10, max_edges=5)
    assert len(r.nodes) <= 10 and len(r.edges) <= 5


def test_retrieval_ranks_and_dedupes_chunks():
    g = _graph()
    r = retrieve("ChatGPT tác động thế nào", g, 2)
    ids = [c["chunk_id"] for c in r.ranked_chunks]
    assert ids[0] == "C1" and len(ids) == len(set(ids)) and "C4" not in ids


def test_filter_graph_by_document():
    sub = filter_graph(_graph(), {"P002"})
    assert {sub.nodes[n]["label"] for n in sub.nodes} == {"Chatbot", "giảng viên", "đạo văn"}
    assert filter_graph(_graph(), None, entity_query="chatgpt").number_of_edges() == 1
    assert graph_to_json(sub)["edges"][0]["evidences"]


def test_extract_with_mock_llm_rejects_fabricated_evidence(corpus, llm):
    chunks = corpus.store.chunks("P001")
    trips, stats = extract_triplets(chunks, llm)
    assert stats["evidence_missing"] == len(chunks) and stats["accepted"] == len(chunks)  # mỗi chunk 1 thật + 1 bịa
    assert all(t.subject == "ChatGPT" for t in trips) and trips
    assert all(t.evidence.lower().rstrip(".") in next(c.text for c in chunks if c.chunk_id == t.chunk_id).lower()
               for t in trips)


def test_note_evidence_verification_and_markdown(corpus, llm):
    n = generate_document_note("P001", "Bài A", corpus.store, llm)
    assert [e.verified for e in n.evidence] == [True, False] and n.unverified_count == 1
    assert n.evidence[0].page >= 1 and n.evidence[0].document_id == "P001"
    md = note_to_markdown(n, {"P001": "Bài A"})
    assert "AI tổng hợp" in md and "chưa xác minh" in md and "Nhận xét của người nghiên cứu" in md


def test_idea_note_spans_documents(corpus, llm, embedder, settings):
    n = generate_idea_note("AI trong giáo dục", corpus.store, embedder, llm, ["P001", "P002"],
                           corpus.expected_keys(settings), top_k=6)
    assert n.kind == "idea" and set(n.source_references) == {"P001", "P002"}


def test_select_chunks_even_coverage():
    chunks = [Chunk(chunk_id=f"C{i}", document_id="P1", page=1, text="x" * 100) for i in range(50)]
    picked, note = select_chunks(chunks, 1000)
    assert len(picked) == 10 and picked[0].chunk_id == "C0" and picked[-1].chunk_id != "C9" and "lấy đều" in note


def test_synthesis_matrix_and_compare(corpus, llm):
    from src.storage import NoteStore
    ns = NoteStore(corpus.paths)
    for d in ("P001", "P002"):
        ns.upsert(generate_document_note(d, d, corpus.store, llm))
    df = build_matrix(ns.all(), corpus.list())
    assert list(df["Mã"]) == ["P001", "P002"] and (df["Bằng chứng chưa xác minh"] == 1).all()
    assert "[P001, trang" in df.iloc[0]["Nguồn bằng chứng"]
    assert matrix_to_csv(df).startswith(b"\xef\xbb\xbf") and matrix_to_markdown(df).count("\n") == 4
    res, meta = compare(df, llm)
    assert res.next_questions and meta["unknown_doc_ids"] == []


def test_cache_validity_and_isolation(paths, corpus):
    cache = DemoCache(paths)
    fp = corpus_fingerprint(corpus.list())
    cfg = {"provider": "groq", "model": "m1", "top_k": 5, "api_key": "SECRET"}
    k = make_key("rag", fp, cfg, "câu hỏi 1")
    cache.put("rag", k, {"answer": "x"}, config=cfg, corpus_fp=fp, question="câu hỏi 1")
    assert cache.get("rag", k)["payload"]["answer"] == "x"
    assert "SECRET" not in (paths.cache / f"rag_{k}.json").read_text(encoding="utf-8")
    assert cache.get("rag", make_key("rag", fp, cfg, "câu hỏi 2")) is None  # câu hỏi khác → không dùng cache
    assert cache.get("rag", make_key("rag", fp, {**cfg, "model": "m2"}, "câu hỏi 1")) is None  # model khác
    assert cache.get("rag", make_key("rag", fp, {**cfg, "top_k": 3}, "câu hỏi 1")) is None  # cấu hình khác
    assert cache.get("rag", make_key("rag", "otherfp", cfg, "câu hỏi 1")) is None  # corpus khác
    assert make_key("rag", fp, {**cfg, "api_key": "KHÁC"}, "câu hỏi 1") == k  # key không ảnh hưởng khóa cache


def test_pyvis_html_neutralizes_markup_from_llm_text():
    from src.graph_builder import render_pyvis
    g = build_graph([T("</script><img src=x onerror=alert(1)>", "r<b>", "B", ev="bằng chứng đủ dài <script>")])
    html = render_pyvis(g)
    assert "<img" not in html and "</script><" not in html.replace("</script>\n", "")  # chỉ còn thẻ script hợp lệ của pyvis
    assert "\\u2039/script\\u203a" in html  # '<' '>' được vô hiệu hóa (JSON-escaped)
