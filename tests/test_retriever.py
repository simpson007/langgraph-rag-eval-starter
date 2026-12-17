from pathlib import Path

from agent_kit.rag.chunker import chunk_document
from agent_kit.rag.retriever import HybridRetriever


CORPUS_PATH = Path(__file__).resolve().parents[1] / "data" / "corpus.json"


def test_chunk_document_preserves_overlap_and_metadata():
    long_text = "A" * 500
    chunks = chunk_document(
        doc_id="doc_long",
        title="Long Doc",
        category="test",
        content=long_text,
        chunk_size=200,
        overlap=50,
    )
    assert len(chunks) == 3
    assert chunks[0].chunk_id == "doc_long#0"
    assert chunks[1].chunk_index == 1
    assert chunks[0].doc_id == "doc_long"


def test_hybrid_rrf_retrieves_exact_error_codes_and_chinese_queries():
    retriever = HybridRetriever.from_corpus_file(CORPUS_PATH, rrf_k=60)

    err_hits = retriever.search("ERR_CONNECTION_RESET 或 SQLSTATE 40001 为什么纯向量召回弱", mode="hybrid", top_k=3)
    assert err_hits
    assert err_hits[0].chunk.doc_id == "doc_rag_rrf"

    utf8_hits = retriever.search("SSE 流式读取中文乱码怎么处理", mode="hybrid", top_k=3)
    assert utf8_hits
    assert utf8_hits[0].chunk.doc_id == "doc_sse_utf8"
