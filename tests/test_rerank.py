"""Re-ranking and context evaluation tests, with fake models (offline)."""

import duckdb

from src.embed import build_embeddings
from src.evaluate_context import context_ranks, summarize
from src.rerank import load_reranker
from src.retrieve import ChunkRetriever
from tests.test_embed import FakeEmbedder


class FakeReranker:
    """Scores a chunk by how many times it contains a chosen word."""

    def __init__(self, word):
        self.word = word
        self.seen = []

    def score(self, question, texts):
        self.seen.append(len(texts))
        return [float(t.lower().count(self.word)) for t in texts]


def make_retriever_db(tmp_path):
    db = tmp_path / "r.duckdb"
    with duckdb.connect(str(db)) as con:
        con.execute("CREATE TABLE documents (doc_id VARCHAR, company VARCHAR)")
        con.execute("INSERT INTO documents VALUES ('d', 'Demo SA')")
        con.execute("CREATE TABLE chunks (chunk_id VARCHAR, doc_id VARCHAR, page_number INTEGER, text VARCHAR)")
        con.executemany("INSERT INTO chunks VALUES (?, 'd', ?, ?)", [
            ("d_1", 1, "Le résultat net progresse, résultat net du groupe"),
            ("d_2", 2, "Le résultat net part du Groupe atteint 12 225 millions"),
            ("d_3", 3, "Neutralité carbone en 2050 pour le climat"),
        ])
    embedder = FakeEmbedder()
    build_embeddings(embedder, db_path=db)
    return db, embedder


def test_reranker_reorders_the_hybrid_candidates(tmp_path):
    db, embedder = make_retriever_db(tmp_path)
    with duckdb.connect(str(db), read_only=True) as con:
        plain = ChunkRetriever(con, embedder).search("résultat net ?", "d", k=2)
        reranker = FakeReranker("12 225")
        reranked = ChunkRetriever(con, embedder, reranker=reranker).search("résultat net ?", "d", k=2)
    assert plain[0]["page_number"] == 1          # BM25 and embeddings prefer page 1
    assert reranked[0]["page_number"] == 2       # the re-ranker found the figure
    assert reranker.seen == [3]                  # it read every candidate once


def test_rerank_pool_limits_what_the_reranker_reads(tmp_path):
    db, embedder = make_retriever_db(tmp_path)
    with duckdb.connect(str(db), read_only=True) as con:
        reranker = FakeReranker("12 225")
        ChunkRetriever(con, embedder, reranker=reranker, rerank_pool=2).search("résultat net ?", "d", k=2)
    assert reranker.seen == [2]


def test_context_ranks_count_chunks_not_pages():
    questions = [{"question_id": "q1", "question": "?", "doc_id": "d", "pages": {7}},
                 {"question_id": "q2", "question": "?", "doc_id": "d", "pages": {9}}]
    chunks = [{"page_number": p} for p in (3, 3, 3, 7)]   # page 3 three times, then 7
    results = context_ranks(questions, lambda text, doc_id, k: chunks[:k])
    assert [r["rank"] for r in results] == [4, None]  # 4th chunk, even if 2nd distinct page
    s = summarize(results)
    assert s["hit@3"] == 0 and s["hit@6"] == 0.5 and s["MRR"] == 0.125


def test_reranking_can_be_turned_off():
    assert load_reranker("none") is None and load_reranker("NONE") is None
