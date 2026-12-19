"""Embedding tests use a fake model: fast, offline, deterministic.

The fake turns a text into a vector of word counts over a tiny vocabulary,
so "similar words" means "similar vectors". That is enough to test the
plumbing (storage in DuckDB, incremental runs, cosine search), not the
quality of the real model: that is what evaluate_retrieval measures.
"""

import math

import duckdb

from src.embed import build_embeddings, semantic_search, text_hash
from src.evaluate_retrieval import evaluate, semantic_retriever

VOCAB = ["dirige", "directeur", "bonnafé", "résultat", "net", "climat", "carbone", "2050"]


class FakeEmbedder:
    model_name = "fake-model"
    dim = len(VOCAB)

    def __init__(self):
        self.calls = 0

    def _vec(self, text):
        words = text.lower().split()
        v = [float(sum(w.startswith(t) for w in words)) for t in VOCAB]
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_passages(self, texts):
        self.calls += len(texts)
        return [self._vec(t) for t in texts]

    def embed_query(self, question):
        return self._vec(question)


def make_db(tmp_path, chunks):
    db = tmp_path / "test.duckdb"
    with duckdb.connect(str(db)) as con:
        con.execute("CREATE TABLE chunks (chunk_id VARCHAR, doc_id VARCHAR, page_number INTEGER, text VARCHAR)")
        con.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?)", chunks)
    return db


CHUNKS = [
    ("d_p0001_c00", "d", 1, "Le résultat net progresse"),
    ("d_p0002_c00", "d", 2, "Jean-Laurent Bonnafé directeur général dirige le groupe"),
    ("d_p0003_c00", "d", 3, "Neutralité carbone en 2050 pour le climat"),
]


def test_text_hash_changes_with_text():
    assert text_hash("a") != text_hash("b")


def test_build_embeddings_is_incremental(tmp_path):
    db = make_db(tmp_path, CHUNKS)
    embedder = FakeEmbedder()

    first = build_embeddings(embedder, db_path=db)
    second = build_embeddings(embedder, db_path=db)
    assert first["embedded"] == 3 and second["embedded"] == 0

    with duckdb.connect(str(db)) as con:
        con.execute("UPDATE chunks SET text = 'Le climat change' WHERE chunk_id = 'd_p0003_c00'")
    third = build_embeddings(embedder, db_path=db)
    assert third == {"chunks": 3, "embedded": 1, "removed": 1}


def test_semantic_search_ranks_by_cosine(tmp_path):
    db = make_db(tmp_path, CHUNKS)
    embedder = FakeEmbedder()
    build_embeddings(embedder, db_path=db)

    with duckdb.connect(str(db), read_only=True) as con:
        top = semantic_search(con, embedder.embed_query("qui dirige ?"), doc_id="d", k=2)
    assert top[0][2] == 2                    # page of Bonnafé
    assert top[0][3] > top[1][3]             # scores are sorted


def test_semantic_retriever_in_evaluation(tmp_path):
    db = make_db(tmp_path, CHUNKS)
    embedder = FakeEmbedder()
    build_embeddings(embedder, db_path=db)
    questions = [{"question_id": "q1", "doc_id": "d", "type": "text",
                  "question": "ambition climat carbone", "pages": {3}}]
    with duckdb.connect(str(db), read_only=True) as con:
        results = evaluate(questions, semantic_retriever(con, embedder))
    assert results[0]["rank"] == 1
