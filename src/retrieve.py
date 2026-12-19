"""Hybrid retrieval at CHUNK level, for answering questions.

evaluate_retrieval.py compares methods on pages. To answer, the language
model needs the chunks themselves (their text), so here we fuse the
BM25 ranking and the semantic ranking of chunks with RRF and return the
best chunks with their company and page.
"""

import duckdb

from src.bm25 import BM25
from src.embed import semantic_search
from src.hybrid import rrf


class ChunkRetriever:
    def __init__(self, con: duckdb.DuckDBPyConnection, embedder, candidates: int = 50):
        self.con = con
        self.embedder = embedder
        self.candidates = candidates
        rows = con.execute("""
            SELECT c.chunk_id, c.doc_id, d.company, c.page_number, c.text
            FROM chunks c JOIN documents d USING (doc_id)
            ORDER BY c.chunk_id
        """).fetchall()
        self.chunks = {r[0]: {"chunk_id": r[0], "doc_id": r[1], "company": r[2],
                              "page_number": r[3], "text": r[4]} for r in rows}
        # one BM25 index per report, plus one for the whole corpus
        self.ids_by_doc: dict[str | None, list[str]] = {None: [r[0] for r in rows]}
        for r in rows:
            self.ids_by_doc.setdefault(r[1], []).append(r[0])
        self._bm25: dict[str | None, BM25] = {}

    def _bm25_index(self, doc_id: str | None) -> BM25:
        if doc_id not in self._bm25:  # built on first use (the global one is the slowest)
            self._bm25[doc_id] = BM25([self.chunks[i]["text"] for i in self.ids_by_doc[doc_id]])
        return self._bm25[doc_id]

    def search(self, question: str, doc_id: str | None = None, k: int = 6) -> list[dict]:
        ids = self.ids_by_doc.get(doc_id, [])
        keyword = [ids[i] for i, _ in self._bm25_index(doc_id).top(question, self.candidates)] if ids else []
        vector = self.embedder.embed_query(question)
        semantic = [row[0] for row in semantic_search(self.con, vector, doc_id, self.candidates)]
        return [self.chunks[cid] for cid in rrf([keyword, semantic])[:k]]
