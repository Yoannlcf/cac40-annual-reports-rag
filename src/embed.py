"""Step 3 of the RAG pipeline: turn every chunk into a vector (embedding).

An embedding model reads a text and returns a list of numbers (384 here)
that encodes its MEANING. Two texts that say the same thing with different
words get close vectors: "Qui dirige BNP Paribas ?" lands near
"Jean-Laurent Bonnafé, Directeur Général", which BM25 cannot see.

We store the vectors in DuckDB, next to the chunks, in a FLOAT[384] column,
and search them with array_cosine_similarity: no extra database needed.

The run is incremental: a chunk whose text and model did not change is
not embedded again (the first run takes a few minutes, the next ones
only process what changed).

Run:  python -m src.embed
"""

import hashlib
import sys
import time

import duckdb

from src.config import DB_PATH, EMBEDDING_MODEL


class Embedder:
    """Thin wrapper around sentence-transformers (imported lazily: it is slow
    to load, and the tests replace this class with a fake one)."""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dim = len(self.model.encode("passage: test"))  # 384 for e5-small

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        vectors = self.model.encode(
            [f"passage: {t}" for t in texts], batch_size=batch_size,
            normalize_embeddings=True, show_progress_bar=True,
        )
        return vectors.tolist()

    def embed_query(self, question: str) -> list[float]:
        return self.model.encode(f"query: {question}", normalize_embeddings=True).tolist()


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def build_embeddings(embedder, db_path=DB_PATH, batch_size: int = 256) -> dict:
    """Embed the chunks that are new or changed. Returns counts."""
    dim = embedder.dim
    with duckdb.connect(str(db_path)) as con:
        con.execute(f"""
            CREATE TABLE IF NOT EXISTS chunk_embeddings (
                chunk_id   VARCHAR PRIMARY KEY,
                model      VARCHAR NOT NULL,
                text_sha1  VARCHAR NOT NULL,
                embedding  FLOAT[{dim}] NOT NULL
            )
        """)
        # Embeddings of chunks that no longer exist, or that were made
        # from another text or another model, are thrown away.
        chunks = con.execute("SELECT chunk_id, text FROM chunks ORDER BY chunk_id").fetchall()
        current = {cid: text_hash(t) for cid, t in chunks}
        stored = dict(con.execute(
            "SELECT chunk_id, text_sha1 FROM chunk_embeddings WHERE model = ?",
            [embedder.model_name]).fetchall())
        stale = [cid for cid in con.execute("SELECT chunk_id FROM chunk_embeddings").fetchall()
                 if current.get(cid[0]) != stored.get(cid[0])]
        if stale:
            con.executemany("DELETE FROM chunk_embeddings WHERE chunk_id = ?", stale)

        todo = [(cid, t) for cid, t in chunks if stored.get(cid) != current[cid]]
        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            vectors = embedder.embed_passages([t for _, t in batch])
            con.executemany(
                "INSERT INTO chunk_embeddings VALUES (?, ?, ?, ?)",
                [(cid, embedder.model_name, current[cid], v) for (cid, _), v in zip(batch, vectors)],
            )
            print(f"  {min(start + batch_size, len(todo))}/{len(todo)} chunks embedded")
    return {"chunks": len(chunks), "embedded": len(todo), "removed": len(stale)}


def semantic_search(con, query_vector: list[float], doc_id: str | None = None,
                    k: int = 10) -> list[tuple]:
    """Return (chunk_id, doc_id, page_number, score, text), best first."""
    dim = len(query_vector)
    where = "WHERE c.doc_id = $doc" if doc_id else ""
    params = {"q": query_vector, "k": k}
    if doc_id:
        params["doc"] = doc_id
    return con.execute(f"""
        SELECT c.chunk_id, c.doc_id, c.page_number,
               array_cosine_similarity(e.embedding, $q::FLOAT[{dim}]) AS score,
               c.text
        FROM chunk_embeddings e JOIN chunks c USING (chunk_id)
        {where}
        ORDER BY score DESC
        LIMIT $k
    """, params).fetchall()


def main() -> int:
    t0 = time.time()
    print(f"Loading {EMBEDDING_MODEL} (downloaded once, then cached)...")
    embedder = Embedder()
    report = build_embeddings(embedder)
    print(f"{report['chunks']} chunks, {report['embedded']} embedded now, "
          f"{report['removed']} stale removed, in {time.time() - t0:.0f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
