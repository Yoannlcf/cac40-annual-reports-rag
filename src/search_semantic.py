"""Ask a question, get the closest chunks by meaning.

Run:  python -m src.search_semantic "Qui dirige BNP Paribas ?" bnp_2025
      (the second argument, a doc_id, is optional)
"""

import sys

import duckdb

from src.config import DB_PATH
from src.embed import Embedder, semantic_search


def main() -> int:
    if len(sys.argv) < 2:
        print('Usage: python -m src.search_semantic "question" [doc_id]')
        return 1
    question = sys.argv[1]
    doc_id = sys.argv[2] if len(sys.argv) > 2 else None
    query_vector = Embedder().embed_query(question)
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        results = semantic_search(con, query_vector, doc_id, k=5)
    for chunk_id, doc, page, score, text in results:
        print(f"\n[{doc}, p. {page}] score {score:.3f}\n  {text[:300]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
