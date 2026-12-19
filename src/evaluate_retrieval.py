"""Measure retrieval: does the search bring back the page of the answer?

For every question of data/eval_questions.csv (except type "none"), we
search the report of that question and look at the top k distinct pages:

  * hit@k (recall@k): is one of the expected pages in the top k?
  * MRR (mean reciprocal rank): 1 if the right page is 1st, 1/2 if 2nd,
    1/3 if 3rd... 0 if absent from the top 10. Averaged over questions.

We compare several "retrievers" on exactly the same questions:
  * bm25_pages      : BM25 keywords, one unit = one whole page,
  * bm25_chunks     : BM25 keywords, one unit = one chunk,
  * semantic_chunks : embeddings (meaning), one unit = one chunk,
  * hybrid_*        : the two methods fused with RRF (src/hybrid.py).

Run:  python -m src.evaluate_retrieval
"""

import csv
import sys
from collections.abc import Callable
from pathlib import Path

import duckdb

from src.bm25 import BM25
from src.config import DB_PATH, EVAL_PATH
from src.hybrid import hybrid_retriever

KS = (1, 3, 5, 10)
MAX_K = max(KS)

# A retriever takes a question (a dict from the CSV) and returns page
# numbers of the question's report, best first (duplicates allowed).
Retriever = Callable[[dict], list[int]]


def load_questions(path: Path = EVAL_PATH) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    questions = []
    for r in rows:
        if r["type"] == "none":
            continue  # nothing to retrieve: tested later, at answer time
        pages = {int(p) for p in r["page_number"].split(";") if p.strip()}
        questions.append({**r, "pages": pages})
    return questions


def load_units(unit: str, db_path=DB_PATH) -> list[tuple[str, int, str]]:
    """Return (doc_id, page_number, text) for 'pages' or 'chunks'."""
    table = {"pages": "pages", "chunks": "chunks"}[unit]
    with duckdb.connect(str(db_path), read_only=True) as con:
        return con.execute(
            f"SELECT doc_id, page_number, text FROM {table} ORDER BY ALL"
        ).fetchall()


def bm25_retriever(units: list[tuple[str, int, str]]) -> Retriever:
    """One BM25 index per report; search only the question's report."""
    by_doc: dict[str, list[tuple[int, str]]] = {}
    for doc_id, page, text in units:
        by_doc.setdefault(doc_id, []).append((page, text))
    indexes = {doc: BM25([t for _, t in items]) for doc, items in by_doc.items()}

    def retrieve(q: dict) -> list[int]:
        if q["doc_id"] not in indexes:
            return []
        items = by_doc[q["doc_id"]]
        # take more results than needed: several may come from the same page
        return [items[i][0] for i, _ in indexes[q["doc_id"]].top(q["question"], MAX_K * 5)]

    return retrieve


def semantic_retriever(con, embedder) -> Retriever:
    from src.embed import semantic_search

    def retrieve(q: dict) -> list[int]:
        vector = embedder.embed_query(q["question"])
        return [page for _, _, page, _, _ in semantic_search(con, vector, q["doc_id"], MAX_K * 5)]

    return retrieve


def first_hit_rank(ranked_pages: list[int], expected: set[int]) -> int | None:
    """1-based rank of the first result on an expected page, or None."""
    for rank, page in enumerate(ranked_pages, start=1):
        if page in expected:
            return rank
    return None


def unique_pages(pages: list[int], k: int) -> list[int]:
    """Keep each page once, in order: several chunks of the same page
    must not fill several places of the top k."""
    seen: list[int] = []
    for p in pages:
        if p not in seen:
            seen.append(p)
    return seen[:k]


def evaluate(questions: list[dict], retriever: Retriever, max_k: int = MAX_K) -> list[dict]:
    """One result row per question: rank of the first good page."""
    results = []
    for q in questions:
        ranked_pages = unique_pages(retriever(q), max_k)
        results.append({
            "question_id": q["question_id"],
            "type": q["type"],
            "rank": first_hit_rank(ranked_pages, q["pages"]),
            "top_pages": ranked_pages[:5],
        })
    return results


def summarize(results: list[dict]) -> dict:
    n = len(results)
    summary = {f"hit@{k}": sum(1 for r in results if r["rank"] and r["rank"] <= k) / n
               for k in KS}
    summary["MRR"] = sum(1 / r["rank"] for r in results if r["rank"]) / n
    return summary


def has_embeddings(db_path=DB_PATH) -> bool:
    with duckdb.connect(str(db_path), read_only=True) as con:
        return bool(con.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name = 'chunk_embeddings'"
        ).fetchone()[0])


def main() -> int:
    questions = load_questions()
    print(f"{len(questions)} questions with an expected page.\n")

    retrievers: dict[str, Retriever] = {
        "bm25_pages": bm25_retriever(load_units("pages")),
        "bm25_chunks": bm25_retriever(load_units("chunks")),
    }
    con = None
    if has_embeddings():
        from src.embed import Embedder
        con = duckdb.connect(str(DB_PATH), read_only=True)
        semantic = semantic_retriever(con, Embedder())
        retrievers["semantic_chunks"] = semantic
        retrievers["hybrid_pages"] = hybrid_retriever(retrievers["bm25_pages"], semantic)
        retrievers["hybrid_chunks"] = hybrid_retriever(retrievers["bm25_chunks"], semantic)
    else:
        print("(no embeddings yet: run python -m src.embed to add semantic search)\n")

    all_results = {name: evaluate(questions, r) for name, r in retrievers.items()}
    if con:
        con.close()

    # Per question: the rank of the right page for each retriever.
    names = list(all_results)
    print(f"{'question':<10}{'type':<11}" + "".join(f"{n:>17}" for n in names))
    for i, q in enumerate(questions):
        ranks = [all_results[n][i]["rank"] or "-" for n in names]
        print(f"{q['question_id']:<10}{q['type']:<11}" + "".join(f"{r!s:>17}" for r in ranks))

    print()
    metrics = list(summarize(all_results[names[0]]))
    print(f"{'':<17}" + "".join(f"{m:>9}" for m in metrics))
    for name in names:
        s = summarize(all_results[name])
        print(f"{name:<17}" + "".join(f"{s[m]:>9.2f}" for m in metrics))
    return 0


if __name__ == "__main__":
    sys.exit(main())
