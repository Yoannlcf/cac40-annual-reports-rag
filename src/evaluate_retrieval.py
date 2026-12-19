"""Measure retrieval: does the search bring back the page of the answer?

For every question of data/eval_questions.csv (except type "none"), we
search the report of that question and look at the top k results:

  * hit@k (recall@k): is one of the expected pages in the top k?
  * MRR (mean reciprocal rank): 1 if the right page is 1st, 1/2 if 2nd,
    1/3 if 3rd... 0 if absent from the top 10. Averaged over questions.

We compare two ways of cutting the reports, with the same BM25 search:
  * pages  : one unit = one whole page,
  * chunks : one unit = one chunk (src/chunk.py).

Run:  python -m src.evaluate_retrieval
"""

import csv
import sys
from pathlib import Path

import duckdb

from src.bm25 import BM25
from src.config import DB_PATH, EVAL_PATH

KS = (1, 3, 5, 10)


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


def evaluate(questions: list[dict], units: list[tuple[str, int, str]],
             max_k: int = max(KS)) -> list[dict]:
    """One result row per question: rank of the first good page.

    Results are always compared as a list of distinct pages, so that
    pages and chunks are judged on the same ground."""
    by_doc: dict[str, list[tuple[int, str]]] = {}
    for doc_id, page, text in units:
        by_doc.setdefault(doc_id, []).append((page, text))
    indexes = {doc: BM25([t for _, t in items]) for doc, items in by_doc.items()}

    results = []
    for q in questions:
        items = by_doc.get(q["doc_id"], [])
        # take more results than needed: several may come from the same page
        top = indexes[q["doc_id"]].top(q["question"], max_k * 5) if items else []
        ranked_pages = unique_pages([items[i][0] for i, _ in top], max_k)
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


def main() -> int:
    questions = load_questions()
    print(f"{len(questions)} questions with an expected page.\n")

    summaries = {}
    for unit in ("pages", "chunks"):
        results = evaluate(questions, load_units(unit))
        summaries[unit] = summarize(results)
        print(f"--- BM25 on {unit} ---")
        for r in results:
            rank = r["rank"] or "-"
            print(f"  {r['question_id']} ({r['type']:<9}) rank {rank!s:>2}   top pages {r['top_pages']}")
        print()

    header = "".join(f"{m:>9}" for m in summaries["pages"])
    print(f"{'':<10}{header}")
    for unit, s in summaries.items():
        print(f"{unit:<10}" + "".join(f"{v:>9.2f}" for v in s.values()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
