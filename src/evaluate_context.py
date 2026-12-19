"""Measure the CONTEXT: do the chunks given to the model contain the answer?

evaluate_retrieval.py ranks PAGES. But the model does not read pages: it
reads the top k CHUNKS of src/retrieve.py. Session 6 showed the gap: a
right page in the top 5 pages for 23 questions out of 26, but in the 6
chunks actually sent for only 21. So here we measure exactly what the
model receives:

  * context hit@k : one of the first k chunks is on an expected page,
  * MRR           : 1 / rank of the first such chunk (0 if not in the top 20).

and we compare variants of the search, for free (no language model):
  * hybrid        : BM25 + embeddings fused with RRF (what session 6 used),
  * +rerank_*     : the same, then the 30 best re-ordered by a cross-encoder,
                    a small fast one (MiniLM) and a large one (BGE).

Each k costs tokens: one chunk is about 450 input tokens for the model.

Run:  python -m src.evaluate_context
"""

import sys
import time

import duckdb

from src.evaluate_retrieval import first_hit_rank, load_questions

# Cross-encoders compared (multilingual). Downloaded once: ~0.5 GB and ~2.3 GB.
RERANKERS = {
    "+rerank_minilm": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    "+rerank_bge": "BAAI/bge-reranker-v2-m3",
}

KS = (3, 6, 10, 15)
MAX_K = 20


def context_ranks(questions: list[dict], search) -> list[dict]:
    """For each question: rank of the first chunk on an expected page.
    search(question_text, doc_id, k) returns chunks, best first."""
    results = []
    for q in questions:
        pages = [c["page_number"] for c in search(q["question"], q["doc_id"], MAX_K)]
        results.append({"question_id": q["question_id"],
                        "rank": first_hit_rank(pages, q["pages"])})
    return results


def summarize(results: list[dict]) -> dict:
    n = len(results)
    summary = {f"hit@{k}": sum(1 for r in results if r["rank"] and r["rank"] <= k) / n
               for k in KS}
    summary["MRR"] = sum(1 / r["rank"] for r in results if r["rank"]) / n
    return summary


def main() -> int:
    from src.config import DB_PATH
    from src.embed import Embedder
    from src.rerank import Reranker
    from src.retrieve import ChunkRetriever

    questions = load_questions()  # questions with an expected page
    print(f"{len(questions)} questions with an expected page.\n")
    embedder = Embedder()
    variants = {"hybrid": None} | {name: Reranker(model) for name, model in RERANKERS.items()}

    all_results, seconds = {}, {}
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        for name, reranker in variants.items():
            retriever = ChunkRetriever(con, embedder, reranker=reranker)
            start = time.perf_counter()
            all_results[name] = context_ranks(
                questions, lambda text, doc_id, k: retriever.search(text, doc_id, k=k))
            seconds[name] = (time.perf_counter() - start) / len(questions)

    names = list(all_results)
    print(f"{'question':<10}" + "".join(f"{n:>16}" for n in names))
    for i, q in enumerate(questions):
        ranks = [all_results[n][i]["rank"] or "-" for n in names]
        print(f"{q['question_id']:<10}" + "".join(f"{r!s:>16}" for r in ranks))

    print()
    metrics = list(summarize(all_results[names[0]]))
    print(f"{'':<16}" + "".join(f"{m:>9}" for m in metrics) + "   s/question")
    for name in names:
        s = summarize(all_results[name])
        print(f"{name:<16}" + "".join(f"{s[m]:>9.2f}" for m in metrics) + f"   {seconds[name]:>8.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
