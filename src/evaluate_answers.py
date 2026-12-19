"""Measure the answers: is the RAG right, does it cite the right page, does it refuse?

For every question of data/eval_questions.csv we run the full pipeline
(hybrid search in the question's report, then the language model) and score:

  * refusal  : on "none" questions the answer is absent, so found must be false;
               on the other questions found must be true.
  * correct  : the key facts of expected_answer are in the answer (rule-based,
               see key_facts). Questions of type "text" are long sentences: no
               rule can judge them, so they are printed for a human to read.
  * citation : at least one cited page is one of the expected pages.
  * cost     : tokens in and out, converted to dollars.

Every API call costs money, so each answer is saved in
data/answers/<model>_<effort>[_<reranker>].jsonl and never asked again: running the
script a second time only re-scores. Use --fresh to ask everything again.

Run:  python -m src.evaluate_answers
      RAG_LLM_MODEL=claude-haiku-5-5 python -m src.evaluate_answers   (compare a model)
"""

import csv
import json
import re
import sys
import unicodedata
from collections.abc import Callable
from pathlib import Path

from src.config import DATA_DIR, EVAL_PATH, LLM_EFFORT, LLM_MODEL, RERANK_MODEL, TOP_K_CHUNKS
from src.generate import generate_answer

ANSWERS_DIR = DATA_DIR / "answers"

# Dollars per million tokens (input, output). Source: Anthropic pricing page.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

# Words that carry no fact: units and small words of expected answers.
NOISE = {"millions", "milliards", "euros", "dollars", "dans", "avec", "pour", "sont", "leur"}


# ---------- text normalisation ----------

def normalize(text: str) -> str:
    """Lowercase, no accents, one kind of space, '12 225' -> '12225', '14,7' -> '14.7'."""
    text = "".join(" " if unicodedata.category(ch) == "Zs" else ch for ch in text)
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"(?<=\d) (?=\d{3}\b)", "", text)       # thousands separator
    return re.sub(r"(?<=\d),(?=\d)", ".", text)           # decimal comma


def numbers(text: str) -> set[str]:
    # (?<![a-z]) skips digits inside words such as "CO2e"
    return set(re.findall(r"(?<![a-z])\d+(?:\.\d+)?", normalize(text)))


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", normalize(text)) if w not in NOISE}


def key_facts(expected: str, qtype: str = "figure") -> list[tuple[set[str], set[str]]]:
    """Alternatives (numbers, words) that each prove a correct answer.

    Text in brackets is context ("1er décembre 2014 (Jean Lemierre)"), except
    for names, where it is another way to say it ("Minuty (Château Minuty)",
    "... Committee (STSC)"): then either part is enough. When a part has
    numbers, only the numbers and the month names count, because units can
    be written many ways (M€, millions d'euros...).
    """
    main, *extra = re.split(r"[()]", expected)
    parts = [main, *extra] if qtype in ("name", "ambiguous") else [main]
    alternatives = []
    for part in parts:
        if not part.strip():
            continue
        nums = numbers(part)
        if nums:
            months = {w for w in words(part) if w in MONTHS}
            alternatives.append((nums, months))
        else:
            alternatives.append((set(), words(part)))
    return alternatives


MONTHS = {"janvier", "fevrier", "mars", "avril", "juin", "juillet", "aout",
          "septembre", "octobre", "novembre", "decembre"}  # "mai" is under 4 letters


def is_correct(expected: str, answer: str, qtype: str = "figure") -> bool:
    got_nums, got_words = numbers(answer), words(answer)
    return any(nums <= got_nums and ws <= got_words and (nums or ws)
               for nums, ws in key_facts(expected, qtype))


# ---------- one question ----------

def load_questions(path: Path = EVAL_PATH) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["pages"] = {int(p) for p in r["page_number"].split(";") if p.strip()}
    return rows


def ask(question: dict, search: Callable[[str, str], list[dict]], client,
        model: str = LLM_MODEL, effort: str = LLM_EFFORT) -> dict:
    """Run the pipeline on one question and keep what scoring needs (JSON-friendly)."""
    chunks = search(question["question"], question["doc_id"])
    result = generate_answer(client, question["question"], chunks, model=model, effort=effort)
    return {
        "question_id": question["question_id"],
        "found": result["found"],
        "answer": result["answer"],
        "cited_pages": [page for _, page in result["sources"]],
        "retrieved_pages": [c["page_number"] for c in chunks],
        "input_tokens": result["usage"].input_tokens,
        "output_tokens": result["usage"].output_tokens,
    }


def score(question: dict, answer: dict) -> dict:
    absent = question["type"] == "none"
    row = {
        "question_id": question["question_id"],
        "type": question["type"],
        "refusal_ok": answer["found"] == (not absent),
        "correct": None,
        "citation_ok": None,
    }
    if not absent:
        row["citation_ok"] = bool(set(answer["cited_pages"]) & question["pages"])
        if question["type"] != "text":
            row["correct"] = answer["found"] and is_correct(question["expected_answer"], answer["answer"],
                                                             question["type"])
    return row


def cost(answers: list[dict], model: str) -> float:
    price_in, price_out = PRICES.get(model, (0.0, 0.0))
    return sum(a["input_tokens"] * price_in + a["output_tokens"] * price_out
               for a in answers) / 1_000_000


def summarize(rows: list[dict]) -> dict:
    def rate(key, subset):
        vals = [r[key] for r in subset if r[key] is not None]
        return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)

    answerable = [r for r in rows if r["type"] != "none"]
    return {
        "answered when present": rate("refusal_ok", answerable),
        "refused when absent": rate("refusal_ok", [r for r in rows if r["type"] == "none"]),
        "correct (rule-based)": rate("correct", answerable),
        "cites an expected page": rate("citation_ok", answerable),
    }


# ---------- cache on disk ----------

def answers_path(model: str, effort: str, reranker: str = "none") -> Path:
    """One file per setting, so answers of different settings never mix.
    Without re-ranking the name stays the one of session 6."""
    tag = "" if reranker.lower() == "none" else "_" + reranker.split("/")[-1]
    return ANSWERS_DIR / f"{model}_{effort}{tag}.jsonl"


def load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {a["question_id"]: a for a in map(json.loads, f) if a}


def append_cache(path: Path, answer: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(answer, ensure_ascii=False) + "\n")


# ---------- command line ----------

def main() -> int:
    fresh = "--fresh" in sys.argv
    questions = load_questions()
    path = answers_path(LLM_MODEL, LLM_EFFORT, RERANK_MODEL)
    if fresh and path.exists():
        path.unlink()
    cache = load_cache(path)
    todo = [q for q in questions if q["question_id"] not in cache]

    if todo:
        import anthropic
        import duckdb
        from dotenv import load_dotenv

        from src.config import DB_PATH
        from src.embed import Embedder
        from src.rerank import load_reranker
        from src.retrieve import ChunkRetriever

        load_dotenv()
        client = anthropic.Anthropic()
        print(f"Asking {len(todo)} question(s) to {LLM_MODEL} (effort {LLM_EFFORT}, "
              f"re-ranker {RERANK_MODEL})...")
        with duckdb.connect(str(DB_PATH), read_only=True) as con:
            retriever = ChunkRetriever(con, Embedder(), reranker=load_reranker())
            search = lambda text, doc_id: retriever.search(text, doc_id, k=TOP_K_CHUNKS)
            for q in todo:
                answer = ask(q, search, client)
                append_cache(path, answer)  # saved at once: a crash loses nothing
                cache[q["question_id"]] = answer
                print(f"  {q['question_id']} found={answer['found']}")

    answers = [cache[q["question_id"]] for q in questions]
    rows = [score(q, a) for q, a in zip(questions, answers)]

    print(f"\n{'id':5} {'type':10} {'refus':6} {'juste':6} {'page':5} answer")
    mark = {True: "ok", False: "NO", None: "-"}
    for q, a, r in zip(questions, answers, rows):
        print(f"{r['question_id']:5} {r['type']:10} {mark[r['refusal_ok']]:6} "
              f"{mark[r['correct']]:6} {mark[r['citation_ok']]:5} {a['answer'][:90]}")

    print(f"\nModel {LLM_MODEL}, effort {LLM_EFFORT}, re-ranker {RERANK_MODEL}, {len(rows)} questions")
    print(f"Answers file: {path.relative_to(DATA_DIR.parent)}")
    for name, (value, n) in summarize(rows).items():
        print(f"  {name:24} {'-' if value is None else f'{value:.2f}'}  (n={n})")
    tokens_in = sum(a["input_tokens"] for a in answers)
    tokens_out = sum(a["output_tokens"] for a in answers)
    print(f"  tokens: {tokens_in} in, {tokens_out} out, about ${cost(answers, LLM_MODEL):.2f}")
    text_ids = [r["question_id"] for r in rows if r["type"] == "text"]
    if text_ids:
        print(f"  to read by hand (type text): {', '.join(text_ids)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
