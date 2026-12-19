"""Plain functions behind the Streamlit app (streamlit_app.py).

Kept out of the app file so they can be tested without a browser.
"""

import csv
from pathlib import Path

from src.config import MANIFEST_PATH
from src.evaluate_answers import ANSWERS_DIR, PRICES, load_cache, load_questions, score, summarize


def load_companies(path: Path = MANIFEST_PATH) -> dict[str, str]:
    """doc_id -> company name, in the order of data/reports.csv."""
    with open(path, newline="", encoding="utf-8") as f:
        return {r["doc_id"]: r["company"] for r in csv.DictReader(f)}


def answer_cost(input_tokens: int, output_tokens: int, model: str) -> float:
    price_in, price_out = PRICES.get(model, (0.0, 0.0))
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


def list_runs(answers_dir: Path = ANSWERS_DIR) -> list[str]:
    """Saved evaluation runs, one per answers file, newest setting last."""
    return sorted(p.stem for p in answers_dir.glob("*.jsonl"))


def load_run(name: str, answers_dir: Path = ANSWERS_DIR,
             questions: list[dict] | None = None) -> tuple[dict, list[dict]]:
    """Summary and one row per question of a saved run. No API call."""
    questions = questions if questions is not None else load_questions()
    answers = load_cache(answers_dir / f"{name}.jsonl")
    pairs = [(q, answers[q["question_id"]]) for q in questions if q["question_id"] in answers]
    scored = [score(q, a) for q, a in pairs]
    mark = {True: "✅", False: "❌", None: "–"}
    rows = [{
        "id": q["question_id"],
        "rapport": q["doc_id"],
        "type": q["type"],
        "question": q["question"],
        "attendu": q["expected_answer"],
        "réponse": a["answer"],
        "refus ok": mark[s["refusal_ok"]],
        "juste": mark[s["correct"]],
        "bonne page": mark[s["citation_ok"]],
        "pages citées": ", ".join(map(str, a["cited_pages"])),
    } for (q, a), s in zip(pairs, scored)]
    return summarize(scored), rows
