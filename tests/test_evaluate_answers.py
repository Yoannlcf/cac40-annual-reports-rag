"""Answer evaluation tests: the scoring rules and the cache, with a fake client (no cost)."""

from src.evaluate_answers import (answers_path, append_cache, ask, cost, is_correct,
                                  load_cache, numbers, score, summarize)
from src.generate import Answer
from tests.test_generate import FakeClient


def test_numbers_ignore_thousand_spaces_and_decimal_comma():
    assert numbers("12\u202f225 millions, en hausse de 4,6 %") == {"12225", "4.6"}


def test_figure_is_correct_whatever_the_unit_wording():
    assert is_correct("12 225 M€", "Le résultat net s'établit à 12 225 millions d'euros.")
    assert is_correct("15,6 G$ (résultat net ajusté)", "15,6 milliards de dollars")
    assert not is_correct("12 225 M€", "Le résultat net est de 11 688 millions d'euros.")


def test_name_or_bracket_alternative_is_enough():
    assert is_correct("Stress Testing Steering Committee (STSC)", "C'est le STSC.", "name")
    assert is_correct("Thomas Buberl", "Le directeur général est Thomas Buberl.", "name")
    assert not is_correct("Thomas Buberl", "Le directeur général est Mathieu Godart.", "name")


def test_brackets_are_only_context_for_figures_and_dates():
    assert not is_correct("1er décembre 2014 (Jean Lemierre)", "Jean Lemierre préside le conseil.", "date")
    assert is_correct("90 €/tonne de CO2e", "Un prix interne de 90 euros par tonne de CO2e.")


def test_date_needs_the_month_too():
    assert is_correct("Octobre 2024", "LVMH a racheté Paris Match en octobre 2024.", "date")
    assert not is_correct("Octobre 2024", "LVMH a racheté Paris Match en mars 2024.", "date")


QUESTION = {"question_id": "q001", "doc_id": "bnp_2025", "type": "figure",
            "question": "Résultat net ?", "expected_answer": "12 225 M€", "pages": {196, 155}}
NONE_QUESTION = {**QUESTION, "question_id": "q010", "type": "none",
                 "expected_answer": "NOT_IN_REPORTS", "pages": set()}
CHUNKS = [{"chunk_id": "a", "company": "BNP Paribas", "page_number": 155, "text": "12 225"}]


def test_ask_runs_search_then_model_and_keeps_pages():
    client = FakeClient(Answer(found=True, answer="12 225 millions d'euros", cited_extracts=[1]))
    seen = []
    search = lambda text, doc_id: seen.append(doc_id) or CHUNKS
    a = ask(QUESTION, search, client)
    assert seen == ["bnp_2025"]  # the search stays in the question's report
    assert a["cited_pages"] == [155] and a["input_tokens"] == 100


def test_score_answerable_and_absent_questions():
    good = {"found": True, "answer": "12 225 M€", "cited_pages": [155]}
    assert score(QUESTION, good) == {"question_id": "q001", "type": "figure",
                                     "refusal_ok": True, "correct": True, "citation_ok": True}
    refused = {"found": False, "answer": "Pas dans les extraits.", "cited_pages": []}
    assert score(NONE_QUESTION, refused)["refusal_ok"] is True
    assert score(QUESTION, refused)["correct"] is False


def test_text_questions_are_left_to_a_human():
    q = {**QUESTION, "type": "text"}
    assert score(q, {"found": True, "answer": "...", "cited_pages": [155]})["correct"] is None


def test_summary_and_cost():
    rows = [{"type": "figure", "refusal_ok": True, "correct": True, "citation_ok": False},
            {"type": "none", "refusal_ok": True, "correct": None, "citation_ok": None}]
    s = summarize(rows)
    assert s["correct (rule-based)"] == (1.0, 1)
    assert s["refused when absent"] == (1.0, 1)
    assert cost([{"input_tokens": 1_000_000, "output_tokens": 0}], "claude-opus-5-5") == 4.0


def test_cache_round_trip(tmp_path):
    path = tmp_path / "answers" / "m_low.jsonl"
    append_cache(path, {"question_id": "q001", "answer": "12 225 € é"})
    append_cache(path, {"question_id": "q002", "answer": "x"})
    assert set(load_cache(path)) == {"q001", "q002"}


def test_each_setting_has_its_own_answers_file():
    assert answers_path("m", "low").name == "m_low.jsonl"          # session 6 file name
    assert answers_path("m", "low", "none").name == "m_low.jsonl"
    assert answers_path("m", "low", "org/my-reranker").name == "m_low_my-reranker.jsonl"
