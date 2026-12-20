"""App tests: the helpers, and the page itself rendered by Streamlit's AppTest.

No model is loaded and no API is called: the heavy pipeline is only built
when someone clicks "Répondre", which these tests never do.
"""

from streamlit.testing.v1 import AppTest

from src.app_helpers import answer_cost, list_runs, load_companies, load_run
from src.evaluate_answers import append_cache

QUESTIONS = [
    {"question_id": "q1", "doc_id": "d", "type": "figure", "question": "Résultat net ?",
     "expected_answer": "12 225 M€", "pages": {155}},
    {"question_id": "q2", "doc_id": "d", "type": "none", "question": "Cours 2026 ?",
     "expected_answer": "NOT_IN_REPORTS", "pages": set()},
]


def test_companies_come_from_the_manifest():
    companies = load_companies()
    assert companies["bnp_2025"] == "BNP Paribas" and len(companies) == 5


def test_answer_cost():
    assert answer_cost(1_000_000, 100_000, "claude-opus-5-5") == 6.0
    assert answer_cost(1000, 100, "unknown-model") == 0.0


def test_saved_run_is_scored_without_api(tmp_path):
    append_cache(tmp_path / "m_low.jsonl", {"question_id": "q1", "found": True,
                 "answer": "12 225 millions d'euros", "cited_pages": [155]})
    append_cache(tmp_path / "m_low.jsonl", {"question_id": "q2", "found": False,
                 "answer": "Pas dans les extraits.", "cited_pages": []})
    assert list_runs(tmp_path) == ["m_low"]
    summary, rows = load_run("m_low", tmp_path, QUESTIONS)
    assert summary["correct (rule-based)"] == (1.0, 1)
    assert summary["refused when absent"] == (1.0, 1)
    assert rows[0]["juste"] == "✅" and rows[0]["pages citées"] == "155"


def test_page_renders_without_key_or_models(monkeypatch, tmp_path):
    db = tmp_path / "rag.duckdb"
    db.touch()                                       # a database exists: live mode
    monkeypatch.setattr("src.config.DB_PATH", db)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)  # ignore a local .env
    at = AppTest.from_file("../streamlit_app.py", default_timeout=30).run()
    assert not at.exception
    assert "CAC 40" in at.title[0].value
    assert at.button[0].disabled                     # no question typed yet
    assert any("Pas de clé API" in w.value for w in at.warning)
    assert len(at.metric) == 4                       # evaluation tab, from data/answers/


def test_demo_mode_without_database(monkeypatch, tmp_path):
    monkeypatch.setattr("src.config.DB_PATH", tmp_path / "missing.duckdb")
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    at = AppTest.from_file("../streamlit_app.py", default_timeout=30).run()
    assert not at.exception
    assert any("Démo en ligne" in i.value for i in at.info)
    assert not at.button                             # nothing can call the API
    assert at.success or at.warning                  # a saved answer is shown
    assert len(at.metric) == 4
