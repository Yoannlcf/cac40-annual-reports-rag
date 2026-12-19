from src.bm25 import BM25, tokenize
from src.evaluate_retrieval import bm25_retriever, evaluate, first_hit_rank, summarize


def test_tokenize_removes_accents_and_stopwords():
    assert tokenize("Quel est le résultat net de BNP ?") == ["resultat", "net", "bnp"]
    assert tokenize("hausse de 14,7 %") == ["hausse", "14,7"]


def test_bm25_prefers_rare_words_and_short_texts():
    texts = [
        "le groupe le groupe le groupe",
        "Thomas Buberl est directeur général du groupe",
        "rapport sur le groupe et ses filiales, avec beaucoup d'autres mots inutiles ici",
    ]
    top = BM25(texts).top("directeur général Buberl", k=3)
    assert top[0][0] == 1


def test_first_hit_rank():
    assert first_hit_rank([4, 12, 12, 9], {12}) == 2
    assert first_hit_rank([4, 9], {12}) is None


def test_evaluate_and_summarize():
    units = [
        ("demo", 1, "sommaire du rapport annuel"),
        ("demo", 2, "le chiffre d'affaires progresse de 14,7 %"),
        ("demo", 3, "gouvernance et conseil d'administration"),
    ]
    questions = [
        {"question_id": "q1", "doc_id": "demo", "type": "figure",
         "question": "De combien progresse le chiffre d'affaires ?", "pages": {2}},
        {"question_id": "q2", "doc_id": "demo", "type": "name",
         "question": "Qui préside le conseil ?", "pages": {1}},
    ]
    results = evaluate(questions, bm25_retriever(units))
    assert results[0]["rank"] == 1
    assert results[1]["rank"] is None
    s = summarize(results)
    assert s["hit@1"] == 0.5 and s["MRR"] == 0.5


def test_unique_pages_keeps_first_occurrence():
    from src.evaluate_retrieval import unique_pages
    assert unique_pages([24, 56, 24, 69, 24, 12], k=3) == [24, 56, 69]
