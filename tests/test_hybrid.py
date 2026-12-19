from src.evaluate_retrieval import evaluate
from src.hybrid import hybrid_retriever, rrf


def test_rrf_rewards_items_found_by_both_lists():
    keyword = [10, 20, 30]
    semantic = [40, 20, 50]
    # 20 is 2nd in both lists: it beats 10 and 40, each 1st in only one list
    assert rrf([keyword, semantic])[0] == 20


def test_rrf_uses_ranks_not_scores_and_ignores_duplicates():
    assert rrf([[1, 1, 2]], k=60) == [1, 2]
    # the duplicate does not push page 2 down to rank 3
    assert rrf([[1, 1, 2], [2, 1]], k=60)[0] in {1, 2}
    assert rrf([[1, 1, 2], [2, 3]], k=60)[0] == 2
    fused = rrf([[1, 2], [2, 1]], k=60)
    assert set(fused) == {1, 2}


def test_rrf_keeps_items_found_by_only_one_list():
    assert set(rrf([[1], [2]])) == {1, 2}


def test_hybrid_retriever_fixes_what_each_method_misses():
    def keyword(q):   # finds the figure question, misses the reformulated one
        return {"q1": [5, 9], "q2": [7, 8]}[q["question_id"]]

    def semantic(q):  # the opposite
        return {"q1": [7, 8], "q2": [3, 9]}[q["question_id"]]

    questions = [
        {"question_id": "q1", "type": "figure", "doc_id": "d", "question": "", "pages": {5}},
        {"question_id": "q2", "type": "name", "doc_id": "d", "question": "", "pages": {3}},
    ]
    ranks = [r["rank"] for r in evaluate(questions, hybrid_retriever(keyword, semantic))]
    assert all(rank is not None and rank <= 2 for rank in ranks)
