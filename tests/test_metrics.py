import pytest

from taxrag.eval.metrics import answer_metrics, recall_at_k, retrieval_metrics


def test_recall_counts_facts_not_chunks():
    gold = [["a", "a2"], ["b"]]  # "a" and "a2" state the same fact
    assert recall_at_k(["x", "a2"], gold, 5) == 0.5
    assert recall_at_k(["a", "a2"], gold, 5) == 0.5
    assert recall_at_k(["a2", "b"], gold, 5) == 1
    assert recall_at_k(["a2", "b"], gold, 1) == 0.5


def test_average_over_questions():
    questions = [
        {"id": "first", "gold_chunks": [["a"]]},
        {"id": "third", "gold_chunks": [["b"]]},
        {"id": "seventh", "gold_chunks": [["c"]]},
        {"id": "miss", "gold_chunks": [["d"]]},
        {"id": "no_answer", "gold_chunks": []},
    ]
    retrieved = {
        "first": ["a", "x"],
        "third": ["x", "y", "b"],
        "seventh": ["1", "2", "3", "4", "5", "6", "c"],
        "miss": ["x", "y"],
        "no_answer": ["x"],
    }
    scores = retrieval_metrics(questions, retrieved)
    assert scores["recall@5"] == 2 / 4
    assert scores["recall@10"] == 3 / 4
    assert scores["mrr"] == pytest.approx((1 + 1 / 3 + 1 / 7 + 0) / 4)


def test_mrr_example_from_plan():
    questions = [{"id": i, "gold_chunks": [["gold"]]} for i in "abc"]
    retrieved = {"a": ["gold"], "b": ["x", "y", "gold"], "c": ["x"]}
    scores = retrieval_metrics(questions, retrieved)
    assert scores["mrr"] == pytest.approx(0.44, abs=0.005)
    assert scores["recall@5"] == pytest.approx(2 / 3)


def test_answer_metrics():
    def row(type_, correctness, refused, latency):
        return dict(type=type_, correctness=correctness, refused=refused, latency=latency, cost=0.01)

    scores = answer_metrics(
        [
            row("fact", "correct", False, 1),
            row("number", "partial", False, 2),
            row("number", "wrong", False, 3),
            row("fact", "wrong", True, 4),
            row("no_answer", "correct", True, 5),
            row("no_answer", "wrong", False, 60),
        ]
    )
    assert scores["correctness"] == scores["partial"] == scores["wrong_refusal"] == 1 / 4
    assert scores["wrong"] == scores["refusal"] == 1 / 2
    assert scores["latency_p50"] == 3.5
