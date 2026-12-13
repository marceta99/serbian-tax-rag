"""Retrieval metrics: compare the chunk IDs a search returned with the gold ones. No LLM.

`gold` is a list of facts the answer needs. Each fact lists the chunks that state it (the law and
the guide repeat each other), so finding any one of them counts as finding the fact.
"""

from statistics import mean


def recall_at_k(retrieved: list[str], gold: list[list[str]], k: int) -> float:
    """Share of the needed facts found in the top k."""
    top = set(retrieved[:k])
    return mean(bool(top & set(fact)) for fact in gold)


def reciprocal_rank(retrieved: list[str], gold: list[list[str]]) -> float:
    """1 / position of the first gold chunk: 1 when it is first, 0.33 when third, 0 when missing."""
    relevant = {chunk_id for fact in gold for chunk_id in fact}
    return next((1 / rank for rank, c in enumerate(retrieved, start=1) if c in relevant), 0.0)


def retrieval_metrics(questions: list[dict], retrieved: dict[str, list[str]]) -> dict[str, float]:
    """Average over the questions; `retrieved` maps question ID to chunk IDs, best first.

    No-answer questions have no gold chunk to find, so they are skipped.
    """
    pairs = [(retrieved[q["id"]], q["gold_chunks"]) for q in questions if q["gold_chunks"]]
    return {
        "recall@5": mean(recall_at_k(r, gold, 5) for r, gold in pairs),
        "recall@10": mean(recall_at_k(r, gold, 10) for r, gold in pairs),
        "mrr": mean(reciprocal_rank(r, gold) for r, gold in pairs),
    }
