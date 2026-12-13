import json
from pathlib import Path

TYPES = {"number", "fact", "synonym", "multi_article", "no_answer", "colloquial"}


def read(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).open(encoding="utf-8")]


def test_testset_matches_chunks():
    """gold_chunks is a list of facts; each fact lists the chunks that state it, any one is enough."""
    chunks = {c["id"]: c for c in read("data/processed/chunks.jsonl")}
    questions = read("eval/testset.jsonl")
    assert len({q["id"] for q in questions}) == len(questions)
    for q in questions:
        assert q["type"] in TYPES, q["id"]
        has_answer = q["type"] != "no_answer"
        assert bool(q["gold_chunks"]) == bool(q["expected_answer"]) == has_answer, q["id"]
        for fact in q["gold_chunks"]:
            assert fact, q["id"]
            for chunk_id in fact:
                # the search filter must not hide a gold chunk from the one who asks
                assert {q["status"], "all"} & set(chunks[chunk_id]["applies_to"]), (q["id"], chunk_id)
