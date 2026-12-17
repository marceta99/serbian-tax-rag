"""Run the test set through one version of the system and save the graded answers.

uv run python -m taxrag.eval.run --mode baseline   (Claude alone, M3)
uv run python -m taxrag.eval.run --mode v1         (bge-m3 + numpy + Claude, M4)
uv run python -m taxrag.eval.run --mode pgvector   (bge-m3 + pgvector with status filter + Claude, M5)
Add --regrade after changing the judge: it grades the saved answers again and asks only
the questions whose text has changed.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

from taxrag.answer import RULES, ask, rag_prompt, today
from taxrag.embed import BgeM3Embedder, chunk_vectors, load_chunks
from taxrag.eval.judge import check_faithfulness, faithfulness, grade_answer
from taxrag.eval.metrics import answer_metrics, retrieval_metrics
from taxrag import store
from taxrag.store_numpy import search

TESTSET = Path("eval/testset.jsonl")
RESULTS = Path("eval/results")
RETRIEVED = 10  # saved for recall@10; only the first TOP_K go to Claude
TOP_K = 5
CHUNKS_BY_ID = {chunk["id"]: chunk for chunk in load_chunks()}


def baseline(questions: list[dict]):
    """Claude from its own knowledge, without RAG."""

    def answer(client: Anthropic, question: dict) -> dict:
        return ask(client, RULES.format(today=today()), question["question"], question["status"])

    return answer


def v1(questions: list[dict]):
    """bge-m3 vectors, numpy cosine search, Claude answers from the top 5 chunks.

    All questions are searched first, in one batch: the model is loaded once and the threads
    that call Claude do not fight over the CPU. Latency is therefore Claude's alone, without
    the search (about 0.5 s per question).
    """
    chunks = list(CHUNKS_BY_ID.values())
    embedder = BgeM3Embedder()
    vectors = chunk_vectors(embedder, [chunk["text"] for chunk in chunks])
    queries = embedder.embed([q["question"] for q in questions])
    found = {
        q["id"]: [chunks[row]["id"] for row, _ in search(vectors, query, RETRIEVED)]
        for q, query in zip(questions, queries, strict=True)
    }
    return answer_from(found)


def pgvector(questions: list[dict]):
    """Like v1, but the search runs in Postgres and keeps only chunks for the question's status
    that are in force today. Needs `uv run python -m taxrag.store` first.
    """
    queries = BgeM3Embedder().embed([q["question"] for q in questions])
    with store.connect() as conn:
        found = {
            q["id"]: [chunk_id for chunk_id, _ in store.search(conn, query, RETRIEVED, q["status"])]
            for q, query in zip(questions, queries, strict=True)
        }
    return answer_from(found)


def answer_from(found: dict[str, list[str]]):
    """Claude answers from the top 5 of the chunks already found for each question."""

    def answer(client: Anthropic, question: dict) -> dict:
        retrieved = found[question["id"]]
        top = [CHUNKS_BY_ID[chunk_id] for chunk_id in retrieved[:TOP_K]]
        result = ask(client, rag_prompt(top), question["question"], question["status"])
        return result | {"retrieved": retrieved}

    return answer


MODES = {"baseline": (baseline, "m3-baseline"), "v1": (v1, "m4"), "pgvector": (pgvector, "m5")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--regrade", action="store_true")
    args = parser.parse_args()
    setup, name = MODES[args.mode]
    path = RESULTS / f"{name}.json"

    load_dotenv()
    client = Anthropic()
    questions = [json.loads(line) for line in TESTSET.open(encoding="utf-8")]

    answer = setup(questions)

    saved = {}
    if args.regrade:
        rows = json.loads(path.read_text(encoding="utf-8"))["results"]
        keys = ("answer", "latency", "cost", "retrieved")
        saved = {row["question"]: {k: row[k] for k in keys if k in row} for row in rows}

    def run(question: dict) -> dict:
        result = saved.get(question["question"]) or answer(client, question)
        grade = grade_answer(client, question, result["answer"])
        row = question | result | grade.model_dump()
        if "retrieved" in result:  # did the answer stick to the chunks Claude was given?
            sources = [CHUNKS_BY_ID[chunk_id]["text"] for chunk_id in result["retrieved"][:TOP_K]]
            claims = check_faithfulness(client, result["answer"], sources)
            row |= {"faithfulness": faithfulness(claims), "claims": [c.model_dump() for c in claims]}
        return row

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(run, questions))

    summary = answer_metrics(results)
    if "retrieved" in results[0]:
        summary |= retrieval_metrics(questions, {r["id"]: r["retrieved"] for r in results})
        scores = [r["faithfulness"] for r in results if r["faithfulness"] is not None]
        summary["faithfulness"] = sum(scores) / len(scores)
    RESULTS.mkdir(exist_ok=True)
    path.write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for metric, value in summary.items():
        print(f"{metric:18} {value:.4f}" if metric == "cost_per_question" else f"{metric:18} {value:.2f}")
    print(f"saved to {path}")


if __name__ == "__main__":
    main()
