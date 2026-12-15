"""Run the test set through one version of the system and save the graded answers.

uv run python -m taxrag.eval.run --mode baseline
Add --regrade after changing the judge: it grades the saved answers again and asks only
the questions whose text has changed.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

from taxrag.answer import RULES, ask, today
from taxrag.eval.judge import grade_answer
from taxrag.eval.metrics import answer_metrics

TESTSET = Path("eval/testset.jsonl")
RESULTS = Path("eval/results")


def baseline(client: Anthropic, question: dict) -> dict:
    """Claude from its own knowledge, without RAG."""
    return ask(client, RULES.format(today=today()), question["question"], question["status"])


MODES = {"baseline": (baseline, "m3-baseline")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--regrade", action="store_true")
    args = parser.parse_args()
    answer, name = MODES[args.mode]
    path = RESULTS / f"{name}.json"

    load_dotenv()
    client = Anthropic()
    questions = [json.loads(line) for line in TESTSET.open(encoding="utf-8")]

    saved = {}
    if args.regrade:
        rows = json.loads(path.read_text(encoding="utf-8"))["results"]
        saved = {row["question"]: {k: row[k] for k in ("answer", "latency", "cost")} for row in rows}

    def run(question: dict) -> dict:
        result = saved.get(question["question"]) or answer(client, question)
        grade = grade_answer(client, question, result["answer"])
        return question | result | grade.model_dump()

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(run, questions))

    summary = answer_metrics(results)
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
