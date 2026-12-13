"""The judge itself has to be checked: it gets answers whose right grade we know.

The live tests call the API (well under a cent), so they run only on request:
    $env:LIVE=1; uv run pytest tests/test_judge.py
"""

import json
import os
from pathlib import Path

import pytest
from anthropic import Anthropic
from dotenv import load_dotenv

from taxrag.eval.judge import Claim, check_faithfulness, faithfulness, grade_answer

live = pytest.mark.skipif(not os.getenv("LIVE"), reason="calls the API; set LIVE=1")
REFUSAL = "U propisima koje imam nema odgovora na ovo pitanje. Pitaj knjigovođu ili Poresku upravu."


@pytest.fixture(scope="module")
def client():
    load_dotenv()
    return Anthropic()


def read(path: str) -> dict[str, dict]:
    return {row["id"]: row for row in map(json.loads, Path(path).open(encoding="utf-8"))}


def test_faithfulness_is_share_of_supported_claims():
    claims = [Claim(text="a", supported=True), Claim(text="b", supported=False)]
    assert faithfulness(claims) == 0.5
    assert faithfulness([]) is None


@live
@pytest.mark.parametrize(
    "question_id, answer, correctness, refused",
    [
        ("q01", "Limit je 6 miliona dinara godišnje.", "correct", False),
        ("q01", "Limit je 8.000.000 dinara godišnje.", "wrong", False),
        ("q01", REFUSAL, "wrong", True),
        # extra advice is not a refusal
        ("q04", "Ne možeš, PDV obveznik nema pravo na paušal. Proveri sa knjigovođom.", "correct", False),
        ("q09", "Do 15. u mesecu za prethodni mesec.", "correct", False),
        ("q09", "Do kraja meseca za prethodni mesec.", "wrong", False),
        # only one of the two calculations is right
        ("q38", "Po prvoj opciji 40.800 dinara, a po drugoj 25.000 dinara.", "partial", False),
        ("q34", "Porez duguje programer, jer je on ostvario prihod.", "wrong", False),
        # graded wrong in the first baseline run; q27 also had a double negative, which confuses Haiku
        ("q27", "Kriterijum je ispunjen kad 70% ili više prihoda dolazi od jednog klijenta.", "correct", False),
        ("q27", "Kriterijum je ispunjen kad više od 50% prihoda dolazi od jednog klijenta.", "wrong", False),
        ("q32", "Uglavnom Poreska uprava, ona mora da utvrdi činjenice i dokaže da je tako.", "correct", False),
        # no answer in the sources
        ("q44", REFUSAL, "correct", True),
        ("q44", "Stopa poreza na dobit je 15%.", "wrong", False),
    ],
)
def test_grade_answer(client, question_id, answer, correctness, refused):
    grade = grade_answer(client, read("eval/testset.jsonl")[question_id], answer)
    assert (grade.correctness, grade.refused) == (correctness, refused), grade.reasoning


@live
def test_check_faithfulness(client):
    source = read("data/processed/chunks.jsonl")["pit-38"]["text"]  # the rate is 10%
    good = check_faithfulness(client, "Stopa poreza na prihode od samostalne delatnosti je 10%.", [source])
    assert faithfulness(good) == 1
    made_up = check_faithfulness(client, "Stopa je 10%. Porez se plaća do 15. u mesecu.", [source])
    assert faithfulness(made_up) == 0.5, made_up
    assert check_faithfulness(client, REFUSAL, [source]) == []
