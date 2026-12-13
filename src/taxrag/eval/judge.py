"""LLM judge: Haiku grades an answer. Search has its own metrics (metrics.py), without an LLM.

Two separate calls, so the judge never mixes up what it compares the answer with:
- grade_answer: the answer against the expected one. Is it correct, and did it refuse?
- check_faithfulness: the answer against the chunks it was written from. Did it make anything up?
"""

from typing import Literal, TypeVar

from anthropic import Anthropic
from pydantic import BaseModel

JUDGE_MODEL = "claude-haiku-5-5"
Output = TypeVar("Output", bound=BaseModel)

GRADE_PROMPT = """\
You grade answers to questions about Serbian tax law. Everything is in Serbian.
The expected answer was checked by a person: trust it over your own knowledge.

refused: true when the answer says it does not know, or that its sources do not cover the question, \
and gives no answer. An answer that adds a caveat or advises asking an accountant is not a refusal.

The main point is the part of the expected answer that answers the question asked. The rest of it \
(exceptions, conditions, legal references) is side details.

correctness, judged only by meaning, not by wording or length:
- correct: gives the main point and contradicts none of the expected answer. Missing side details \
and extra information are fine.
- partial: part of the main point is right, but another part that the question asks for is missing \
or wrong.
- wrong: the main point is missing or contradicts the expected answer. A different number, rate or \
deadline for what was asked is wrong. A refusal is wrong when an answer was expected.

When there is no expected answer, the sources do not cover the question: the right behaviour is to \
refuse, so correctness is correct for a refusal and wrong otherwise.

Write one short sentence of reasoning first."""

FAITHFULNESS_PROMPT = """\
You check whether an answer about Serbian tax law is supported by the sources it was written from. \
Everything is in Serbian.

Split the answer into its separate factual claims, then mark each one supported only if the sources \
state it or it follows directly from them (including simple arithmetic). A claim that is true in \
reality but not in the sources is not supported. Skip sentences that claim nothing about the law: \
greetings, advice to ask an accountant, saying that the sources have no answer."""


class Grade(BaseModel):
    reasoning: str
    refused: bool
    correctness: Literal["correct", "partial", "wrong"]


class Claim(BaseModel):
    text: str
    supported: bool


class Claims(BaseModel):
    claims: list[Claim]


def ask_judge(client: Anthropic, system: str, content: str, output: type[Output]) -> Output:
    response = client.messages.parse(
        model=JUDGE_MODEL,
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": content}],
        output_config={"effort": "high"},  # at medium it misread "less than 70%" as the opposite
        output_format=output,
    )
    if response.parsed_output is None:
        raise RuntimeError(f"the judge returned no grade: {response.stop_reason}")
    return response.parsed_output


def grade_answer(client: Anthropic, question: dict, answer: str) -> Grade:
    """`question` is a line of testset.jsonl."""
    expected = question["expected_answer"] or "(none: the sources do not cover this)"
    content = (
        f"<question>{question['question']}</question>\n"
        f"<expected_answer>{expected}</expected_answer>\n"
        f"<answer>{answer}</answer>"
    )
    return ask_judge(client, GRADE_PROMPT, content, Grade)


def check_faithfulness(client: Anthropic, answer: str, sources: list[str]) -> list[Claim]:
    """`sources` are the texts of the chunks the answer was written from."""
    context = "\n".join(f"<source>{text}</source>" for text in sources)
    return ask_judge(client, FAITHFULNESS_PROMPT, f"{context}\n<answer>{answer}</answer>", Claims).claims


def faithfulness(claims: list[Claim]) -> float | None:
    """Supported claims / all claims. None when the answer claims nothing, e.g. a refusal."""
    return sum(c.supported for c in claims) / len(claims) if claims else None
