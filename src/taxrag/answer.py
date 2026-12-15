"""Claude Sonnet writes the answer. RAG gives it the chunks the search found; the baseline does not.

Both use the same model and rules, so that the chunks are the only difference between them.
"""

import time

from anthropic import Anthropic

ANSWER_MODEL = "claude-sonnet-5-5"
INPUT_PRICE, OUTPUT_PRICE = 2 / 1_000_000, 10 / 1_000_000  # dollars per token

STATUS = {
    "flat_rate": "paušalac",
    "sole_proprietor": "preduzetnik",
    "freelancer": "frilenser (fizičko lice)",
    "llc": "vlasnik DOO",
}
RULES = """\
You answer questions about Serbian tax law. Today is {today}; answer by the law in force now.
Answer in Serbian (Latin script), briefly: the direct answer first, then only what the person needs \
to know. If you do not know or are not sure, say that you do not know instead of guessing."""
# The simplest RAG prompt: rules, the chunks, the question. The full one comes in M10.
RAG_RULES = (
    RULES
    + """
Answer only from the documents below: they are the regulations. If they do not answer the question, \
say that you do not know, even if you know the answer from elsewhere. A document whose valid_from \
is after today is not in force yet."""
)


def today() -> str:
    return time.strftime("%Y-%m-%d")


def ask(client: Anthropic, system: str, question: str, status: str) -> dict:
    """Sonnet's answer to one question, with its latency (seconds) and cost (dollars)."""
    start = time.perf_counter()
    response = client.messages.create(
        model=ANSWER_MODEL,
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": f"Moj status: {STATUS[status]}\n{question}"}],
    )
    latency = time.perf_counter() - start
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"no full answer: {response.stop_reason}")
    usage = response.usage
    return {
        "answer": "".join(block.text for block in response.content if block.type == "text"),
        "latency": round(latency, 2),
        "cost": usage.input_tokens * INPUT_PRICE + usage.output_tokens * OUTPUT_PRICE,
    }


def rag_prompt(chunks: list[dict]) -> str:
    """The rules, then every chunk in its own tag. The question goes in the user message."""
    documents = "\n".join(
        f'<document valid_from="{c["valid_from"]}">\n{c["text"]}\n</document>' for c in chunks
    )
    return f"{RAG_RULES.format(today=today())}\n\n<documents>\n{documents}\n</documents>"
