"""uv run taxrag ask "Koliki je limit za paušal?" --status flat_rate

Prints what the search found, then the answer, so a wrong answer can be traced to its cause:
was the right chunk not found, or found but not used?
"""

import argparse

from anthropic import Anthropic
from dotenv import load_dotenv

from taxrag.answer import STATUS, ask, rag_prompt
from taxrag.embed import BgeM3Embedder, chunk_vectors, load_chunks
from taxrag.store_numpy import search

TOP_K = 5


def main() -> None:
    parser = argparse.ArgumentParser(prog="taxrag")
    commands = parser.add_subparsers(dest="command", required=True)
    ask_parser = commands.add_parser("ask", help="answer a question from the regulations")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--status", choices=STATUS, default="flat_rate")
    args = parser.parse_args()

    load_dotenv()
    chunks = load_chunks()
    embedder = BgeM3Embedder()
    vectors = chunk_vectors(embedder, [chunk["text"] for chunk in chunks])
    hits = search(vectors, embedder.embed([args.question])[0], TOP_K)

    print("\nFound:")
    for rank, (row, score) in enumerate(hits, start=1):
        chunk = chunks[row]
        print(f"{rank}. {score:.3f}  {chunk['id']:32} {chunk['title']}")

    found = [chunks[row] for row, _ in hits]
    result = ask(Anthropic(), rag_prompt(found), args.question, args.status)
    print(f"\nAnswer:\n{result['answer']}")
    print(f"\n{result['latency']} s, ${result['cost']:.4f}")


if __name__ == "__main__":
    main()
