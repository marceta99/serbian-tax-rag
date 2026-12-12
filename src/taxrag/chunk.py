"""Split the documents into chunks: one chunk = one article, long articles by paragraph (stav)."""

import json
import re
from pathlib import Path

from taxrag.ingest import DOCS

CHUNKS = Path("data/processed/chunks.jsonl")
MAX_WORDS = 400

ARTICLE = re.compile(r"^(?:Član (\d+[a-zčćšžđ]?)\.?|PRILOG (\d+))$")
NOT_A_NEW_PARAGRAPH = re.compile(r"^(\d+[.)]|\(\d+\)|[a-zčćšžđ]|[-–•]|\d{4} |Šifra\b)")
REPEALED = re.compile(r"^(Brisan|Prestao da važi)\b")
# The law PDF ends with transitional provisions of its old amendments. They reuse article numbers
# (there are three "Član 40") and quote outdated amounts, so they are left out.
AMENDMENTS = "\nODREDBE KOJE NISU UŠLE U PREČIŠĆEN TEKST"


def words(lines: list[str]) -> int:
    return sum(len(line.split()) for line in lines)


def split_articles(text: str) -> list[tuple[str, str, list[str]]]:
    """Return (article, title, lines). A title stands above its article and covers the next ones
    until a new title: "Paušalno oporezivanje" stands above article 40 and also covers 41 and 42.
    """
    articles: list[tuple[str, str, list[str]]] = []
    title = ""
    body: list[str] = []
    for line in text.split(AMENDMENTS)[0].split("\n"):
        match = ARTICLE.match(line)
        if not match:
            body.append(line)
            continue
        heading = []
        while body and not body[-1].endswith((".", ";", ":", ",", ")")):
            heading.insert(0, body.pop())
        title = heading[-1] if heading else title
        article = match[1]
        if match[2]:  # the only appendix: the decree's table of activity codes
            article, title = f"prilog-{match[2]}", "Koeficijenti delatnosti"
        body = []
        articles.append((article, title, body))
    return articles


def split_paragraphs(lines: list[str]) -> list[list[str]]:
    """Group lines into paragraphs (stav); list items and table rows stay with their paragraph."""
    paragraphs: list[list[str]] = []
    for line in lines:
        if paragraphs and NOT_A_NEW_PARAGRAPH.match(line):
            paragraphs[-1].append(line)
        else:
            paragraphs.append([line])
    return paragraphs


def split_long_paragraph(lines: list[str]) -> list[list[str]]:
    """Split between list items, repeating the opening "...smatra se:" so each part makes sense."""
    intro = lines[:1] if lines[0].endswith(":") else []
    parts = [[lines[0]]]
    for line in lines[1:]:
        if words(parts[-1]) + words([line]) > MAX_WORDS and parts[-1] != intro:
            # "17) ... ispunjeno pet od devet kriterijuma:" goes with the list it opens
            opener = [parts[-1].pop()] if parts[-1][-1].endswith(":") else []
            parts.append(intro + opener)
        parts[-1].append(line)
    return parts


def split_article(lines: list[str]) -> list[tuple[str | None, list[str]]]:
    """Return (paragraph numbers, lines) parts of at most ~MAX_WORDS words."""
    if words(lines) <= MAX_WORDS:
        return [(None, lines)]
    parts: list[tuple[int, int, list[str]]] = []  # first paragraph, last paragraph, lines
    for n, paragraph in enumerate(split_paragraphs(lines), start=1):
        if parts and words(parts[-1][2]) + words(paragraph) <= MAX_WORDS:
            first, _, previous = parts[-1]
            parts[-1] = (first, n, previous + paragraph)
        else:
            parts += [(n, n, part) for part in split_long_paragraph(paragraph)]
    return [(str(a) if a == b else f"{a}-{b}", part) for a, b, part in parts]


def chunk_law(doc: dict) -> list[dict]:
    name = doc["title"] if doc["kind"] == "law" else doc["short_name"]
    chunks = []
    for article, title, lines in split_articles(doc["text"]):
        if not lines or REPEALED.match(lines[0]):
            continue
        parts = split_article(lines)
        for i, (paragraph, part) in enumerate(parts, start=1):
            label = article.replace("-", " ") if article.startswith("prilog") else f"član {article}"
            if article.startswith("prilog"):
                paragraph = None
            source = f"{name}, {label}" + (f", stav {paragraph}" if paragraph else "")
            chunks.append(
                {
                    "id": f"{doc['doc_id']}-{article}" + (f"-{i}" if len(parts) > 1 else ""),
                    "doc_id": doc["doc_id"],
                    "article": article,
                    "paragraph": paragraph,
                    "title": title,
                    "text": f"{source} ({title}):\n" + "\n".join(part),
                }
            )
    return chunks


def main() -> None:
    docs = [json.loads(line) for line in DOCS.open(encoding="utf-8")]
    chunks = [c for doc in docs if doc["kind"] in ("law", "decree") for c in chunk_law(doc)]
    with CHUNKS.open("w", encoding="utf-8", newline="\n") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"{len(chunks)} chunks")


if __name__ == "__main__":
    main()
