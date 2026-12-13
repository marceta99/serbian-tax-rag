"""Split the documents into chunks: laws by article, the guide by heading, long ones by paragraph."""

import json
import re
from pathlib import Path

from taxrag.ingest import DOCS

CHUNKS = Path("data/processed/chunks.jsonl")
MAX_WORDS = 400

ARTICLE = re.compile(r"^(?:Član (\d+[a-zčćšžđ]?)\.?|PRILOG (\d+))$")
NOT_A_NEW_PARAGRAPH = re.compile(r"^(\d+[.)]|\(\d+\)|[a-zčćšžđ]|[-–•]|\d{4} |\d{1,2} [A-ZČĆŠŽĐ]|Šifra\b)")
REPEALED = re.compile(r"^(Brisan|Prestao da važi)\b")
# The law PDF ends with transitional provisions of its old amendments. They reuse article numbers
# (there are three "Član 40") and quote outdated amounts, so they are left out.
AMENDMENTS = "\nODREDBE KOJE NISU UŠLE U PREČIŠĆEN TEKST"


SECTION = re.compile(r"^(\d(?:\.\d)*)\.? (.+)$")  # "3.1 Opšte napomene", "2. UVOD"
# Who an article of the law is for. Tagged only when its text clearly limits it, because the search
# filter hides everything else from the user; all other articles get "all".
BUSINESS = ["flat_rate", "sole_proprietor"]
BUSINESS_ARTICLES = "31 32 33 33a 36 38 39 40 41 42 43 46 47 48 49 51 93 94".split()
BOOKKEEPER_ARTICLES = "35 35a 37 37a 37b 37v 43a 44 45 50 104 111 112".split()
SMALL_HEADING = re.compile(r"^[A-ZČĆŠŽĐ][^.:;,?!]{0,80}[^.:;,?!)]$")  # "Kriterijum 1"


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
        after_heading = paragraphs and SMALL_HEADING.match(paragraphs[-1][-1])
        if paragraphs and (after_heading or NOT_A_NEW_PARAGRAPH.match(line)):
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


def split_sections(text: str) -> list[tuple[str, str, list[str]]]:
    """Return (number, title, lines) for every numbered heading of the guide. The title includes
    the parent's, because "Kriterijum 1" or "Opšte napomene" alone says nothing.
    """
    sections: list[tuple[str, str, list[str]]] = []
    titles: dict[str, str] = {}
    number = ""
    for line in text.split("\n"):
        match = SECTION.match(line)
        if match and ("." in match[1] or match[2].isupper()):
            number = match[1]
            if number in titles:  # the guide misprints 6.3.2 as a second 6.2.2
                number = "6.3.2"
            titles[number] = match[2]
        elif number and "." not in number and line.isupper() and not sections[-1][2]:
            titles[number] += f" {line}"  # chapter titles wrap to a second line
            sections.pop()
        else:
            if number and line.strip("*"):  # no number yet = cover page
                sections[-1][2].append(line)
            continue
        parent = titles.get(number.rpartition(".")[0])
        title = f"{parent} – {titles[number]}" if parent else titles[number]
        sections.append((number, title, []))
    return sections


def chunk_guide(doc: dict) -> list[dict]:
    chunks = []
    for number, title, lines in split_sections(doc["text"]):
        # Chapter 1 only quotes the law, as it was in 2020; the current text is in the law itself.
        if not lines or number.startswith("1"):
            continue
        parts = split_article(lines)
        for i, (_, part) in enumerate(parts, start=1):
            chunks.append(
                {
                    "id": f"{doc['doc_id']}-{number}" + (f"-{i}" if len(parts) > 1 else ""),
                    "doc_id": doc["doc_id"],
                    "article": number,
                    "paragraph": None,
                    "title": title,
                    "text": f"{doc['short_name']}, odeljak {number} ({title}):\n" + "\n".join(part),
                }
            )
    return chunks


def applies_to(doc: dict, article: str) -> list[str]:
    if doc["kind"] == "guide":
        return [*BUSINESS, "llc"]  # the client (nalogodavac) can be the one who pays the tax
    if doc["kind"] == "decree" or article in BUSINESS_ARTICLES:
        return BUSINESS
    return ["sole_proprietor"] if article in BOOKKEEPER_ARTICLES else ["all"]


def metadata(doc: dict, article: str) -> dict:
    return {
        "law": doc["title"],
        "short_name": doc["short_name"],
        "source_url": doc["source_url"],
        "gazette": doc["gazette"],
        "valid_from": doc["valid_from_by_article"].get(article, doc["valid_from"]),
        "valid_to": None,  # set when a newer version of the text replaces this one
        "applies_to": applies_to(doc, article),
    }


def main() -> None:
    docs = [json.loads(line) for line in DOCS.open(encoding="utf-8")]
    chunks = [
        chunk | metadata(doc, chunk["article"])
        for doc in docs
        for chunk in (chunk_guide(doc) if doc["kind"] == "guide" else chunk_law(doc))
    ]
    with CHUNKS.open("w", encoding="utf-8", newline="\n") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"{len(chunks)} chunks")


if __name__ == "__main__":
    main()
