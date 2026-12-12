"""Turn the raw PDFs into clean Latin-script text: one paragraph or table row per line."""

import json
import re
from pathlib import Path
from typing import NamedTuple

import pymupdf

from taxrag.normalize import normalize
from taxrag.sources import SOURCES

RAW = Path("data/raw")
DOCS = Path("data/processed/docs.jsonl")

# How each PDF marks a new paragraph: "indent" = first line is indented, "gap" = blank space.
PARAGRAPH_STYLE = {"pit": "indent", "flat-rate-decree": "indent", "independence-test": "gap"}
# Documents whose tables list one activity code per row.
CODE_TABLES = {"flat-rate-decree"}

LEFT_MARGIN = 72  # all three PDFs use 72pt (1 inch) margins
HEADING_X = 130  # centered headings start to the right of this
FOOTER_Y = 775  # page numbers sit below this
PARAGRAPH_GAP = 18  # lines inside a paragraph are ~14pt apart

ARTICLE = re.compile(r"^Члан \d+[а-я]?\.?$")
LIST_ITEM = re.compile(r"^(\d+[.)]|\(\d+\)|[а-яђјљњћџ]\)|[-–•●o\uf0b7]) ")  # \uf0b7: bullet in Word's Symbol font
TOC_LEADER = re.compile(r"\.{5,}|…{2,}")


class Line(NamedTuple):
    page: int
    x0: float
    y0: float
    text: str


def starts_paragraph(prev: Line, line: Line, style: str) -> bool:
    if ARTICLE.match(line.text) or ARTICLE.match(prev.text):
        return True
    if style == "indent":
        if prev.x0 > HEADING_X and not LIST_ITEM.match(prev.text):
            return True  # the line after a centered heading
        if line.x0 <= LEFT_MARGIN + 5:
            return False
        if line.x0 > HEADING_X or LIST_ITEM.match(line.text):
            return True
        # nested list items wrap to an indented line, so the indent alone is not enough
        sentence_goes_on = line.text[0].islower() or not prev.text.endswith((".", ";", ":", ")"))
        return not sentence_goes_on
    if LIST_ITEM.match(line.text):
        return True
    if line.page != prev.page:
        return prev.text.endswith((".", ";", ":"))
    return line.y0 - prev.y0 > PARAGRAPH_GAP


def join_lines(fragments: list[Line], style: str) -> list[str]:
    """Undo PDF line wrapping: fragments -> full lines -> paragraphs."""
    lines: list[Line] = []
    for frag in sorted(fragments, key=lambda f: (f.page, round(f.y0), f.x0)):
        if lines and lines[-1].page == frag.page and abs(lines[-1].y0 - frag.y0) < 3:
            lines[-1] = lines[-1]._replace(text=f"{lines[-1].text} {frag.text}")
        else:
            lines.append(frag)

    paragraphs: list[str] = []
    for i, line in enumerate(lines):
        if i == 0 or starts_paragraph(lines[i - 1], line, style):
            paragraphs.append(line.text)
        else:
            paragraphs[-1] += " " + line.text
    return paragraphs


def page_fragments(page: pymupdf.Page) -> list[Line]:
    """Pieces of text on a page, top to bottom, without the page number."""
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            x0, y0 = line["bbox"][:2]
            text = " ".join("".join(s["text"] for s in line["spans"]).split())
            if text and not (y0 > FOOTER_Y and text.isdigit()):
                out.append(Line(page.number, x0, y0, text))
    return sorted(out, key=lambda f: (round(f.y0), f.x0))


def cell(value: str | None) -> str:
    return " ".join((value or "").split())


def code_table_rows(rows: list[list[str | None]], header: list[str]) -> tuple[list[str], list[str]]:
    """Render each row as "column: value; ..." so it makes sense on its own.

    A table that continues on the next page has no header there, so the last header is returned
    and passed back in.
    """
    body = [r for r in rows if cell(r[0]).isdigit()]
    head = rows[: rows.index(body[0])] if body else rows
    if head:
        header, group = [], ""
        for col in range(len(head[0])):
            group = cell(head[0][col]) or group
            sub = cell(head[1][col]) if len(head) > 1 else ""
            header.append(f"{group} {sub}".strip())
    lost = [r for r in rows[len(head) :] if r not in body]
    if lost:
        raise ValueError(f"table rows without an activity code: {lost}")
    return ["; ".join(f"{h}: {cell(v)}" for h, v in zip(header, r, strict=True)) for r in body], header


def column_borders(rules: list[pymupdf.Rect], y: float) -> list[float]:
    """x positions of the vertical table lines drawn at height y."""
    borders: list[float] = []
    for x in sorted(r.x0 for r in rules if r.y0 <= y <= r.y1):
        if not borders or x - borders[-1] > 3:
            borders.append(x)
    return borders


def parse_code_tables(doc: pymupdf.Document, style: str) -> list[str]:
    paragraphs: list[str] = []
    pending: list[Line] = []
    header: list[str] = []
    for page in doc:
        fragments = page_fragments(page)
        tables = page.find_tables().tables if page.get_drawings() else []
        for table in sorted(tables, key=lambda t: t.bbox[1]):
            _, top, _, bottom = table.bbox
            pending += [f for f in fragments if f.y0 < top - 2]
            fragments = [f for f in fragments if f.y0 > bottom - 2]
            paragraphs += join_lines(pending, style)
            pending = []
            rows, header = code_table_rows(table.extract(), header)
            paragraphs += rows
        pending += fragments
    return paragraphs + join_lines(pending, style)


def parse_columns(doc: pymupdf.Document, style: str) -> list[str]:
    """Read text column by column, also when a table row continues on the next page."""
    paragraphs: list[str] = []
    columns: dict[int, list[Line]] = {}
    current: list[float] = []

    def flush() -> None:
        for col in sorted(columns):
            paragraphs.extend(join_lines(columns[col], style))
        columns.clear()

    for page in doc:
        if len(TOC_LEADER.findall(page.get_text())) >= 3:
            continue  # table of contents
        rules = [d["rect"] for d in page.get_drawings() if d["rect"].width < 2 and d["rect"].height > 8]
        for frag in page_fragments(page):
            borders = column_borders(rules, frag.y0 + 7)
            same = len(borders) == len(current) and all(
                abs(a - b) < 5 for a, b in zip(borders, current)
            )
            if not same:
                flush()
                current = borders
            columns.setdefault(sum(x <= frag.x0 for x in borders), []).append(frag)
    flush()
    return paragraphs


def pdf_to_text(path: Path) -> str:
    style = PARAGRAPH_STYLE[path.stem]
    parse = parse_code_tables if path.stem in CODE_TABLES else parse_columns
    with pymupdf.open(path) as doc:
        return normalize("\n".join(parse(doc, style)))


def main() -> None:
    docs = [src | {"text": pdf_to_text(RAW / f"{src['doc_id']}.pdf")} for src in SOURCES]
    with DOCS.open("w", encoding="utf-8", newline="\n") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
            print(f"{doc['doc_id']}: {len(doc['text'].split())} words")


if __name__ == "__main__":
    main()
