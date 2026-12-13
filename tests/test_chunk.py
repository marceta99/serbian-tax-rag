from taxrag.chunk import chunk_guide, chunk_law, metadata, split_long_paragraph


def law(text: str) -> dict:
    return {"doc_id": "pit", "title": "Zakon", "short_name": "Z", "kind": "law", "text": text}


def test_short_article_is_one_chunk_and_long_one_is_split_by_paragraph():
    short = "Član 1.\nPrvi stav.\nDrugi stav.\nTreći stav."
    assert [c["id"] for c in chunk_law(law(short))] == ["pit-1"]

    stav = "Reč " * 300 + "kraj."
    chunks = chunk_law(law(f"Član 1.\n{stav}\n{stav}\n{stav}"))
    assert [(c["id"], c["paragraph"]) for c in chunks] == [
        ("pit-1-1", "1"),
        ("pit-1-2", "2"),
        ("pit-1-3", "3"),
    ]


def test_article_with_letter_titles_and_repealed_articles():
    text = (
        "Paušalno oporezivanje\nČlan 40.\nPravo na paušal.\nČlan 40a\nNastavak.\n"
        "Član 41.\nBrisan (broj 80/02)\nKnjige\nČlan 42.\nVodi knjige."
    )
    chunks = chunk_law(law(text))
    assert [(c["article"], c["title"]) for c in chunks] == [
        ("40", "Paušalno oporezivanje"),
        ("40a", "Paušalno oporezivanje"),
        ("42", "Knjige"),
    ]
    assert chunks[0]["text"] == "Zakon, član 40 (Paušalno oporezivanje):\nPravo na paušal."


def test_split_list_keeps_its_opening_lines():
    long_item = "reč " * 250 + "kraj;"
    parts = split_long_paragraph(
        ["Prihodima se smatraju:", f"1) {long_item}", "17) ako je ispunjeno pet kriterijuma:", f"(1) {long_item}"]
    )
    assert [p[0] for p in parts] == ["Prihodima se smatraju:"] * 2
    assert parts[1][1] == "17) ako je ispunjeno pet kriterijuma:"


def test_guide_is_split_by_numbered_headings():
    text = (
        "NASLOVNA STRANA\n1. TEKST ZAKONA\n1.1 Član 85\nStari tekst.\n"
        "4. PRIMENA\nČLANA 85\n4.3 Primena testa\nUvod.\n4.3.1 Kriterijum 1\nRadno vreme\n"
        "Inspektor proverava:\n1. Da li je određeno radno vreme?"
    )
    doc = {"doc_id": "guide", "short_name": "Uputstvo", "kind": "guide", "text": text}
    chunks = chunk_guide(doc)
    assert [(c["id"], c["title"]) for c in chunks] == [
        ("guide-4.3", "PRIMENA ČLANA 85 – Primena testa"),
        ("guide-4.3.1", "Primena testa – Kriterijum 1"),
    ]
    assert chunks[1]["text"].endswith("proverava:\n1. Da li je određeno radno vreme?")


def test_metadata_depends_on_the_article():
    doc = law("") | {
        "source_url": "https://example.rs",
        "gazette": None,
        "valid_from": "2026-01-01",
        "valid_from_by_article": {"33a": "2027-01-01"},
    }
    assert metadata(doc, "33a")["valid_from"] == "2027-01-01"
    assert metadata(doc, "40")["valid_from"] == "2026-01-01"
    assert metadata(doc, "40")["applies_to"] == ["flat_rate", "sole_proprietor"]
    assert metadata(doc, "50")["applies_to"] == ["sole_proprietor"]
    assert metadata(doc, "85")["applies_to"] == ["all"]
