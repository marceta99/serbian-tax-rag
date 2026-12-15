from taxrag.answer import RAG_RULES, rag_prompt

CHUNKS = [
    {"text": "Zakon, član 40 (Paušalno oporezivanje):\nlimit {6.000.000}", "valid_from": "2026-01-01"},
    {"text": "Zakon, član 41:\n...", "valid_from": "2027-01-01"},
]


def test_rag_prompt_keeps_rules_chunks_and_their_order():
    prompt = rag_prompt(CHUNKS)
    assert prompt.startswith(RAG_RULES.split("{today}")[0])
    assert "{today}" not in prompt
    assert "limit {6.000.000}" in prompt  # braces in the law text survive
    assert '<document valid_from="2027-01-01">' in prompt
    assert prompt.index("član 40") < prompt.index("član 41")
