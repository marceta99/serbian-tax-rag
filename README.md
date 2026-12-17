# serbian-tax-rag

A RAG system that answers questions from Serbian flat-rate entrepreneurs (paušalci) about taxes and obligations. It uses only official Serbian regulations, cites the article and version date, and says so when it does not know.

This is a learning project: everything is written by hand (no LangChain or LlamaIndex) and every step is measured on a test set.

**Status:** M5: chunks and vectors in Postgres + pgvector, search filtered by the user's status and by validity.

## How to run

Requires [uv](https://docs.astral.sh/uv/) and Docker.

```powershell
uv sync
Copy-Item .env.example .env
docker compose up -d
```

Turn the PDFs in `data/raw/` into `data/processed/docs.jsonl` (about 2 minutes):

```powershell
uv run python -m taxrag.ingest
```

Split them into `data/processed/chunks.jsonl`:

```powershell
uv run python -m taxrag.chunk
```

Compute the vectors of all chunks (downloads bge-m3, about 2.3 GB, once; then about 15 minutes on CPU):

```powershell
uv run python -m taxrag.embed
```

Ask a question; it prints the chunks it found and the answer:

```powershell
uv run taxrag ask "Koliki je limit za paušal?" --status flat_rate
```

Run the test set (calls the paid API, about $0.60 for the baseline and $1.20 for v1 or pgvector; results go to `eval/results/`):

```powershell
uv run python -m taxrag.eval.run --mode baseline
uv run python -m taxrag.eval.run --mode v1
uv run python -m taxrag.store
uv run python -m taxrag.eval.run --mode pgvector
```

Postgres with pgvector runs on port 5433. `ANTHROPIC_API_KEY` in `.env` is needed from M3 on.

## Results

| Milestone | recall@5 | recall@10 | MRR | Correctness | Faithfulness | Refusal | Latency p50 | Cost/question |
|---|---|---|---|---|---|---|---|---|
| M3 baseline (Claude Sonnet, no RAG) | – | – | – | 29% | – | 29% | 12.6 s | $0.0135 |
| M4 v1 (bge-m3 + numpy top 5 + Claude Sonnet) | 0.83 | 0.89 | 0.61 | 82% | 0.92 | 100% | 5.5 s | $0.0153 |
| M5 pgvector (HNSW + status and validity filter) | 0.86 | 0.89 | 0.63 | 82% | 0.87 | 100% | 5.6 s | $0.0152 |

The [test set](eval/testset.jsonl) has 45 questions: 38 that the sources answer and 7 that they do not.

- **Correctness:** share of the 38 answered correctly, graded by Claude Haiku. Partly right answers do not count (baseline: 13% partial, 58% wrong; 9 of those 22 wrong ones said "I don't know").
- **Refusal:** share of the 7 where the system says it does not know. For the baseline this is not a fault: it has no sources, and it may know the answer from elsewhere.
- **recall@k, MRR:** over the 38 answered questions; a question needs every fact in its `gold_chunks`. Only the top 5 go to Claude.
- **Faithfulness:** share of the answer's claims that the chunks given to Claude support, graded by Claude Haiku; refusals are left out.
- **Latency:** Claude's answer only. The search adds about 0.5 s; the CLI also loads the model, about a minute.
- **Precision:** grading the same answers again moves 1 or 2 borderline grades, so differences under about 5 points mean nothing.
