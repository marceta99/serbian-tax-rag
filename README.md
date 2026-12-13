# serbian-tax-rag

A RAG system that answers questions from Serbian flat-rate entrepreneurs (paušalci) about taxes and obligations. It uses only official Serbian regulations, cites the article and version date, and says so when it does not know.

This is a learning project: everything is written by hand (no LangChain or LlamaIndex) and every step is measured on a test set.

**Status:** M3 (test set and eval). The baseline is measured; there is no search or RAG yet.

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

Run the test set (calls the paid API, about $0.60; results go to `eval/results/`):

```powershell
uv run python -m taxrag.eval.run --mode baseline
```

Postgres with pgvector runs on port 5433. `ANTHROPIC_API_KEY` in `.env` is needed from M3 on.

## Results

| Milestone | recall@5 | recall@10 | MRR | Correctness | Faithfulness | Refusal | Latency p50 | Cost/question |
|---|---|---|---|---|---|---|---|---|
| M3 baseline (Claude Sonnet, no RAG) | – | – | – | 29% | – | 29% | 12.6 s | $0.0135 |

The [test set](eval/testset.jsonl) has 45 questions: 38 that the sources answer and 7 that they do not.

- **Correctness:** share of the 38 answered correctly, graded by Claude Haiku. Partly right answers do not count (baseline: 13% partial, 58% wrong; 9 of those 22 wrong ones said "I don't know").
- **Refusal:** share of the 7 where the system says it does not know. For the baseline this is not a fault: it has no sources, and it may know the answer from elsewhere.
- **Precision:** grading the same answers again moves 1 or 2 borderline grades, so differences under about 5 points mean nothing.
