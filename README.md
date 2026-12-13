# serbian-tax-rag

A RAG system that answers questions from Serbian flat-rate entrepreneurs (paušalci) about taxes and obligations. It uses only official Serbian regulations, cites the article and version date, and says so when it does not know.

This is a learning project: everything is written by hand (no LangChain or LlamaIndex) and every step is measured on a test set.

**Status:** M2 (chunking and metadata). Nothing answers questions yet.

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

Postgres with pgvector runs on port 5433. `ANTHROPIC_API_KEY` in `.env` is needed from M3 on.

## Results

| Milestone | recall@5 | recall@10 | MRR | Correctness | Faithfulness | Refusal | Latency p50 | Cost/question |
|---|---|---|---|---|---|---|---|---|
