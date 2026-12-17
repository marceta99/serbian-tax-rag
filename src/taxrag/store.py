"""Chunks and their vectors in Postgres + pgvector, so search can also filter by metadata.

uv run python -m taxrag.store creates the table (safe to run again).
"""

import os

import psycopg
from dotenv import load_dotenv

# Same fields as data/processed/chunks.jsonl, plus the bge-m3 vector (1024 numbers).
SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id          text PRIMARY KEY,
    doc_id      text NOT NULL,
    law         text NOT NULL,
    short_name  text NOT NULL,
    article     text NOT NULL,
    paragraph   text,
    title       text,
    text        text NOT NULL,
    source_url  text NOT NULL,
    gazette     text,
    valid_from  date NOT NULL,
    valid_to    date,
    applies_to  text[] NOT NULL,
    embedding   vector(1024) NOT NULL
);

-- HNSW finds the nearest vectors without comparing with every row (approximate, but fast)
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
"""


def connect() -> psycopg.Connection:
    load_dotenv()
    return psycopg.connect(os.environ["DATABASE_URL"])


def create_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)
    conn.commit()


if __name__ == "__main__":
    with connect() as conn:
        create_schema(conn)
    print("chunks table ready")
