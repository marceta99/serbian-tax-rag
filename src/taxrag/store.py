"""Chunks and their vectors in Postgres + pgvector, so search can also filter by metadata.

uv run python -m taxrag.store creates the table and fills it from chunks.jsonl (safe to run again).
"""

import os

import numpy as np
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


COLUMNS = ["id", "doc_id", "law", "short_name", "article", "paragraph", "title", "text",
           "source_url", "gazette", "valid_from", "valid_to", "applies_to"]


def load(conn: psycopg.Connection, chunks: list[dict], vectors: np.ndarray) -> None:
    """Replace the whole table with these chunks; row i of `vectors` belongs to chunks[i].

    Replacing (not adding) keeps the table equal to chunks.jsonl when chunks are renamed or removed.
    """
    # pgvector reads a vector from text like '[0.1,0.2,...]', so no extra Python package is needed
    rows = [[chunk[c] for c in COLUMNS] + [str(v.tolist())] for chunk, v in zip(chunks, vectors, strict=True)]
    with conn.cursor() as cur:
        cur.execute("TRUNCATE chunks")
        cur.executemany(
            f"INSERT INTO chunks ({', '.join(COLUMNS)}, embedding) VALUES ({', '.join(['%s'] * len(COLUMNS))}, %s::vector)",
            rows,
        )
    conn.commit()


def main() -> None:
    from taxrag.embed import BgeM3Embedder, chunk_vectors, load_chunks  # slow model import

    chunks = load_chunks()
    vectors = chunk_vectors(BgeM3Embedder(), [chunk["text"] for chunk in chunks])  # cached in embeddings.npz
    with connect() as conn:
        create_schema(conn)
        load(conn, chunks, vectors)
        count = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    print(f"{count} chunks in postgres")


if __name__ == "__main__":
    main()
