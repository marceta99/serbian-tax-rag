import numpy as np
import psycopg
import pytest

from taxrag.store import connect, create_schema, load, search


@pytest.fixture
def conn():
    """A connection whose tables live in a throwaway schema, so tests never touch the real chunks."""
    try:
        c = connect()
    except (psycopg.OperationalError, KeyError):
        pytest.skip("Postgres is not running (docker compose up -d db)")
    with c:
        c.execute("CREATE EXTENSION IF NOT EXISTS vector")
        c.execute("DROP SCHEMA IF EXISTS test CASCADE; CREATE SCHEMA test; SET search_path TO test, public")
        c.commit()
        yield c
        c.rollback()
        c.execute("DROP SCHEMA test CASCADE")
        c.commit()


def fake_chunk(id: str, **fields) -> dict:
    return {"id": id, "doc_id": "pit", "law": "Zakon", "short_name": "ZPDG", "article": "1", "paragraph": None,
            "title": None, "text": f"tekst {id}", "source_url": "https://x", "gazette": None,
            "valid_from": "2026-01-01", "valid_to": None, "applies_to": ["flat_rate"]} | fields


def test_schema_creates_chunks_table_with_hnsw_index(conn):
    create_schema(conn)
    create_schema(conn)  # running it twice must not fail
    dim = conn.execute(
        "SELECT atttypmod FROM pg_attribute WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
    ).fetchone()[0]
    index = conn.execute("SELECT indexdef FROM pg_indexes WHERE indexname = 'chunks_embedding_idx'").fetchone()[0]
    assert dim == 1024
    assert "hnsw" in index and "vector_cosine_ops" in index


def test_load_replaces_table_with_chunks_and_vectors(conn):
    create_schema(conn)
    vectors = np.eye(3, 1024)
    load(conn, [fake_chunk("a"), fake_chunk("b"), fake_chunk("c")], vectors)
    load(conn, [fake_chunk("a"), fake_chunk("b")], vectors[:2])  # second load replaces, no leftovers or duplicates

    rows = conn.execute("SELECT id, applies_to, embedding::text FROM chunks ORDER BY id").fetchall()
    assert [r[0] for r in rows] == ["a", "b"]
    assert rows[0][1] == ["flat_rate"]
    assert rows[1][2].startswith("[0,1,0")


def test_search_keeps_only_chunks_for_status_and_in_force(conn):
    create_schema(conn)
    chunks = [
        fake_chunk("flat"),
        fake_chunk("llc", applies_to=["llc"]),
        fake_chunk("everyone", applies_to=["all"]),
        fake_chunk("expired", valid_to="2020-01-01"),
        fake_chunk("future", valid_from="2999-01-01"),
    ]
    vectors = np.zeros((5, 1024))
    vectors[:, 0] = [1.0, 1.0, 0.6, 1.0, 1.0]
    vectors[:, 1] = [0.0, 0.0, 0.8, 0.0, 0.0]
    load(conn, chunks, vectors)

    hits = search(conn, np.eye(1, 1024)[0], k=10, status="flat_rate")
    assert [id for id, _ in hits] == ["flat", "everyone"]
    assert [score for _, score in hits] == pytest.approx([1.0, 0.6])
