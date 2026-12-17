import psycopg
import pytest

from taxrag.store import connect, create_schema


@pytest.fixture
def conn():
    try:
        c = connect()
    except (psycopg.OperationalError, KeyError):
        pytest.skip("Postgres is not running (docker compose up -d db)")
    with c:
        yield c


def test_schema_creates_chunks_table_with_hnsw_index(conn):
    create_schema(conn)
    create_schema(conn)  # running it twice must not fail
    dim = conn.execute(
        "SELECT atttypmod FROM pg_attribute WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
    ).fetchone()[0]
    index = conn.execute("SELECT indexdef FROM pg_indexes WHERE indexname = 'chunks_embedding_idx'").fetchone()[0]
    assert dim == 1024
    assert "hnsw" in index and "vector_cosine_ops" in index
