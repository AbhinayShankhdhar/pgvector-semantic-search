"""Connection pool with the pgvector type adapter registered on every connection."""

from __future__ import annotations

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool


def ensure_extension(database_url: str) -> None:
    # register_vector needs the `vector` type to exist, so create it first.
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")


def make_pool(database_url: str, min_size: int = 1, max_size: int = 5) -> ConnectionPool:
    ensure_extension(database_url)
    pool = ConnectionPool(
        database_url,
        min_size=min_size,
        max_size=max_size,
        configure=register_vector,
        # No server-side prepared statements: a cached generic plan can skip
        # the HNSW index (LIMIT is unknown at plan time). Plan every query fresh.
        kwargs={"prepare_threshold": None},
        open=False,
    )
    pool.open(wait=True, timeout=30)
    return pool
