"""All SQL lives here. Functions take an open psycopg connection.

Two ways to search the same table:
  semantic: ORDER BY embedding <=> query_vector   (pgvector cosine distance, HNSW index)
  keyword:  tsvector @@ tsquery, ranked by ts_rank_cd (PostgreSQL full-text, GIN index)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

HNSW_INDEX = "documents_embedding_hnsw_idx"


def schema_sql(dim: int) -> str:
    dim = int(dim)  # only ever an int; safe to format into DDL
    return f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id          BIGSERIAL PRIMARY KEY,
    title       TEXT NOT NULL,
    category    TEXT,
    content     TEXT NOT NULL,
    embedding   vector({dim}) NOT NULL,
    -- Full-text column for the keyword baseline; title weighted above body.
    tsv         tsvector GENERATED ALWAYS AS (
                    setweight(to_tsvector('english', title), 'A') ||
                    setweight(to_tsvector('english', content), 'B')
                ) STORED,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS documents_tsv_idx ON documents USING gin (tsv);
CREATE INDEX IF NOT EXISTS documents_category_idx ON documents (category);
"""


HNSW_SQL = f"""
CREATE INDEX IF NOT EXISTS {HNSW_INDEX}
ON documents USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);
"""

SEMANTIC_SQL = """
SELECT id, title, category, content,
       1 - (embedding <=> %(q)s) AS score          -- cosine similarity
FROM documents
WHERE (%(category)s::text IS NULL OR category = %(category)s)
ORDER BY embedding <=> %(q)s                       -- cosine distance, uses HNSW
LIMIT %(k)s
"""

# OR-ed terms instead of AND, so the keyword baseline gets every chance to
# match: 'reset password link' matches documents with any of the three words.
KEYWORD_SQL = """
WITH q AS (
    SELECT NULLIF(replace(plainto_tsquery('english', %(query)s)::text, ' & ', ' | '), '')::tsquery AS tsq
)
SELECT d.id, d.title, d.category, d.content,
       ts_rank_cd(d.tsv, q.tsq) AS score
FROM documents d, q
WHERE q.tsq IS NOT NULL
  AND d.tsv @@ q.tsq
  AND (%(category)s::text IS NULL OR d.category = %(category)s)
ORDER BY score DESC, d.id
LIMIT %(k)s
"""


@dataclass
class Row:
    id: int
    title: str
    category: str | None
    content: str
    score: float


def _rows(cur) -> list[Row]:
    return [Row(id=r[0], title=r[1], category=r[2], content=r[3], score=float(r[4])) for r in cur.fetchall()]


def ensure_schema(conn, dim: int, with_hnsw: bool = True) -> None:
    with conn.cursor() as cur:
        cur.execute(schema_sql(dim))
        if with_hnsw:
            cur.execute(HNSW_SQL)
    conn.commit()


def create_hnsw_index(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(HNSW_SQL)
    conn.commit()


def drop_hnsw_index(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(f"DROP INDEX IF EXISTS {HNSW_INDEX}")
    conn.commit()


def reset(conn) -> None:
    with conn.cursor() as cur:
        cur.execute("TRUNCATE documents RESTART IDENTITY")
    conn.commit()


def insert_documents(conn, docs: list[dict[str, Any]], embeddings: np.ndarray) -> list[int]:
    ids: list[int] = []
    with conn.cursor() as cur:
        for doc, vec in zip(docs, embeddings, strict=True):
            cur.execute(
                "INSERT INTO documents (title, category, content, embedding) "
                "VALUES (%s, %s, %s, %s) RETURNING id",
                (doc["title"], doc.get("category"), doc["content"], vec),
            )
            ids.append(cur.fetchone()[0])
    conn.commit()
    return ids


def semantic_search(conn, query_vec: np.ndarray, k: int, category: str | None = None,
                    ef_search: int = 40) -> list[Row]:
    with conn.transaction(), conn.cursor() as cur:
        # SET can't take bind parameters; set_config(..., true) is SET LOCAL.
        cur.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(int(ef_search)),))
        cur.execute(SEMANTIC_SQL, {"q": query_vec, "k": k, "category": category})
        return _rows(cur)


def keyword_search(conn, query: str, k: int, category: str | None = None) -> list[Row]:
    with conn.cursor() as cur:
        cur.execute(KEYWORD_SQL, {"query": query, "k": k, "category": category})
        rows = _rows(cur)
    conn.commit()
    return rows


def get_document(conn, doc_id: int) -> Row | None:
    with conn.cursor() as cur:
        cur.execute("SELECT id, title, category, content, 1.0 FROM documents WHERE id = %s", (doc_id,))
        rows = _rows(cur)
    conn.commit()
    return rows[0] if rows else None


def delete_document(conn, doc_id: int) -> bool:
    with conn.cursor() as cur:
        cur.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
        deleted = cur.rowcount > 0
    conn.commit()
    return deleted


def count_documents(conn) -> int:
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM documents")
        n = cur.fetchone()[0]
    conn.commit()
    return int(n)


def explain_semantic(conn, query_vec: np.ndarray, k: int = 5) -> str:
    """Query plan for a semantic search, to check the HNSW index is used."""
    with conn.cursor() as cur:
        cur.execute("EXPLAIN " + SEMANTIC_SQL, {"q": query_vec, "k": k, "category": None})
        plan = "\n".join(r[0] for r in cur.fetchall())
    conn.commit()
    return plan
