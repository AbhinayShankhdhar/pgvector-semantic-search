"""Fast tests: dataset, metrics, normalization, SQL text. No database needed."""

from __future__ import annotations

import re

import numpy as np
import pytest

from app import repository as repo
from app.embeddings import document_text, make_embedder, normalize
from app.evaluation import QueryResult, by_type, markdown_table, run_eval, summarize

STOPWORDS = {"how", "do", "i", "a", "the", "to", "my", "of", "and", "you", "your", "at", "any", "in"}


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOPWORDS}


# ---------- dataset ----------

def test_titles_unique(documents):
    titles = [d["title"] for d in documents]
    assert len(titles) == len(set(titles))
    assert len(documents) >= 40


def test_every_expected_title_exists(documents, eval_queries):
    titles = {d["title"] for d in documents}
    for q in eval_queries:
        assert q["expected"] in titles, q


def test_done_when_has_no_shared_keywords(documents):
    """The PDF's check: 'how do I cancel' must find 'Refund policy'
    with no shared keywords. Make sure the data really has none."""
    refund = next(d for d in documents if d["title"] == "Refund policy")
    assert words("how do I cancel") == {"cancel"}
    assert not words("how do I cancel") & words(refund["title"] + " " + refund["content"])
    for d in documents:  # no document mentions cancelling at all
        assert "cancel" not in (d["title"] + d["content"]).lower(), d["title"]


def test_eval_set_has_both_query_types(eval_queries):
    types = {q["type"] for q in eval_queries}
    assert types == {"paraphrase", "keyword"}


# ---------- metrics ----------

def test_summarize_metrics():
    results = [
        QueryResult("a", "X", "t", ["X", "Y"]),        # rank 1
        QueryResult("b", "X", "t", ["Y", "Z", "X"]),   # rank 3
        QueryResult("c", "X", "t", ["Y"]),             # miss
        QueryResult("d", "X", "t", []),                # miss
    ]
    s = summarize(results)
    assert s.n == 4
    assert s.hit_at_1 == 0.25
    assert s.hit_at_3 == 0.5
    assert s.mrr == pytest.approx((1 + 1 / 3) / 4)
    assert s.misses == ["c", "d"]


def test_run_eval_and_table(eval_queries):
    perfect = {q["query"]: q["expected"] for q in eval_queries}
    res = run_eval(eval_queries, lambda q: [perfect[q]])
    groups = by_type(res)
    assert groups["all"].hit_at_1 == 1.0
    table = markdown_table(groups, groups)
    assert "Semantic (pgvector)" in table and "paraphrase" in table


# ---------- embeddings ----------

def test_normalize_unit_length_and_zero_safe():
    v = normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v[0]), 1.0)
    assert np.allclose(v[1], 0.0)


def test_cosine_distance_equals_one_minus_dot_for_unit_vectors():
    rng = np.random.default_rng(0)
    a, b = normalize(rng.standard_normal((2, 384)))
    cosine = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    assert np.isclose(1 - cosine, 1 - a @ b, atol=1e-6)


def test_document_text():
    assert document_text(" Title ", " Body ") == "Title. Body"


# ---------- SQL ----------

def test_schema_has_vector_column_and_indexes():
    sql = repo.schema_sql(384)
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "embedding   vector(384)" in sql
    assert "USING gin (tsv)" in sql
    assert "hnsw (embedding vector_cosine_ops)" in repo.HNSW_SQL


def test_schema_dim_must_be_int():
    with pytest.raises(ValueError):
        repo.schema_sql("384); DROP TABLE x; --")


def test_semantic_sql_orders_by_cosine_distance():
    assert "ORDER BY embedding <=> %(q)s" in repo.SEMANTIC_SQL


def test_unknown_embedding_backend_is_rejected():
    with pytest.raises(ValueError, match="EMBEDDING_BACKEND"):
        make_embedder("tensorflow", "any-model")
