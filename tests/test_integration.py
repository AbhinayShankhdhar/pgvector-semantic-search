"""End-to-end against real PostgreSQL + pgvector + the real embedding model.

Runs in CI (pgvector service container) or locally with docker compose:
  DATABASE_URL=postgresql://postgres:postgres@localhost:5432/semantic_search pytest -m integration
"""

from __future__ import annotations

import pytest

from conftest import integration_ready

reason = integration_ready()
pytestmark = [pytest.mark.integration, pytest.mark.skipif(reason is not None, reason=reason or "")]


@pytest.fixture(scope="module")
def svc():
    from app.bootstrap import build_service

    service = build_service(with_hnsw=True)
    service.seed(reset=True)
    yield service
    service.pool.close()


def titles(resp):
    return [h.title for h in resp.results]


def test_done_when_cancel_finds_refund_policy(svc):
    """The project's 'Done when' check from the PDF."""
    res = svc.search("how do I cancel", k=3, mode="semantic")
    print("semantic top 3:", [(h.title, h.score) for h in res.results])
    assert "Refund policy" in titles(res)


def test_keyword_search_cannot_find_it(svc):
    assert svc.search("how do I cancel", k=5, mode="keyword").results == []


def test_vectors_are_384_dimensional(svc):
    with svc.pool.connection() as conn:
        dims = conn.execute("SELECT DISTINCT vector_dims(embedding) FROM documents").fetchall()
    assert dims == [(384,)]


def test_scores_are_cosine_similarities_sorted(svc):
    scores = [h.score for h in svc.search("reset my password", k=5).results]
    assert scores == sorted(scores, reverse=True)
    assert all(-1 <= s <= 1 for s in scores)


def test_category_filter(svc):
    res = svc.search("payment", k=5, category="billing")
    assert res.results and all(h.category == "billing" for h in res.results)


def test_hnsw_index_is_used(svc):
    from app import repository as repo

    qvec = svc.embedder.embed(["how do I cancel"])[0]
    with svc.pool.connection() as conn:
        # With only ~40 rows the planner may prefer a seq scan; force the choice.
        conn.execute("SET enable_seqscan = off")
        plan = repo.explain_semantic(conn, qvec)
        conn.execute("RESET enable_seqscan")
    assert repo.HNSW_INDEX in plan, plan


def test_semantic_beats_keyword_on_eval_set(svc, eval_queries):
    from app.evaluation import by_type, markdown_table, run_eval

    sem = by_type(run_eval(eval_queries, lambda q: titles(svc.search(q, k=5, mode="semantic"))))
    kw = by_type(run_eval(eval_queries, lambda q: titles(svc.search(q, k=5, mode="keyword"))))
    print("\n" + markdown_table(sem, kw))
    assert sem["all"].hit_at_3 > kw["all"].hit_at_3
    assert sem["paraphrase"].hit_at_3 > kw["paraphrase"].hit_at_3


def test_add_search_delete_roundtrip(svc):
    [doc_id] = svc.add_documents([{
        "title": "Pet policy", "category": "office",
        "content": "Dogs are welcome in the office on Fridays if they are friendly and vaccinated.",
    }])
    assert titles(svc.search("can I bring my puppy to work", k=1))[0] == "Pet policy"
    assert svc.delete(doc_id)
    assert svc.get(doc_id) is None


def test_onnx_backend_matches_pytorch(svc):
    """The Render deploy embeds queries with fastembed (ONNX) while documents may have
    been embedded with sentence-transformers (PyTorch). The vectors must agree."""
    pytest.importorskip("fastembed")
    import numpy as np

    from app.config import get_settings
    from app.embeddings import FastEmbedEmbedder

    onnx = FastEmbedEmbedder(get_settings().embedding_model, expected_dim=384)
    texts = ["how do I cancel", "Refund policy. You can end your subscription at any time."]
    a, b = svc.embedder.embed(texts), onnx.embed(texts)
    cosines = (a * b).sum(axis=1)
    print("pytorch vs onnx cosine:", cosines)
    assert np.all(cosines > 0.99)
