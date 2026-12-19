"""HTTP tests with a fake service (no database, no model). Skipped without FastAPI."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app, get_service  # noqa: E402
from app.repository import Row  # noqa: E402
from app.service import SearchHit, SearchResponse  # noqa: E402


class FakeEmbedder:
    model_name = "fake"
    dim = 384


class FakeService:
    def __init__(self):
        self.embedder = FakeEmbedder()
        self.dim = 384
        self.docs: dict[int, dict] = {}
        self.calls: list[tuple] = []

    def count(self):
        return len(self.docs)

    def add_documents(self, docs):
        ids = []
        for d in docs:
            i = len(self.docs) + 1
            self.docs[i] = d
            ids.append(i)
        return ids

    def get(self, i):
        d = self.docs.get(i)
        return Row(i, d["title"], d.get("category"), d["content"], 1.0) if d else None

    def delete(self, i):
        return self.docs.pop(i, None) is not None

    def search(self, q, k=5, mode="semantic", category=None):
        self.calls.append((q, k, mode, category))
        hits = [SearchHit(1, "Refund policy", "billing", "You can end…", 0.61)] if mode == "semantic" else []
        return SearchResponse(query=q, mode=mode, took_ms=1.0, results=hits)


@pytest.fixture
def client():
    svc = FakeService()
    app.dependency_overrides[get_service] = lambda: svc
    # Don't run the real lifespan (it loads the model and connects to Postgres).
    with TestClient(app, raise_server_exceptions=True) as c:
        yield c, svc
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def _no_lifespan(monkeypatch):
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def noop(_app):
        yield

    monkeypatch.setattr(app.router, "lifespan_context", noop)


def test_search(client):
    c, svc = client
    r = c.get("/search", params={"q": "how do I cancel"})
    assert r.status_code == 200
    body = r.json()
    assert body["results"][0]["title"] == "Refund policy"
    assert svc.calls[-1] == ("how do I cancel", 5, "semantic", None)


def test_search_k_is_capped(client):
    c, svc = client
    c.get("/search", params={"q": "x", "k": 999})
    assert svc.calls[-1][1] == 20


def test_search_validates_input(client):
    c, _ = client
    assert c.get("/search", params={"q": ""}).status_code == 422
    assert c.get("/search", params={"q": "x", "mode": "magic"}).status_code == 422


def test_compare_returns_both(client):
    c, _ = client
    body = c.get("/compare", params={"q": "how do I cancel"}).json()
    assert body["semantic"]["results"] and body["keyword"]["results"] == []


def test_document_crud(client):
    c, _ = client
    r = c.post("/documents", json={"title": "T", "content": "C", "category": "x"})
    assert r.status_code == 201
    doc_id = r.json()["ids"][0]
    assert c.get(f"/documents/{doc_id}").json()["title"] == "T"
    assert c.delete(f"/documents/{doc_id}").status_code == 204
    assert c.get(f"/documents/{doc_id}").status_code == 404


def test_bulk_and_validation(client):
    c, _ = client
    r = c.post("/documents/bulk", json=[{"title": "A", "content": "a"}, {"title": "B", "content": "b"}])
    assert r.status_code == 201 and len(r.json()["ids"]) == 2
    assert c.post("/documents", json={"title": "", "content": "x"}).status_code == 422
    assert c.post("/documents", json={"title": "a", "content": "x", "junk": 1}).status_code == 422


def test_health_and_index(client):
    c, _ = client
    assert c.get("/health").json()["dim"] == 384
    assert "pgvector" in c.get("/").text
