"""SearchService: glues the embedder and the database together.

The API and scripts talk only to this class, so tests can swap in a fake.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from . import repository as repo
from .embeddings import Embedder, document_text

Mode = Literal["semantic", "keyword"]
DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "documents.json"


@dataclass
class SearchHit:
    id: int
    title: str
    category: str | None
    snippet: str
    score: float


@dataclass
class SearchResponse:
    query: str
    mode: Mode
    took_ms: float
    results: list[SearchHit]


def _snippet(text: str, n: int = 180) -> str:
    return text if len(text) <= n else text[: n].rsplit(" ", 1)[0] + "…"


class SearchService:
    def __init__(self, pool, embedder: Embedder, dim: int, ef_search: int = 40):
        self.pool = pool
        self.embedder = embedder
        self.dim = dim
        self.ef_search = ef_search

    # ---------- setup ----------
    def init_schema(self, with_hnsw: bool = True) -> None:
        with self.pool.connection() as conn:
            repo.ensure_schema(conn, self.dim, with_hnsw=with_hnsw)

    def seed(self, docs: list[dict[str, Any]] | None = None, reset: bool = False) -> int:
        docs = docs if docs is not None else json.loads(DATA_FILE.read_text())
        with self.pool.connection() as conn:
            if reset:
                repo.reset(conn)
        return len(self.add_documents(docs))

    # ---------- writes ----------
    def add_documents(self, docs: list[dict[str, Any]]) -> list[int]:
        if not docs:
            return []
        vecs = self.embedder.embed([document_text(d["title"], d["content"]) for d in docs])
        with self.pool.connection() as conn:
            return repo.insert_documents(conn, docs, vecs)

    def delete(self, doc_id: int) -> bool:
        with self.pool.connection() as conn:
            return repo.delete_document(conn, doc_id)

    # ---------- reads ----------
    def get(self, doc_id: int) -> repo.Row | None:
        with self.pool.connection() as conn:
            return repo.get_document(conn, doc_id)

    def count(self) -> int:
        with self.pool.connection() as conn:
            return repo.count_documents(conn)

    def search(self, query: str, k: int = 5, mode: Mode = "semantic",
               category: str | None = None) -> SearchResponse:
        t0 = time.perf_counter()
        with self.pool.connection() as conn:
            if mode == "semantic":
                qvec = self.embedder.embed([query])[0]
                rows = repo.semantic_search(conn, qvec, k, category, self.ef_search)
            elif mode == "keyword":
                rows = repo.keyword_search(conn, query, k, category)
            else:
                raise ValueError(f"unknown mode: {mode}")
        took = (time.perf_counter() - t0) * 1000
        hits = [SearchHit(r.id, r.title, r.category, _snippet(r.content), round(r.score, 4)) for r in rows]
        return SearchResponse(query=query, mode=mode, took_ms=round(took, 2), results=hits)
