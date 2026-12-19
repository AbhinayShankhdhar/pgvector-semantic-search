"""FastAPI app: semantic search over PostgreSQL with pgvector."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse

from .config import get_settings
from .schemas import CompareOut, CreatedOut, DocumentIn, DocumentOut, HealthOut, SearchOut
from .service import SearchService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("semantic-search")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Heavy imports here so tests can import the app without them.
    from .db import make_pool
    from .embeddings import make_embedder

    s = get_settings()
    log.info("loading embedding model %s (%s)", s.embedding_model, s.embedding_backend)
    embedder = make_embedder(s.embedding_backend, s.embedding_model,
                             expected_dim=s.embedding_dim, cache_dir=s.model_cache_dir)
    pool = make_pool(s.database_url)
    service = SearchService(pool, embedder, dim=s.embedding_dim, ef_search=s.hnsw_ef_search)
    service.init_schema(with_hnsw=True)
    if s.seed_on_startup and service.count() == 0:
        n = service.seed()
        log.info("seeded %d documents", n)
    app.state.service = service
    log.info("ready: %d documents", service.count())
    try:
        yield
    finally:
        pool.close()


app = FastAPI(
    title="Semantic Search with pgvector",
    version="1.0.0",
    description="Meaning-based search on PostgreSQL using pgvector and Sentence Transformers.",
    lifespan=lifespan,
)


def get_service(request: Request) -> SearchService:
    return request.app.state.service


def _search_out(resp) -> SearchOut:
    return SearchOut.model_validate(asdict(resp))


@app.get("/health", response_model=HealthOut)
def health(svc: SearchService = Depends(get_service)) -> HealthOut:
    return HealthOut(status="ok", documents=svc.count(), model=svc.embedder.model_name, dim=svc.dim)


@app.get("/search", response_model=SearchOut)
def search(
    q: str = Query(min_length=1, max_length=500, description="Search text"),
    k: int = Query(5, ge=1),
    mode: Literal["semantic", "keyword"] = "semantic",
    category: str | None = None,
    svc: SearchService = Depends(get_service),
) -> SearchOut:
    k = min(k, get_settings().max_k)
    return _search_out(svc.search(q, k=k, mode=mode, category=category))


@app.get("/compare", response_model=CompareOut)
def compare(
    q: str = Query(min_length=1, max_length=500),
    k: int = Query(5, ge=1),
    svc: SearchService = Depends(get_service),
) -> CompareOut:
    """Same query, semantic vs keyword, side by side."""
    k = min(k, get_settings().max_k)
    return CompareOut(
        query=q,
        semantic=_search_out(svc.search(q, k=k, mode="semantic")),
        keyword=_search_out(svc.search(q, k=k, mode="keyword")),
    )


@app.post("/documents", response_model=CreatedOut, status_code=status.HTTP_201_CREATED)
def add_document(doc: DocumentIn, svc: SearchService = Depends(get_service)) -> CreatedOut:
    return CreatedOut(ids=svc.add_documents([doc.model_dump()]))


@app.post("/documents/bulk", response_model=CreatedOut, status_code=status.HTTP_201_CREATED)
def add_documents(docs: list[DocumentIn], svc: SearchService = Depends(get_service)) -> CreatedOut:
    if len(docs) > 500:
        raise HTTPException(413, "At most 500 documents per request.")
    return CreatedOut(ids=svc.add_documents([d.model_dump() for d in docs]))


@app.get("/documents/{doc_id}", response_model=DocumentOut)
def get_document(doc_id: int, svc: SearchService = Depends(get_service)) -> DocumentOut:
    row = svc.get(doc_id)
    if row is None:
        raise HTTPException(404, "Document not found.")
    return DocumentOut(id=row.id, title=row.title, category=row.category, content=row.content)


@app.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(doc_id: int, svc: SearchService = Depends(get_service)) -> None:
    if not svc.delete(doc_id):
        raise HTTPException(404, "Document not found.")


_INDEX = (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    return _INDEX
