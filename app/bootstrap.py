"""Build a ready SearchService from settings (used by scripts and tests)."""

from __future__ import annotations

from .config import Settings, get_settings
from .service import SearchService


def build_service(settings: Settings | None = None, with_hnsw: bool = True) -> SearchService:
    from .db import make_pool
    from .embeddings import make_embedder

    s = settings or get_settings()
    embedder = make_embedder(s.embedding_backend, s.embedding_model,
                             expected_dim=s.embedding_dim, cache_dir=s.model_cache_dir)
    service = SearchService(make_pool(s.database_url), embedder, dim=s.embedding_dim,
                            ef_search=s.hnsw_ef_search)
    service.init_schema(with_hnsw=with_hnsw)
    return service
