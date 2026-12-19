"""Settings from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


@dataclass(frozen=True)
class Settings:
    database_url: str
    embedding_model: str
    embedding_backend: str
    model_cache_dir: str | None
    embedding_dim: int
    hnsw_ef_search: int
    seed_on_startup: bool
    max_k: int


@lru_cache
def get_settings() -> Settings:
    return Settings(
        database_url=os.getenv(
            "DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/semantic_search"
        ),
        # all-MiniLM-L6-v2: small, fast, free, 384-dimension embeddings.
        embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        # "sentence-transformers" (PyTorch) or "fastembed" (ONNX Runtime, low memory)
        embedding_backend=os.getenv("EMBEDDING_BACKEND", "sentence-transformers"),
        model_cache_dir=os.getenv("MODEL_CACHE_DIR") or None,
        embedding_dim=int(os.getenv("EMBEDDING_DIM", "384")),
        hnsw_ef_search=int(os.getenv("HNSW_EF_SEARCH", "100")),
        seed_on_startup=os.getenv("SEED_ON_STARTUP", "false").lower() in ("1", "true", "yes"),
        max_k=int(os.getenv("MAX_K", "20")),
    )
