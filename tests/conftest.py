from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def documents() -> list[dict]:
    return json.loads((ROOT / "data" / "documents.json").read_text())


@pytest.fixture(scope="session")
def eval_queries() -> list[dict]:
    return json.loads((ROOT / "data" / "eval_queries.json").read_text())


def integration_ready() -> str | None:
    """Reason to skip integration tests, or None if they can run."""
    if not os.getenv("DATABASE_URL"):
        return "DATABASE_URL not set"
    for mod in ("psycopg", "pgvector", "sentence_transformers"):
        try:
            __import__(mod)
        except ImportError:
            return f"{mod} not installed"
    return None
