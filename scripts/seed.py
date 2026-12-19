"""Embed data/documents.json and load it into PostgreSQL.

Usage:
  python scripts/seed.py            # append
  python scripts/seed.py --reset    # empty the table first
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.bootstrap import build_service  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="truncate the documents table first")
    args = ap.parse_args()

    t0 = time.perf_counter()
    svc = build_service()
    print(f"model loaded in {time.perf_counter() - t0:.1f}s ({svc.embedder.model_name}, {svc.dim}-d)")

    t1 = time.perf_counter()
    n = svc.seed(reset=args.reset)
    print(f"embedded and inserted {n} documents in {time.perf_counter() - t1:.1f}s")
    print(f"table now holds {svc.count()} documents")
    svc.pool.close()


if __name__ == "__main__":
    main()
