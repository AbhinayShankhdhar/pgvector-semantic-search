"""Compare semantic search (pgvector) with PostgreSQL full-text search.

Runs every query in data/eval_queries.json through both methods and reports
Hit@1, Hit@3 and MRR, overall and per query type.

Usage:
  python scripts/evaluate.py                 # needs a seeded database
  python scripts/evaluate.py --out docs/eval_results.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.bootstrap import build_service  # noqa: E402
from app.evaluation import by_type, markdown_table, run_eval  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", type=Path, help="also write the results table to this markdown file")
    args = ap.parse_args()

    queries = json.loads((ROOT / "data" / "eval_queries.json").read_text())
    svc = build_service()
    if svc.count() == 0:
        print("Database is empty. Run: python scripts/seed.py --reset")
        return 1

    def ranked(mode):
        return lambda q: [h.title for h in svc.search(q, k=args.k, mode=mode).results]

    sem = run_eval(queries, ranked("semantic"))
    kw = run_eval(queries, ranked("keyword"))
    sem_s, kw_s = by_type(sem), by_type(kw)

    table = markdown_table(sem_s, kw_s)
    print(table)
    print()
    print("Per-query ranks of the expected document (- = not in top k):")
    print(f"{'query':52} {'semantic':>9} {'keyword':>8}")
    for s, k in zip(sem, kw, strict=True):
        print(f"{s.query[:52]:52} {s.rank or '-':>9} {k.rank or '-':>8}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            f"# Evaluation: semantic vs keyword\n\n{len(queries)} queries, top {args.k}, "
            f"model `{svc.embedder.model_name}`.\n\n{table}\n"
        )
        print(f"\nwrote {args.out}")
    svc.pool.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
