"""Measure what the HNSW index buys you as the table grows.

Loads N synthetic 384-d unit vectors into a scratch table, then for the same
query vectors measures:
  * exact search (sequential scan, no index)
  * HNSW search  (approximate, index scan) at several ef_search values
and reports average / p95 latency plus HNSW recall@k against the exact results.

Data: by default vectors are "structured": drawn from a 24-dimensional latent
space and projected into 384-d, like real sentence embeddings, which have a
low intrinsic dimension. Purely random 384-d vectors (--data random) are a
degenerate case where every point is almost equally far from every other, so
"nearest neighbour" is meaningless and any approximate index scores badly.

Usage:
  python scripts/benchmark_index.py --rows 50000 --queries 100
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import psycopg  # noqa: E402
from pgvector.psycopg import register_vector  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db import ensure_extension  # noqa: E402

TABLE = "bench_vectors"


def timed_queries(conn, queries: np.ndarray, k: int, ef_search: int | None) -> tuple[list[float], list[list[int]]]:
    times, results = [], []
    with conn.cursor() as cur:
        if ef_search:
            cur.execute("SELECT set_config('hnsw.ef_search', %s, false)", (str(ef_search),))
        for q in queries:
            t0 = time.perf_counter()
            cur.execute(f"SELECT id FROM {TABLE} ORDER BY embedding <=> %s LIMIT %s", (q, k))
            ids = [r[0] for r in cur.fetchall()]
            times.append((time.perf_counter() - t0) * 1000)
            results.append(ids)
    return times, results


def p95(xs: list[float]) -> float:
    return sorted(xs)[max(0, int(len(xs) * 0.95) - 1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=50_000)
    ap.add_argument("--queries", type=int, default=100)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--ef-search", type=int, nargs="+", default=[40, 100, 200],
                    help="one or more hnsw.ef_search values to test")
    ap.add_argument("--data", choices=["structured", "random"], default="structured")
    ap.add_argument("--keep", action="store_true", help="keep the scratch table")
    args = ap.parse_args()

    s = get_settings()
    dim = s.embedding_dim
    rng = np.random.default_rng(42)

    latent_dim = 24
    projection = rng.standard_normal((latent_dim, dim)).astype(np.float32)

    def unit(n):
        if args.data == "random":
            v = rng.standard_normal((n, dim)).astype(np.float32)
        else:
            z = rng.standard_normal((n, latent_dim)).astype(np.float32)
            noise = 0.05 * rng.standard_normal((n, dim)).astype(np.float32)
            v = z @ projection + noise * np.linalg.norm(projection, axis=1).mean()
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    ensure_extension(s.database_url)
    with psycopg.connect(s.database_url, autocommit=True, prepare_threshold=None) as conn:
        register_vector(conn)
        conn.execute(f"DROP TABLE IF EXISTS {TABLE}")
        conn.execute(f"CREATE TABLE {TABLE} (id BIGSERIAL PRIMARY KEY, embedding vector({dim}) NOT NULL)")

        print(f"loading {args.rows:,} {args.data} {dim}-d vectors…")
        t0 = time.perf_counter()
        with conn.cursor() as cur, cur.copy(f"COPY {TABLE} (embedding) FROM STDIN WITH (FORMAT BINARY)") as copy:
            copy.set_types(["vector"])
            for start in range(0, args.rows, 10_000):
                for v in unit(min(10_000, args.rows - start)):
                    copy.write_row([v])
        conn.execute(f"ANALYZE {TABLE}")
        print(f"  loaded in {time.perf_counter() - t0:.1f}s")

        queries = unit(args.queries)
        timed_queries(conn, queries[:5], args.k, None)  # warm the cache
        exact_t, exact_ids = timed_queries(conn, queries, args.k, None)

        print("building HNSW index (m=16, ef_construction=64)…")
        conn.execute("SET maintenance_work_mem = '512MB'")
        t0 = time.perf_counter()
        conn.execute(f"CREATE INDEX ON {TABLE} USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)")
        build_s = time.perf_counter() - t0
        print(f"  built in {build_s:.1f}s")

        hnsw_runs = []
        for ef in args.ef_search:
            timed_queries(conn, queries[:5], args.k, ef)  # warm up
            t, ids = timed_queries(conn, queries, args.k, ef)
            recall = statistics.mean(len(set(a) & set(b)) / args.k for a, b in zip(exact_ids, ids, strict=True))
            hnsw_runs.append((ef, t, recall))

        plan = conn.execute(
            f"EXPLAIN SELECT id FROM {TABLE} ORDER BY embedding <=> %s LIMIT %s", (queries[0], args.k)
        ).fetchall()
        uses_index = any("Index Scan" in r[0] for r in plan)

        if not args.keep:
            conn.execute(f"DROP TABLE {TABLE}")

    exact_avg = statistics.mean(exact_t)
    print()
    print(f"| Rows | Method | Avg latency | p95 latency | Recall@{args.k} |")
    print("|---|---|---|---|---|")
    print(f"| {args.rows:,} | Exact (no index) | {exact_avg:.1f} ms | {p95(exact_t):.1f} ms | 100% |")
    for ef, t, recall in hnsw_runs:
        print(f"| {args.rows:,} | HNSW (ef_search={ef}) | {statistics.mean(t):.1f} ms | {p95(t):.1f} ms | {recall:.0%} |")
    print()
    for ef, t, recall in hnsw_runs:
        print(f"ef_search={ef}: {exact_avg / statistics.mean(t):.1f}x faster than exact at {recall:.0%} recall")
    print(f"index build took {build_s:.1f}s; planner uses index: {uses_index}; data: {args.data}")


if __name__ == "__main__":
    main()
