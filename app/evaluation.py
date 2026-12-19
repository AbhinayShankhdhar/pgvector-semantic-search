"""Retrieval metrics for comparing semantic vs keyword search.

hit@k: share of queries whose expected document is in the top k.
MRR:   mean of 1/rank of the expected document (0 if not found).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field


@dataclass
class QueryResult:
    query: str
    expected: str
    qtype: str
    ranked_titles: list[str]

    @property
    def rank(self) -> int | None:
        try:
            return self.ranked_titles.index(self.expected) + 1
        except ValueError:
            return None


@dataclass
class Summary:
    n: int
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    mrr: float
    misses: list[str] = field(default_factory=list)


def summarize(results: Iterable[QueryResult]) -> Summary:
    results = list(results)
    n = len(results)
    if n == 0:
        return Summary(0, 0.0, 0.0, 0.0, 0.0)

    def hit(k: int) -> float:
        return sum(1 for r in results if r.rank is not None and r.rank <= k) / n

    mrr = sum(1 / r.rank for r in results if r.rank) / n
    misses = [r.query for r in results if r.rank is None or r.rank > 3]
    return Summary(n, hit(1), hit(3), hit(5), mrr, misses)


def run_eval(queries: list[dict], search: Callable[[str], list[str]]) -> list[QueryResult]:
    """`search` takes a query string and returns ranked document titles."""
    return [
        QueryResult(q["query"], q["expected"], q.get("type", "all"), search(q["query"]))
        for q in queries
    ]


def by_type(results: list[QueryResult]) -> dict[str, Summary]:
    out = {"all": summarize(results)}
    for t in sorted({r.qtype for r in results}):
        out[t] = summarize(r for r in results if r.qtype == t)
    return out


def markdown_table(semantic: dict[str, Summary], keyword: dict[str, Summary]) -> str:
    lines = [
        "| Query set | n | Method | Hit@1 | Hit@3 | MRR |",
        "|---|---|---|---|---|---|",
    ]
    for group in semantic:
        for name, s in (("Semantic (pgvector)", semantic[group]), ("Keyword (full-text)", keyword[group])):
            lines.append(
                f"| {group} | {s.n} | {name} | {s.hit_at_1:.0%} | {s.hit_at_3:.0%} | {s.mrr:.2f} |"
            )
    return "\n".join(lines)
