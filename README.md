# Semantic Search with pgvector

Meaning-based search on the PostgreSQL you already know.
Documents are stored as **384-dimension embeddings** (Sentence Transformers) in a
**pgvector** column, ranked by **cosine distance in SQL**, and served by **FastAPI**.

Searching **"how do I cancel"** finds **"Refund policy"**, though the two share no keywords.
PostgreSQL full-text search returns nothing for the same query.

> **Live demo:** https://pgvector-semantic-search.onrender.com · [API docs](https://pgvector-semantic-search.onrender.com/docs) (free instance: first load after idle takes ~50 s)
> ![screenshot](docs/screenshot.png)

## How it works

```
                ┌───────────────────── PostgreSQL 16 + pgvector ─────────────────────┐
 query ─► Sentence Transformers ─► 384-d vector ─► ORDER BY embedding <=> $q LIMIT k   │ HNSW index
 (all-MiniLM-L6-v2)                │                                                    │
                ─► plainto_tsquery ─► tsv @@ query ORDER BY ts_rank_cd  (baseline)      │ GIN index
                └────────────────────────────────────────────────────────────────────┘
```

```sql
CREATE TABLE documents (
  id        BIGSERIAL PRIMARY KEY,
  title     TEXT NOT NULL,
  category  TEXT,
  content   TEXT NOT NULL,
  embedding vector(384) NOT NULL,                   -- semantic search
  tsv       tsvector GENERATED ALWAYS AS (...)      -- keyword baseline
);
CREATE INDEX ON documents USING hnsw (embedding vector_cosine_ops);

SELECT title, 1 - (embedding <=> $1) AS score       -- cosine similarity
FROM documents
ORDER BY embedding <=> $1                           -- cosine distance
LIMIT 5;
```

- **Embeddings:** `all-MiniLM-L6-v2` runs locally on CPU, free, no API key. Vectors are L2-normalized, so cosine distance and dot product rank the same.
- **Text embedded:** `"<title>. <content>"`.
- **HNSW index:** `m=16, ef_construction=64`; `hnsw.ef_search` is set per query (default 100, chosen from the benchmark) to trade recall for speed.
- **Fair baseline:** the keyword search ORs the query terms (any word can match), with the title weighted above the body.

## Project layout

```
app/
  main.py         FastAPI routes: /search, /compare, /documents, /health, demo page
  service.py      SearchService: embed → query → results
  repository.py   all SQL: schema, HNSW index, semantic + keyword search
  embeddings.py   Sentence Transformers wrapper (384-d, normalized)
  evaluation.py   Hit@k and MRR metrics
  db.py           psycopg connection pool with pgvector registered
data/
  documents.json      42 help-center articles for a fictional notes app
  eval_queries.json   30 test queries: 20 paraphrased, 10 keyword-style
scripts/
  seed.py             embed and load the documents
  evaluate.py         semantic vs full-text report
  benchmark_index.py  latency and recall with vs without HNSW
tests/                unit, API (fake service) and integration (real pgvector) tests
```

## Run it (Docker, recommended)

```bash
docker compose up --build
```

This starts `pgvector/pgvector:pg16` and the API, then seeds the documents on first start.
Open http://localhost:8000 for the side-by-side demo, or http://localhost:8000/docs.

```bash
curl "http://localhost:8000/search?q=how%20do%20I%20cancel&k=3"
curl "http://localhost:8000/compare?q=talk%20to%20a%20human"
curl -X POST localhost:8000/documents -H 'content-type: application/json' \
     -d '{"title":"Pet policy","content":"Dogs are welcome on Fridays.","category":"office"}'
```

### Without Docker for the API

```bash
docker compose up -d db
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
cp .env.example .env
python scripts/seed.py --reset
uvicorn app.main:app --reload
```

## API

| Method | Path | Description |
|---|---|---|
| GET | `/search?q=&k=5&mode=semantic\|keyword&category=` | Search; `score` is cosine similarity (semantic) or `ts_rank_cd` (keyword) |
| GET | `/compare?q=&k=5` | Same query with both methods, side by side |
| POST | `/documents` | Add one document (embedded on insert) |
| POST | `/documents/bulk` | Add up to 500 documents |
| GET / DELETE | `/documents/{id}` | Fetch or delete a document |
| GET | `/health` | Status, document count, model, dimension |

## Test, evaluate, benchmark

```bash
pytest -v                                    # unit + API tests (no database needed)
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/semantic_search pytest -v -s
                                             # + integration tests against real pgvector
python scripts/evaluate.py                   # semantic vs full-text: Hit@1, Hit@3, MRR
python scripts/benchmark_index.py --rows 50000   # exact scan vs HNSW: latency, recall
```

The integration tests check the "Done when" condition, that the vectors are 384-d,
that the HNSW index appears in the query plan, and that semantic search beats
full-text search on the eval set. GitHub Actions runs all of this against a real
`pgvector/pgvector:pg16` service on every push.

### Results

**Semantic vs keyword** on 30 test queries (42 documents, top 5), from `scripts/evaluate.py`:

| Query set | n | Method | Hit@1 | Hit@3 |
|---|---|---|---|---|
| all | 30 | **Semantic (pgvector)** | **73%** | **97%** |
| all | 30 | Keyword (full-text) | 63% | 67% |
| paraphrase | 20 | **Semantic (pgvector)** | **65%** | **95%** |
| paraphrase | 20 | Keyword (full-text) | 45% | 50% |
| keyword | 10 | Semantic (pgvector) | 90% | 100% |
| keyword | 10 | Keyword (full-text) | 100% | 100% |

Keyword search finds nothing for 8 of the 20 paraphrased queries ("talk to a human",
"make the screen black at night"). Semantic search puts the right answer in the top 3
for all but one. "how do I cancel" returns "Refund policy" at rank 3; keyword search
returns no results.

**HNSW index** on 50,000 synthetic 384-d vectors (structured like real embeddings),
from `scripts/benchmark_index.py`:

| Method | Avg latency | p95 latency | Recall@10 |
|---|---|---|---|
| Exact (sequential scan) | 58.1 ms | 106.4 ms | 100% |
| HNSW, ef_search=40 | 2.4 ms | 3.3 ms | 94% |
| **HNSW, ef_search=100** | **3.6 ms** | **4.4 ms** | **100%** |
| HNSW, ef_search=200 | 5.5 ms | 6.7 ms | 100% |

At `ef_search=100` the index is **16x faster** than an exact scan with no loss of recall.
Index build took 55 s. Measured on a Windows laptop with Docker Desktop.

Why structured data: in purely random 384-d vectors every point is almost equally
distant from every other, so nearest neighbours are meaningless and HNSW recall drops
to ~10% (`--data random` shows this). Real embeddings have low intrinsic dimension.

## Deploy (free): Neon + Render

```
 browser ──► Render (free web service, Docker)  ──►  Neon (serverless PostgreSQL + pgvector)
             FastAPI + all-MiniLM-L6-v2 on ONNX Runtime        same region (US East)
```

**Why ONNX on Render:** Render's free plan has 512 MB of RAM, which PyTorch alone nearly
fills. `Dockerfile.render` runs the *same* `all-MiniLM-L6-v2` model through ONNX Runtime
(`fastembed`) instead, selected with `EMBEDDING_BACKEND=fastembed`. CI checks that both
engines produce matching vectors (cosine > 0.99), so documents embedded with one can be
searched with the other.

1. **Database:** create a free project on [Neon](https://neon.tech) in **AWS US East 1**
   and copy the direct connection string. The app enables `vector` itself.
2. **App:** on [Render](https://render.com), **New → Blueprint**, pick this repo. It reads
   `render.yaml` (Docker, `Dockerfile.render`, free plan). Paste the Neon string as
   `DATABASE_URL` when asked.
3. Open the service URL. With `SEED_ON_STARTUP=true` the 42 documents load on first start.

Free services sleep after 15 minutes without traffic; the first request after that takes
about a minute while the container starts. The database sits next to the app (US East)
because every search queries it; the visitor's distance matters much less.

## Design notes and next steps

- Documents are short help articles, so each is embedded whole. Long documents
  would need chunking first (see the Production RAG project).
- Category filters are applied after the HNSW scan. On large tables with rare
  categories, enable pgvector's iterative scans (`hnsw.iterative_scan`, pgvector 0.8+).
- Next: hybrid search (merge keyword + vector results) and cross-encoder reranking.
