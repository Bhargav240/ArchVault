# ArchVault

ArchVault turns engineering documents (RFCs, post-mortems, runbooks, and architecture decision records) into a queryable service knowledge graph backed by PostgreSQL and `pgvector`.

Instead of putting an LLM in front of every query, ArchVault uses a **write-time AI / zero-AI read** architecture: an LLM runs once when a document is ingested to extract structured entities and embeddings, while all 10 read, search, graph, and analytics endpoints run purely in indexed SQL.

---

## Architecture Flow

```mermaid
flowchart LR
    C["Client / Web UI / CLI"] -->|"POST /v1/documents/ingest"| H{"SHA-256 exists?"}
    H -->|"Yes"| DUP["200 OK (deduplicated=true, 0 LLM calls)"]
    H -->|"No"| LOCK["In-process lock + PG advisory lock"]
    LOCK --> REL["Release DB conn before LLM call"]
    REL --> LLM["1 Structured LLM Call (first 30k chars)\n+ 1 Embedding Call (first 8k chars)"]
    LLM -->|"Timeout / Error / No Key"| FB["Fallback: doc_type = UNCLASSIFIED"]
    LLM --> VAL["Ground against known services\n& shown DECISION docs"]
    FB --> TX["Single PostgreSQL Transaction\n(doc + links + edges + conflicts)"]
    VAL --> TX
    TX --> DB[("PostgreSQL 16 + pgvector\nGIN + HNSW + Generated TSVECTOR")]

    C -->|"10 GET endpoints (Zero AI)"| READ["SQLAlchemy 2.0 Async Queries"]
    READ <--> DB
```

---

## Key AI & Systems Engineering Decisions

These are the specific choices that keep ArchVault fast, cheap, and reliable:

1. **Minimal AI Boundary (Write-Time Only):**
   - LLM calls are strictly isolated to `app/services/extractor.py` during `POST /v1/documents/ingest`.
   - `app/routers/reads.py` has zero LLM imports—every search, similarity lookup, blast-radius traversal, and hotspot query is deterministic SQL.
2. **Deduplication & Concurrency Control:**
   - Documents are hashed with SHA-256 before calling the LLM; identical re-uploads return `200` immediately.
   - Concurrent uploads of the same document coordinate via an in-process lock (so the LLM runs once) and a PostgreSQL transaction-level advisory lock (`pg_advisory_xact_lock`) across workers.
3. **DB Connection Pool Protection:**
   - `ingest_document` reads known services and recent `DECISION` docs, **releases the DB session**, runs the slow LLM/embedding calls, and then opens a fresh transaction to persist. Slow LLM responses cannot exhaust the asyncpg pool.
4. **Anti-Hallucination Grounding:**
   - LLM outputs are validated against PostgreSQL before saving: unknown service names, self-dependencies, and conflicts referencing unshown `DECISION` IDs are dropped.
   - Input is trimmed, stripped of NUL bytes, and capped (`200,000` chars max; LLM sees `LLM_MAX_INPUT_CHARS=30,000`).
5. **Two-Column Full-Text Search (`search_vector` + `rank_vector`):**
   - `search_vector` indexes the full `title || ' ' || raw_content` with a `GIN` index for recall.
   - `rank_vector` indexes `setweight(title, 'A')` + the first 2,000 chars so `ts_rank` prioritizes title matches and stays fast on large documents.
6. **`pgvector` HNSW + Reciprocal Rank Fusion (RRF):**
   - Stored `vector(768)` embeddings use an HNSW cosine index (`hnsw.ef_search=200`) for `GET /v1/documents/{id}/similar`.
   - `GET /v1/search?q=...&similar_to_doc_id=...` fuses the top 100 FTS hits and top 100 vector neighbours in SQL via RRF.
7. **Cycle-Safe Blast Radius (`WITH RECURSIVE`):**
   - Walks `service_dependencies` backwards (callers affected when a service fails) using a breadth-first recursive CTE over `(service_id, depth)` pairs up to depth 5, stopping cycles safely.
8. **Graceful Degradation & Recovery:**
   - LLM timeouts, rate limits, or missing keys never fail ingestion—docs are saved as `UNCLASSIFIED` and remain searchable via FTS.
   - `scripts/retry_failed_extractions.py` and `scripts/backfill_embeddings.py` recover missed extractions/vectors once the provider is healthy.

---

## Database Schema & Indexes

Managed via SQLAlchemy 2.0 (`app/models.py`) with automatic startup `pgvector` setup and schema upgrades (`app/schema_upgrade.py`):

- **`teams`** (`id`, `name` UNIQUE, `slack_channel`, `lead_email`)
- **`services`** (`id`, `name` UNIQUE, `team_id` FK, `tier` `P0|P1|P2`, `repo_url`)
- **`documents`** (`id`, `content_hash` `CHAR(64)` UNIQUE, `title`, `doc_type`, `raw_content`, `ai_summary`, `extracted_metadata` `JSONB`, `embedding` `vector(768)`, `author`, `created_at`, generated `search_vector` & `rank_vector`)
- **`service_doc_links`** (`service_id` FK, `document_id` FK, `relation_type` `OWNED|IMPACTED|REFERENCED`)
- **`service_dependencies`** (`id`, `upstream_service_id` FK, `downstream_service_id` FK, `source_doc_id` FK, unique pair)
- **`decision_conflicts`** (`id`, `service_id` FK, `new_doc_id` FK, `conflicting_doc_id` FK, `conflict_summary`, `status` `OPEN|RESOLVED`, `created_at`)

**Indexes:** `GIN` on `extracted_metadata` (`@>` tag filter), `GIN` on `search_vector`, `HNSW` (`vector_cosine_ops`) on `embedding`, and composite `B-Tree` indexes on `(created_at DESC, id DESC)`, `(author, created_at DESC, id DESC)`, `(doc_type, created_at DESC)`, and foreign keys.

---

## Quick Start

**Prerequisites:** Python 3.12+, [`uv`](https://docs.astral.sh/uv/), and Docker (or local PostgreSQL 16+ with `pgvector`).

```bash
# 1. Install dependencies
uv sync --python 3.12

# 2. Start PostgreSQL 16 + pgvector
docker compose up -d

# 3. Configure environment (pre-set for Gemini free tier; also supports OpenAI or empty key)
cp .env.example .env

# 4. Seed sample data (4 teams, 10 services, 30 docs) + generate embeddings
make seed
uv run python -m scripts.backfill_embeddings

# 5. Start the API + Web Dashboard
make dev
```

- **Web Dashboard:** [http://localhost:8000/](http://localhost:8000/)
- **Swagger API Docs:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **Terminal CLI:**
  ```bash
  uv run python -m scripts.cli ingest-dir ./openspec --author you@company.com
  uv run python -m scripts.cli search "latency"
  uv run python -m scripts.cli hotspots
  uv run python -m scripts.cli blast-radius api-gateway
  ```

---

## API Reference

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Minimal vanilla HTML/JS dashboard |
| `GET` | `/health` | Verifies API + PostgreSQL connectivity (`SELECT 1`) |
| `POST` | `/v1/orgs/bootstrap` | Idempotently create teams and services |
| `POST` | `/v1/documents/ingest` | SHA-256 dedup (`200`) or LLM extract + embed + persist (`201`) |
| `GET` | `/v1/teams` | Teams with `service_count` and `open_conflict_count` (`LEFT JOIN` + `GROUP BY`) |
| `GET` | `/v1/services` | Filter services by `team_id` and/or `tier` |
| `GET` | `/v1/services/{id}/context` | Team, total `document_count`, 50 latest summaries, and open conflicts |
| `GET` | `/v1/services/{id}/blast-radius` | Cycle-safe impacted callers up to 5 hops (`WITH RECURSIVE`) |
| `GET` | `/v1/services/{id}/conflicts` | Decision conflicts filtered by `OPEN` / `RESOLVED` |
| `GET` | `/v1/documents` | Keyset cursor-paginated feed (`doc_type`, `author`, JSONB `tag`) |
| `GET` | `/v1/documents/{id}` | Full document detail with `raw_content` and linked services |
| `GET` | `/v1/documents/{id}/similar` | Nearest documents by `pgvector` HNSW cosine distance |
| `GET` | `/v1/search?q=...` | Weighted `ts_rank` FTS (+ optional `similar_to_doc_id` for RRF hybrid search) |
| `GET` | `/v1/analytics/hotspots` | Ranks services by post-mortems + conflicts (`DENSE_RANK() OVER (...)`) |

---

## Spec-Driven TDD, Evals & Work Tree

Built following [openspec/SPEC.md](openspec/SPEC.md), [openspec/PLAN.md](openspec/PLAN.md), and [AGENTS.md](AGENTS.md):

```bash
make test                                         # ruff + mypy --strict + 35 pytest tests
make eval                                         # Offline golden extraction check (--live for LLM)
uv run python -m scripts.retry_failed_extractions # Re-run LLM on UNCLASSIFIED docs
```

```text
.
├── AGENTS.md                        # Engineering standards & TDD workflow
├── Makefile                         # dev, seed, test, eval shortcuts
├── docker-compose.yml               # pgvector/pgvector:pg16
├── pyproject.toml                   # Dependencies, ruff, mypy --strict, pytest config
├── .env.example                     # Environment template
├── openspec/
│   ├── SPEC.md                      # System & API specification
│   └── PLAN.md                      # Milestone TDD execution plan
├── app/
│   ├── main.py                      # FastAPI app, lifespan, error handler, UI route
│   ├── config.py                    # Pydantic settings (DB, LLM, HNSW, truncation)
│   ├── database.py                  # Async SQLAlchemy engine & session factory
│   ├── models.py                    # 6 ORM models + GIN, B-Tree, HNSW indexes
│   ├── schema_upgrade.py            # Startup pgvector setup & schema migration
│   ├── schemas.py                   # Pydantic v2 API & LLM structured output schemas
│   ├── routers/
│   │   ├── writes.py                # POST /v1/orgs/bootstrap, /v1/documents/ingest
│   │   └── reads.py                 # 10 zero-AI read, search, graph & analytics routes
│   ├── services/
│   │   ├── extractor.py             # LLM structured extraction, embeddings & fallback
│   │   └── ingestion.py             # SHA-256 dedup, advisory locks & DB persistence
│   └── static/index.html            # Minimal web dashboard
├── scripts/
│   ├── seed.py                      # Idempotent sample data loader
│   ├── cli.py                       # Terminal CLI
│   ├── backfill_embeddings.py       # Fills missing document embeddings
│   ├── retry_failed_extractions.py  # Re-runs extraction on UNCLASSIFIED docs
│   └── eval_extraction.py           # Offline & --live extraction accuracy/F1 evaluator
└── tests/
    ├── conftest.py                  # Isolated archvault_test DB & AsyncClient fixtures
    ├── test_m1_ingestion.py         # Bootstrap, ingestion, dedup, conflicts, timeout fallback
    ├── test_m2_core_gets.py         # Teams, services, context, cursor pagination, FTS
    ├── test_m3_analytics.py         # Recursive CTE blast radius, cycles, conflicts, hotspots
    ├── test_m4_eval_and_hybrid.py   # Health, UI, RRF hybrid search, SQLi/bounds, evals
    ├── test_m5_fixes.py             # Parallel races, NUL bytes, dependency diff, cursors
    ├── test_m6_pgvector.py          # Vector fitting, HNSW index, schema upgrade, backfill
    └── test_m7_scale_and_recovery.py# Pool isolation, capped context, dense graph, retries
```
