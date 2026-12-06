# Specification: ArchVault, Engineering Knowledge & Service Context API

## 1. Objective
A FastAPI + PostgreSQL REST API that turns engineering documents (RFCs, post-mortems, runbooks, decisions) into a queryable map of services, dependencies and decision conflicts. The LLM runs only when a document is saved (one structured extraction call plus one embedding call, behind SHA-256 deduplication). All 10 read endpoints are answered by indexed PostgreSQL queries with no LLM calls.

## 2. Stack
- Python 3.12+, FastAPI, Pydantic v2, SQLAlchemy 2.0 (async), `asyncpg`, PostgreSQL 16 with `pgvector`
- OpenAI SDK against any OpenAI-compatible provider (OpenAI, Gemini)
- Testing and linting: `pytest`, `pytest-asyncio`, `httpx`, `ruff`, `mypy --strict`

## 3. Database Schema & Indexes
1. `teams` (`id` UUID PK, `name` UNIQUE, `slack_channel`, `lead_email`)
2. `services` (`id` UUID PK, `name` UNIQUE, `team_id` FK, `tier` [`P0`|`P1`|`P2`], `repo_url`)
3. `documents` (`id` UUID PK, `content_hash` CHAR(64) UNIQUE, `title`, `doc_type`, `raw_content`, `ai_summary`, `extracted_metadata` JSONB, `embedding` `vector(768)`, `author`, `created_at` TIMESTAMPTZ, plus two generated columns: `search_vector` (full text, used for matching) and `rank_vector` (title weighted highest plus the first 2,000 characters, used for ordering))
4. `service_doc_links` (`service_id` FK, `document_id` FK, `relation_type` [`OWNED`|`IMPACTED`|`REFERENCED`], composite PK)
5. `service_dependencies` (`id` UUID PK, `upstream_service_id` FK, `downstream_service_id` FK, `source_doc_id` FK, unique on `(upstream_service_id, downstream_service_id)`). An edge means "upstream calls downstream".
6. `decision_conflicts` (`id` UUID PK, `service_id` FK, `new_doc_id` FK, `conflicting_doc_id` FK, `conflict_summary`, `status` [`OPEN`|`RESOLVED`], `created_at`)

**Indexes:**
- GIN on `documents.extracted_metadata` (tag filter)
- GIN on `documents.search_vector` (full-text search)
- HNSW on `documents.embedding` with cosine distance (similar documents, hybrid search)
- B-tree on `(created_at DESC, id DESC)`, `(author, created_at DESC, id DESC)` and `(doc_type, created_at DESC)` (document list and its filters)
- B-tree on `service_dependencies.downstream_service_id` and `source_doc_id`, `service_doc_links.document_id`, and `decision_conflicts` (`service_id, status`), `new_doc_id`, `conflicting_doc_id`

The server creates the schema on a new database and upgrades an older one in place on startup (`app/schema_upgrade.py`).

## 4. API Endpoints

### Write Endpoints (2)
- `POST /v1/orgs/bootstrap`: create teams and services; sending the same payload again creates nothing.
- `POST /v1/documents/ingest`: hash the text; if it exists return `200` with `deduplicated=true`. Otherwise call the LLM (without holding a database connection), check its answer against known services and shown decisions, save everything in one transaction, and return `201`. If the LLM fails, save the document as `UNCLASSIFIED`.

### Read Endpoints (10, no LLM calls)
1. `GET /v1/teams`: teams with `service_count` and `open_conflict_count`.
2. `GET /v1/services`: filter by `team_id`, `tier`.
3. `GET /v1/services/{service_id}/context`: team, `document_count`, the 50 latest documents (without full text), open conflicts.
4. `GET /v1/services/{service_id}/blast-radius`: services impacted if this one fails (callers, then their callers), up to depth 5. Breadth-first recursive CTE over (service, depth) pairs, so cost stays bounded on dense graphs and cycles stop.
5. `GET /v1/services/{service_id}/conflicts`: conflicts for the service, filtered by `OPEN` or `RESOLVED`.
6. `GET /v1/documents`: keyset-paginated list (`cursor`, `limit`) with filters `doc_type`, `author`, `tag` (JSONB `@>`); items leave out the full text.
7. `GET /v1/documents/{doc_id}`: one document with full text and linked services.
8. `GET /v1/documents/{doc_id}/similar`: nearest documents by `pgvector` cosine distance.
9. `GET /v1/search`: full-text search with `q`, matched on `search_vector`, ordered by `ts_rank` on `rank_vector`. With `similar_to_doc_id`, the top 100 keyword hits and the top 100 vector neighbours are combined with Reciprocal Rank Fusion.
10. `GET /v1/analytics/hotspots`: services ranked by post-mortems plus conflicts with `DENSE_RANK()`.

## 5. Reliability Rules
- The LLM's output is never trusted as is: unknown service names, self-dependencies and conflicts pointing at decisions it was not shown are dropped.
- LLM failure or timeout never fails an upload. `scripts/retry_failed_extractions.py` re-runs extraction later; `scripts/backfill_embeddings.py` fills missing embeddings.
- Only the first `LLM_MAX_INPUT_CHARS` characters go to the LLM; search and storage use the full text.
- Parallel uploads of the same text produce one document and, within a process, one LLM call.
- Text inputs are trimmed and stripped of NUL bytes; invalid input returns `422`, an invalid cursor `400`, an unknown id `404`, and database errors a sanitized `500`.
