# TDD Execution Plan

## Milestone 1: Schema & Idempotent Ingestion
- **Tests (`tests/test_m1_ingestion.py`):**
  1. Bootstrap teams and services.
  2. Ingest RFC -> returns `201`, links mentioned services, creates dependency edges.
  3. Re-ingest identical `raw_content` -> returns `200`, `deduplicated=True`, LLM called once.
  4. Ingest conflicting `DECISION` doc -> creates row in `decision_conflicts`.
  5. Simulate LLM timeout -> ingestion succeeds with `doc_type="UNCLASSIFIED"`.
- **Implementation:** `models.py`, `schemas.py`, `services/extractor.py`, `services/ingestion.py`, `routers/writes.py`.

## Milestone 2: Core GET Endpoints & Full-Text Search
- **Tests (`tests/test_m2_core_gets.py`):**
  1. `GET /v1/teams` and `GET /v1/services` filtering.
  2. `GET /v1/services/{id}/context` aggregated response.
  3. `GET /v1/documents` cursor pagination (verify zero overlap/gaps across pages) and JSONB `tag` filtering.
  4. `GET /v1/search?q=...` relevance ordering via `ts_rank`.
- **Implementation:** `routers/reads.py` (endpoints 1, 2, 3, 6, 7, 8).

## Milestone 3: Graph Traversal & SQL Window Analytics
- **Tests (`tests/test_m3_analytics.py`):**
  1. Build 4-level chain (`A -> B -> C -> D`); assert `GET /v1/services/A/blast-radius` returns `B, C, D` with accurate `depth` (`1, 2, 3`) and handles cycles safely.
  2. `GET /v1/services/{id}/conflicts` filtering by status.
  3. `GET /v1/analytics/hotspots` verifies `DENSE_RANK()` ordering across services.
- **Implementation:** `routers/reads.py` (endpoints 4, 5, 9).

## Milestone 4: Seed Script & Final Verification
- Create `scripts/seed.py` populating 4 teams, 10 services, and 30 realistic RFCs/post-mortems/decisions.
- Run `ruff check . && mypy --strict app tests && pytest -v` and verify Swagger `/docs`.