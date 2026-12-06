# Engineering Rules & Agent Harness Protocol

## Workflow
Follow strict Spec-Driven TDD:
1. Read `openspec/SPEC.md` and `openspec/PLAN.md`.
2. Execute one milestone at a time in Red-Green-Refactor order:
   - Write failing `pytest` tests first.
   - Write minimal production code to pass tests.
   - Run verification suite: `ruff check . && mypy --strict app tests && pytest -v`.
3. Do not proceed to the next milestone until all checks pass with zero warnings.

## Code Standards (Zero Slop)
- **No dead code, no placeholder comments (`# TODO`), no unused imports.**
- **Strict typing:** Every function signature must have complete type annotations (`mypy --strict`).
- **Async purity:** Never use synchronous DB drivers or blocking calls inside `async def` functions.
- **SQL discipline:** Push filtering, pagination, ranking, and graph traversal into PostgreSQL (`SQLAlchemy 2.0 select()`), never in Python loops.
- **Minimal AI boundary:** LLM calls are strictly restricted to `app/services/extractor.py` during write-time ingestion. Zero LLM imports or calls allowed in `app/routers/reads.py`.
- **Error handling:** Ingestion must gracefully fall back to `doc_type="UNCLASSIFIED"` if the LLM call fails or times out.