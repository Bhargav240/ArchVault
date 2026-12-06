import asyncio
import base64
import json
from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import AsyncMock, patch

from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.database import get_db
from app.main import app
from app.models import EMBEDDING_DIMENSIONS, Document, ServiceDependency
from app.schemas import ExtractedDependency, LLMExtractionResult

SERVICES = {
    "teams": [{"name": "Core", "slack_channel": "#core", "lead_email": "core@x.dev"}],
    "services": [
        {"name": "svc-a", "team_name": "Core", "tier": "P0", "repo_url": "https://x/a"},
        {"name": "svc-b", "team_name": "Core", "tier": "P1", "repo_url": "https://x/b"},
    ],
}


def _extraction(**kwargs: Any) -> LLMExtractionResult:
    return LLMExtractionResult(doc_type="RFC", ai_summary="summary", **kwargs)


async def test_parallel_identical_requests_never_500(
    db_session: AsyncSession, db_engine: AsyncEngine
) -> None:
    """Same document sent 5 times at once: one insert, one LLM call, the rest deduplicated."""

    async def _session_per_request() -> AsyncGenerator[AsyncSession, None]:
        async with AsyncSession(db_engine, expire_on_commit=False) as session:
            yield session

    calls = 0

    async def _slow_llm(**_: Any) -> LLMExtractionResult:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.2)
        return _extraction()

    app.dependency_overrides[get_db] = _session_per_request
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
            boot = await asyncio.gather(
                *[c.post("/v1/orgs/bootstrap", json=SERVICES) for _ in range(5)]
            )
            assert [r.status_code for r in boot] == [200] * 5
            assert sum(r.json()["teams_created"] for r in boot) == 1

            body = {"title": "Race", "raw_content": "same text sent in parallel", "author": "qa"}
            with patch("app.services.extractor._call_openai_structured", new=_slow_llm):
                resp = await asyncio.gather(
                    *[c.post("/v1/documents/ingest", json=body) for _ in range(5)]
                )
    finally:
        app.dependency_overrides.clear()

    codes = sorted(r.status_code for r in resp)
    assert codes == [200, 200, 200, 200, 201]
    assert calls == 1
    assert len({r.json()["document_id"] for r in resp}) == 1


async def test_nul_bytes_are_stripped(client: AsyncClient, db_session: AsyncSession) -> None:
    """PostgreSQL cannot store \\x00, so it is removed instead of causing a 500."""
    resp = await client.post(
        "/v1/documents/ingest",
        json={"title": "bad\x00title", "raw_content": "before\x00after", "author": "qa"},
    )
    assert resp.status_code == 201
    doc = await db_session.scalar(select(Document).where(Document.title == "badtitle"))
    assert doc is not None and doc.raw_content == "beforeafter"

    only_nul = await client.post(
        "/v1/documents/ingest", json={"title": "x", "raw_content": "\x00\x00", "author": "qa"}
    )
    assert only_nul.status_code == 422


async def test_removed_dependency_is_deleted(client: AsyncClient, db_session: AsyncSession) -> None:
    """A later document saying 'svc-a no longer calls svc-b' removes that edge."""
    await client.post("/v1/orgs/bootstrap", json=SERVICES)
    edge = ExtractedDependency(upstream_service="svc-a", downstream_service="svc-b")

    with patch(
        "app.services.extractor._call_openai_structured",
        new=AsyncMock(return_value=_extraction(dependencies=[edge])),
    ):
        await client.post(
            "/v1/documents/ingest",
            json={"title": "v1", "raw_content": "svc-a calls svc-b", "author": "qa"},
        )
    assert len((await db_session.scalars(select(ServiceDependency))).all()) == 1

    with patch(
        "app.services.extractor._call_openai_structured",
        new=AsyncMock(return_value=_extraction(removed_dependencies=[edge])),
    ):
        await client.post(
            "/v1/documents/ingest",
            json={"title": "v2", "raw_content": "svc-a no longer calls svc-b", "author": "qa"},
        )
    db_session.expire_all()
    assert (await db_session.scalars(select(ServiceDependency))).all() == []


async def test_cursor_without_timezone_is_400(client: AsyncClient) -> None:
    """A hand-made cursor with a naive or out-of-range timestamp is a clean 400."""
    for created_at in ["2026-01-01T00:00:00", "9999-12-31T00:00:00"]:
        raw = json.dumps({"created_at": created_at, "id": "00000000-0000-0000-0000-000000000000"})
        cursor = base64.urlsafe_b64encode(raw.encode()).decode()
        resp = await client.get("/v1/documents", params={"cursor": cursor})
        assert resp.status_code == 400


async def test_hybrid_search_excludes_source_document(client: AsyncClient) -> None:
    """The document passed as similar_to_doc_id never appears in its own results."""
    ids = []
    for i, head in enumerate([(1.0, 0.0), (0.9, 0.1)]):
        vec = [*head, *([0.0] * (EMBEDDING_DIMENSIONS - 2))]
        with (
            patch(
                "app.services.extractor._call_openai_structured",
                new=AsyncMock(return_value=_extraction()),
            ),
            patch("app.services.ingestion.generate_embedding", new=AsyncMock(return_value=vec)),
        ):
            r = await client.post(
                "/v1/documents/ingest",
                json={"title": f"kafka doc {i}", "raw_content": f"kafka lag {i}", "author": "qa"},
            )
        ids.append(r.json()["document_id"])

    resp = await client.get("/v1/search", params={"q": "kafka", "similar_to_doc_id": ids[0]})
    result_ids = [r["id"] for r in resp.json()["results"]]
    assert ids[0] not in result_ids
    assert ids[1] in result_ids
