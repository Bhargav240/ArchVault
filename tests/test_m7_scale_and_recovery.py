import asyncio
import time
from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import AsyncMock, patch

from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import get_settings
from app.database import get_db
from app.main import app
from app.models import Document, Service, ServiceDependency, ServiceDocLink, Team
from app.routers.reads import CONTEXT_DOCUMENT_LIMIT
from app.schemas import ExtractedServiceLink, LLMExtractionResult
from app.services.extractor import FALLBACK_SUMMARY_PREFIX
from scripts.retry_failed_extractions import retry_failed_extractions

ORG = {
    "teams": [{"name": "Core", "slack_channel": "#core", "lead_email": "core@x.dev"}],
    "services": [{"name": "svc-a", "team_name": "Core", "tier": "P0", "repo_url": "https://x/a"}],
}


async def test_slow_llm_does_not_exhaust_db_pool(db_session: AsyncSession) -> None:
    """A pool of 2 connections (1 s wait) serves 8 uploads while each LLM call takes 0.6 s."""
    engine = create_async_engine(
        get_settings().test_database_url, pool_size=2, max_overflow=0, pool_timeout=1
    )
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def _session() -> AsyncGenerator[AsyncSession, None]:
        async with factory() as session:
            yield session

    async def _slow_llm(**_: Any) -> LLMExtractionResult:
        await asyncio.sleep(0.6)
        return LLMExtractionResult(doc_type="RFC", ai_summary="s")

    app.dependency_overrides[get_db] = _session
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
            with patch("app.services.extractor._call_openai_structured", new=_slow_llm):
                resp = await asyncio.gather(
                    *[
                        c.post(
                            "/v1/documents/ingest",
                            json={"title": f"t{i}", "raw_content": f"doc {i}", "author": "qa"},
                        )
                        for i in range(8)
                    ]
                )
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()
    assert sorted(r.status_code for r in resp) == [201] * 8


async def test_lists_return_summaries_and_context_is_capped(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    """Feed items carry no full text; service context returns the latest 50 docs plus a count."""
    await client.post("/v1/orgs/bootstrap", json=ORG)
    service = (await db_session.scalars(select(Service))).one()
    docs = [
        Document(
            content_hash=f"{i:064d}",
            title=f"doc {i}",
            doc_type="RFC",
            raw_content="x" * 1000,
            ai_summary="",
            extracted_metadata={},
            author="qa",
        )
        for i in range(60)
    ]
    db_session.add_all(docs)
    await db_session.flush()
    db_session.add_all(
        [
            ServiceDocLink(service_id=service.id, document_id=d.id, relation_type="OWNED")
            for d in docs
        ]
    )
    await db_session.commit()

    feed = (await client.get("/v1/documents")).json()["items"]
    assert feed and all("raw_content" not in item for item in feed)

    ctx = (await client.get(f"/v1/services/{service.id}/context")).json()
    assert ctx["document_count"] == 60
    assert len(ctx["documents"]) == CONTEXT_DOCUMENT_LIMIT
    assert all("raw_content" not in d for d in ctx["documents"])

    detail = (await client.get(f"/v1/documents/{docs[0].id}")).json()
    assert detail["raw_content"] == "x" * 1000


async def test_blast_radius_stays_fast_on_a_dense_graph(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    """30 services that all call each other: counting paths would be 30^5; this stays bounded."""
    team = Team(name="Mesh", slack_channel="#mesh", lead_email="m@x.dev")
    db_session.add(team)
    await db_session.flush()
    services = [
        Service(name=f"m{i}", team_id=team.id, tier="P1", repo_url="https://x") for i in range(30)
    ]
    db_session.add_all(services)
    source = Document(
        content_hash="f" * 64,
        title="mesh",
        doc_type="RFC",
        raw_content="mesh",
        ai_summary="",
        extracted_metadata={},
        author="qa",
    )
    db_session.add(source)
    await db_session.flush()
    db_session.add_all(
        [
            ServiceDependency(
                upstream_service_id=a.id, downstream_service_id=b.id, source_doc_id=source.id
            )
            for a in services
            for b in services
            if a.id != b.id
        ]
    )
    await db_session.commit()

    started = time.perf_counter()
    resp = await client.get(f"/v1/services/{services[0].id}/blast-radius")
    elapsed = time.perf_counter() - started

    impacted = resp.json()["impacted_services"]
    assert len(impacted) == 29
    assert {item["depth"] for item in impacted} == {1}
    assert elapsed < 2


async def test_llm_gets_only_the_start_of_long_documents(client: AsyncClient) -> None:
    """Very long documents are cut before the LLM call so they do not time out."""
    llm = AsyncMock(return_value=LLMExtractionResult(doc_type="RFC", ai_summary="s"))
    limit = get_settings().llm_max_input_chars
    with patch("app.services.extractor._call_openai_structured", new=llm):
        resp = await client.post(
            "/v1/documents/ingest",
            json={"title": "long", "raw_content": "a" * (limit + 5000), "author": "qa"},
        )
    assert resp.status_code == 201
    assert llm.await_args is not None
    assert len(llm.await_args.kwargs["raw_content"]) == limit


async def test_failed_extractions_can_be_retried(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    """Documents saved during an LLM outage get classified and linked by the retry script."""
    await client.post("/v1/orgs/bootstrap", json=ORG)
    with patch(
        "app.services.extractor._call_openai_structured",
        new=AsyncMock(side_effect=RuntimeError("429 rate limited")),
    ):
        saved = (
            await client.post(
                "/v1/documents/ingest",
                json={"title": "Outage", "raw_content": "svc-a was down", "author": "qa"},
            )
        ).json()
    assert saved["doc_type"] == "UNCLASSIFIED"
    assert saved["ai_summary"].startswith(FALLBACK_SUMMARY_PREFIX)

    still_down = AsyncMock(side_effect=RuntimeError("429 rate limited"))
    with patch("app.services.extractor._call_openai_structured", new=still_down):
        assert await retry_failed_extractions(db_session) == (0, 1)

    working = AsyncMock(
        return_value=LLMExtractionResult(
            doc_type="POSTMORTEM",
            ai_summary="svc-a outage",
            service_links=[ExtractedServiceLink(service_name="svc-a", relation_type="IMPACTED")],
        )
    )
    with patch("app.services.extractor._call_openai_structured", new=working):
        assert await retry_failed_extractions(db_session) == (1, 0)
        assert await retry_failed_extractions(db_session) == (0, 0)

    detail = (await client.get(f"/v1/documents/{saved['document_id']}")).json()
    assert detail["doc_type"] == "POSTMORTEM"
    assert [s["service_name"] for s in detail["linked_services"]] == ["svc-a"]


async def test_search_ranks_title_matches_first_and_still_finds_deep_matches(
    db_session: AsyncSession, client: AsyncClient
) -> None:
    """Ranking favours the title and document start; words deep in the text still match."""
    filler = "lorem ipsum " * 400
    db_session.add_all(
        [
            Document(
                content_hash="1" * 64,
                title="Notes",
                doc_type="RFC",
                raw_content=filler + "kafka kafka kafka kafka",
                ai_summary="",
                extracted_metadata={},
                author="qa",
            ),
            Document(
                content_hash="2" * 64,
                title="Kafka consumer lag",
                doc_type="POSTMORTEM",
                raw_content="Consumers fell behind.",
                ai_summary="",
                extracted_metadata={},
                author="qa",
            ),
        ]
    )
    await db_session.commit()

    titles = [
        r["title"]
        for r in (await client.get("/v1/search", params={"q": "kafka"})).json()["results"]
    ]
    assert titles == ["Kafka consumer lag", "Notes"]
