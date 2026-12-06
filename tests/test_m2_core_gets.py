from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch
from uuid import UUID

from httpx import AsyncClient
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Document
from app.schemas import ExtractedConflict, ExtractedServiceLink, LLMExtractionResult


async def _seed_m2_data(client: AsyncClient, db_session: AsyncSession) -> dict[str, object]:
    bootstrap_resp = await client.post(
        "/v1/orgs/bootstrap",
        json={
            "teams": [
                {
                    "name": "Payments",
                    "slack_channel": "#payments",
                    "lead_email": "pay@archvault.dev",
                },
                {
                    "name": "Core",
                    "slack_channel": "#core",
                    "lead_email": "core@archvault.dev",
                },
            ],
            "services": [
                {
                    "name": "checkout-api",
                    "team_name": "Payments",
                    "tier": "P0",
                    "repo_url": "https://github.com/org/checkout-api",
                },
                {
                    "name": "billing-worker",
                    "team_name": "Payments",
                    "tier": "P1",
                    "repo_url": "https://github.com/org/billing-worker",
                },
                {
                    "name": "auth-gateway",
                    "team_name": "Core",
                    "tier": "P0",
                    "repo_url": "https://github.com/org/auth-gateway",
                },
            ],
        },
    )
    assert bootstrap_resp.status_code == 200
    boot = bootstrap_resp.json()
    teams_by_name = {t["name"]: t["id"] for t in boot["teams"]}
    services_by_name = {s["name"]: s["id"] for s in boot["services"]}

    docs_spec = [
        (
            "ADR-001: Use RS256 for JWT",
            "auth-gateway signs JWT tokens with RS256.",
            "alice@archvault.dev",
            LLMExtractionResult(
                doc_type="DECISION",
                ai_summary="Mandate RS256 for JWT signing.",
                tags=["security", "jwt"],
                key_decisions=["Use RS256"],
                affected_components=["auth-gateway"],
                service_links=[
                    ExtractedServiceLink(service_name="auth-gateway", relation_type="OWNED")
                ],
                dependencies=[],
                conflicts=[],
            ),
        ),
        (
            "RFC-002: Checkout Idempotency Keys",
            "checkout-api requires idempotency keys for payment retries and settlement.",
            "bob@archvault.dev",
            LLMExtractionResult(
                doc_type="RFC",
                ai_summary="Require idempotency keys in checkout-api.",
                tags=["payments", "reliability"],
                key_decisions=["24h idempotency TTL"],
                affected_components=["checkout-api"],
                service_links=[
                    ExtractedServiceLink(service_name="checkout-api", relation_type="OWNED")
                ],
                dependencies=[],
                conflicts=[],
            ),
        ),
        (
            "Postmortem: Payment Gateway Timeout",
            "checkout-api experienced elevated latency due to connection pool exhaustion.",
            "alice@archvault.dev",
            LLMExtractionResult(
                doc_type="POSTMORTEM",
                ai_summary="Connection pool exhaustion caused checkout-api timeouts.",
                tags=["payments", "incident"],
                key_decisions=[],
                affected_components=["checkout-api"],
                service_links=[
                    ExtractedServiceLink(service_name="checkout-api", relation_type="IMPACTED")
                ],
                dependencies=[],
                conflicts=[],
            ),
        ),
        (
            "Runbook: Billing Worker Dead Letter Queue",
            "How to replay failed invoices in billing-worker.",
            "carol@archvault.dev",
            LLMExtractionResult(
                doc_type="RUNBOOK",
                ai_summary="Steps to replay billing-worker DLQ messages.",
                tags=["billing", "runbook"],
                key_decisions=[],
                affected_components=["billing-worker"],
                service_links=[
                    ExtractedServiceLink(service_name="billing-worker", relation_type="OWNED")
                ],
                dependencies=[],
                conflicts=[],
            ),
        ),
    ]

    doc_ids: list[str] = []
    base_time = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    for idx, (title, raw_content, author, extraction) in enumerate(docs_spec):
        with patch(
            "app.services.extractor._call_openai_structured",
            new=AsyncMock(return_value=extraction),
        ):
            resp = await client.post(
                "/v1/documents/ingest",
                json={"title": title, "raw_content": raw_content, "author": author},
            )
        assert resp.status_code == 201
        doc_id = resp.json()["document_id"]
        doc_ids.append(doc_id)
        # Ensure deterministic distinct timestamps for pagination/ordering tests
        await db_session.execute(
            update(Document)
            .where(Document.id == UUID(doc_id))
            .values(created_at=base_time + timedelta(minutes=idx))
        )
    await db_session.commit()

    # Add a 5th doc conflicting with ADR-001 on auth-gateway
    conflict_extraction = LLMExtractionResult(
        doc_type="DECISION",
        ai_summary="Switch auth-gateway to HS256.",
        tags=["security", "jwt"],
        key_decisions=["Use HS256"],
        affected_components=["auth-gateway"],
        service_links=[
            ExtractedServiceLink(service_name="auth-gateway", relation_type="OWNED")
        ],
        dependencies=[],
        conflicts=[
            ExtractedConflict(
                service_name="auth-gateway",
                conflicting_doc_id=UUID(doc_ids[0]),
                conflict_summary="Contradicts ADR-001 RS256 decision.",
            )
        ],
    )
    with patch(
        "app.services.extractor._call_openai_structured",
        new=AsyncMock(return_value=conflict_extraction),
    ):
        resp5 = await client.post(
            "/v1/documents/ingest",
            json={
                "title": "ADR-005: HS256 Migration",
                "raw_content": "auth-gateway switches to HS256.",
                "author": "dave@archvault.dev",
            },
        )
    assert resp5.status_code == 201
    doc5_id = resp5.json()["document_id"]
    doc_ids.append(doc5_id)
    await db_session.execute(
        update(Document)
        .where(Document.id == UUID(doc5_id))
        .values(created_at=base_time + timedelta(minutes=4))
    )
    await db_session.commit()

    return {
        "teams": teams_by_name,
        "services": services_by_name,
        "doc_ids": doc_ids,
    }


async def test_list_teams_and_filter_services(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    """GET /v1/teams aggregates counts and GET /v1/services filters by team_id and tier."""
    seeded = await _seed_m2_data(client, db_session)
    teams = seeded["teams"]
    assert isinstance(teams, dict)

    teams_resp = await client.get("/v1/teams")
    assert teams_resp.status_code == 200
    teams_data = {t["name"]: t for t in teams_resp.json()}
    assert teams_data["Payments"]["service_count"] == 2
    assert teams_data["Payments"]["open_conflict_count"] == 0
    assert teams_data["Core"]["service_count"] == 1
    assert teams_data["Core"]["open_conflict_count"] == 1

    p0_resp = await client.get("/v1/services", params={"tier": "P0"})
    assert p0_resp.status_code == 200
    p0_names = {s["name"] for s in p0_resp.json()}
    assert p0_names == {"checkout-api", "auth-gateway"}

    pay_p1_resp = await client.get(
        "/v1/services",
        params={"team_id": teams["Payments"], "tier": "P1"},
    )
    assert pay_p1_resp.status_code == 200
    assert [s["name"] for s in pay_p1_resp.json()] == ["billing-worker"]


async def test_get_service_context(client: AsyncClient, db_session: AsyncSession) -> None:
    """GET /v1/services/{id}/context returns team, linked docs, and open conflicts."""
    seeded = await _seed_m2_data(client, db_session)
    services = seeded["services"]
    assert isinstance(services, dict)
    auth_id = services["auth-gateway"]

    resp = await client.get(f"/v1/services/{auth_id}/context")
    assert resp.status_code == 200
    body = resp.json()
    assert body["service"]["name"] == "auth-gateway"
    assert body["team"]["name"] == "Core"
    assert len(body["documents"]) == 2
    assert len(body["open_conflicts"]) == 1
    assert "RS256" in body["open_conflicts"][0]["conflict_summary"]


async def test_documents_cursor_pagination_and_jsonb_tag_filter(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    """GET /v1/documents paginates without gaps/overlap and filters by JSONB tag."""
    seeded = await _seed_m2_data(client, db_session)
    expected_ids = seeded["doc_ids"]
    assert isinstance(expected_ids, list)

    seen_ids: list[str] = []
    cursor: str | None = None
    while True:
        params: dict[str, str | int] = {"limit": 2}
        if cursor is not None:
            params["cursor"] = cursor
        page_resp = await client.get("/v1/documents", params=params)
        assert page_resp.status_code == 200
        page = page_resp.json()
        page_ids = [item["id"] for item in page["items"]]
        seen_ids.extend(page_ids)
        cursor = page["next_cursor"]
        if cursor is None:
            break

    assert len(seen_ids) == 5
    assert len(set(seen_ids)) == 5
    assert set(seen_ids) == set(expected_ids)

    # Filter by JSONB tag
    tag_resp = await client.get("/v1/documents", params={"tag": "payments"})
    assert tag_resp.status_code == 200
    tagged_titles = {item["title"] for item in tag_resp.json()["items"]}
    assert tagged_titles == {
        "RFC-002: Checkout Idempotency Keys",
        "Postmortem: Payment Gateway Timeout",
    }

    # Detail endpoint
    detail_resp = await client.get(f"/v1/documents/{expected_ids[1]}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["title"] == "RFC-002: Checkout Idempotency Keys"
    assert [s["service_name"] for s in detail["linked_services"]] == ["checkout-api"]


async def test_full_text_search_ranked_by_ts_rank(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    """GET /v1/search?q=... returns matching documents ordered by PostgreSQL ts_rank."""
    await _seed_m2_data(client, db_session)

    search_resp = await client.get("/v1/search", params={"q": "checkout payment"})
    assert search_resp.status_code == 200
    body = search_resp.json()
    assert body["query"] == "checkout payment"
    assert len(body["results"]) >= 2
    ranks = [item["rank"] for item in body["results"]]
    assert ranks == sorted(ranks, reverse=True)
    titles = {item["title"] for item in body["results"]}
    assert "RFC-002: Checkout Idempotency Keys" in titles
    assert "Postmortem: Payment Gateway Timeout" in titles
