from unittest.mock import AsyncMock, patch
from uuid import UUID

from httpx import AsyncClient

from app.schemas import (
    ExtractedConflict,
    ExtractedDependency,
    ExtractedServiceLink,
    LLMExtractionResult,
)


async def _bootstrap_sample_org(client: AsyncClient) -> dict[str, object]:
    payload = {
        "teams": [
            {
                "name": "Payments",
                "slack_channel": "#team-payments",
                "lead_email": "payments-lead@archvault.dev",
            },
            {
                "name": "Platform",
                "slack_channel": "#team-platform",
                "lead_email": "platform-lead@archvault.dev",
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
                "name": "ledger-service",
                "team_name": "Payments",
                "tier": "P0",
                "repo_url": "https://github.com/org/ledger-service",
            },
            {
                "name": "auth-gateway",
                "team_name": "Platform",
                "tier": "P0",
                "repo_url": "https://github.com/org/auth-gateway",
            },
        ],
    }
    response = await client.post("/v1/orgs/bootstrap", json=payload)
    assert response.status_code == 200
    data: dict[str, object] = response.json()
    return data


async def test_bootstrap_teams_and_services_idempotent(client: AsyncClient) -> None:
    """Bootstrapping teams and services creates rows once and is idempotent on retry."""
    first = await _bootstrap_sample_org(client)
    assert first["teams_created"] == 2
    assert first["teams_total"] == 2
    assert first["services_created"] == 3
    assert first["services_total"] == 3

    second = await _bootstrap_sample_org(client)
    assert second["teams_created"] == 0
    assert second["teams_total"] == 2
    assert second["services_created"] == 0
    assert second["services_total"] == 3


async def test_ingest_rfc_creates_links_and_dependencies(client: AsyncClient) -> None:
    """Ingesting an RFC returns 201, links services, and creates dependency edges."""
    await _bootstrap_sample_org(client)

    mock_extraction = LLMExtractionResult(
        doc_type="RFC",
        ai_summary="checkout-api will call ledger-service synchronously for settlement.",
        tags=["payments", "architecture"],
        key_decisions=["Use gRPC between checkout-api and ledger-service"],
        affected_components=["checkout-api", "ledger-service"],
        service_links=[
            ExtractedServiceLink(service_name="checkout-api", relation_type="OWNED"),
            ExtractedServiceLink(service_name="ledger-service", relation_type="IMPACTED"),
        ],
        dependencies=[
            ExtractedDependency(
                upstream_service="checkout-api",
                downstream_service="ledger-service",
            )
        ],
        conflicts=[],
    )

    with patch(
        "app.services.extractor._call_openai_structured",
        new=AsyncMock(return_value=mock_extraction),
    ) as mock_llm:
        response = await client.post(
            "/v1/documents/ingest",
            json={
                "title": "RFC-001: Synchronous Ledger Settlement",
                "raw_content": "checkout-api must call ledger-service over gRPC.",
                "author": "alice@archvault.dev",
            },
        )

    assert response.status_code == 201
    body = response.json()
    assert body["doc_type"] == "RFC"
    assert body["deduplicated"] is False
    assert set(body["linked_services"]) == {"checkout-api", "ledger-service"}
    assert body["dependencies_created"] == 1
    assert body["conflicts_created"] == 0
    assert len(body["content_hash"]) == 64
    mock_llm.assert_awaited_once()


async def test_reingest_identical_content_deduplicates_without_llm(client: AsyncClient) -> None:
    """Re-ingesting identical raw_content returns 200 with deduplicated=True and skips LLM."""
    await _bootstrap_sample_org(client)

    mock_extraction = LLMExtractionResult(
        doc_type="RUNBOOK",
        ai_summary="Restart auth-gateway pods on 5xx spikes.",
        tags=["runbook", "auth"],
        key_decisions=[],
        affected_components=["auth-gateway"],
        service_links=[
            ExtractedServiceLink(service_name="auth-gateway", relation_type="OWNED"),
        ],
        dependencies=[],
        conflicts=[],
    )

    payload = {
        "title": "Runbook: Auth Gateway 5xx",
        "raw_content": "If auth-gateway returns 503, inspect Redis pool exhaustion.",
        "author": "bob@archvault.dev",
    }

    with patch(
        "app.services.extractor._call_openai_structured",
        new=AsyncMock(return_value=mock_extraction),
    ) as mock_llm:
        first_resp = await client.post("/v1/documents/ingest", json=payload)
        second_resp = await client.post("/v1/documents/ingest", json=payload)

    assert first_resp.status_code == 201
    assert first_resp.json()["deduplicated"] is False

    assert second_resp.status_code == 200
    second_body = second_resp.json()
    assert second_body["deduplicated"] is True
    assert second_body["document_id"] == first_resp.json()["document_id"]
    assert second_body["content_hash"] == first_resp.json()["content_hash"]
    mock_llm.assert_awaited_once()


async def test_ingest_conflicting_decision_creates_conflict_row(client: AsyncClient) -> None:
    """Ingesting a conflicting DECISION document persists a decision_conflicts record."""
    await _bootstrap_sample_org(client)

    initial_decision = LLMExtractionResult(
        doc_type="DECISION",
        ai_summary="All auth-gateway tokens use RS256 asymmetric signing.",
        tags=["security", "jwt"],
        key_decisions=["Use RS256 for JWT signing"],
        affected_components=["auth-gateway"],
        service_links=[
            ExtractedServiceLink(service_name="auth-gateway", relation_type="OWNED"),
        ],
        dependencies=[],
        conflicts=[],
    )

    with patch(
        "app.services.extractor._call_openai_structured",
        new=AsyncMock(return_value=initial_decision),
    ):
        first_resp = await client.post(
            "/v1/documents/ingest",
            json={
                "title": "ADR-010: JWT Signing with RS256",
                "raw_content": "auth-gateway shall sign all JWTs using RS256.",
                "author": "sec@archvault.dev",
            },
        )
    assert first_resp.status_code == 201
    first_doc_id = UUID(first_resp.json()["document_id"])

    conflicting_decision = LLMExtractionResult(
        doc_type="DECISION",
        ai_summary="Switch auth-gateway tokens to HS256 symmetric signing.",
        tags=["security", "jwt"],
        key_decisions=["Use HS256 for JWT signing"],
        affected_components=["auth-gateway"],
        service_links=[
            ExtractedServiceLink(service_name="auth-gateway", relation_type="OWNED"),
        ],
        dependencies=[],
        conflicts=[
            ExtractedConflict(
                service_name="auth-gateway",
                conflicting_doc_id=first_doc_id,
                conflict_summary="Contradicts ADR-010 which mandates RS256 asymmetric signing.",
            )
        ],
    )

    with patch(
        "app.services.extractor._call_openai_structured",
        new=AsyncMock(return_value=conflicting_decision),
    ):
        second_resp = await client.post(
            "/v1/documents/ingest",
            json={
                "title": "ADR-015: Switch JWT to HS256",
                "raw_content": "auth-gateway will now use HS256 shared secret signing.",
                "author": "dev@archvault.dev",
            },
        )

    assert second_resp.status_code == 201
    assert second_resp.json()["conflicts_created"] == 1


async def test_ingest_llm_timeout_falls_back_to_unclassified(client: AsyncClient) -> None:
    """When the LLM call times out, ingestion succeeds with doc_type=UNCLASSIFIED."""
    await _bootstrap_sample_org(client)

    with patch(
        "app.services.extractor._call_openai_structured",
        new=AsyncMock(side_effect=TimeoutError("OpenAI request timed out")),
    ):
        response = await client.post(
            "/v1/documents/ingest",
            json={
                "title": "Postmortem: Cache Stampede",
                "raw_content": "Redis cluster experienced a stampede during deploy.",
                "author": "oncall@archvault.dev",
            },
        )

    assert response.status_code == 201
    body = response.json()
    assert body["doc_type"] == "UNCLASSIFIED"
    assert body["deduplicated"] is False
    assert body["dependencies_created"] == 0
    assert body["conflicts_created"] == 0
