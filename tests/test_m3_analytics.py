from unittest.mock import AsyncMock, patch
from uuid import UUID

from httpx import AsyncClient
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import DecisionConflict
from app.schemas import (
    ExtractedConflict,
    ExtractedDependency,
    ExtractedServiceLink,
    LLMExtractionResult,
)


async def _bootstrap_chain_services(client: AsyncClient) -> dict[str, str]:
    resp = await client.post(
        "/v1/orgs/bootstrap",
        json={
            "teams": [
                {
                    "name": "GraphTeam",
                    "slack_channel": "#graph",
                    "lead_email": "graph@archvault.dev",
                }
            ],
            "services": [
                {
                    "name": "svc-a",
                    "team_name": "GraphTeam",
                    "tier": "P0",
                    "repo_url": "https://github.com/org/svc-a",
                },
                {
                    "name": "svc-b",
                    "team_name": "GraphTeam",
                    "tier": "P0",
                    "repo_url": "https://github.com/org/svc-b",
                },
                {
                    "name": "svc-c",
                    "team_name": "GraphTeam",
                    "tier": "P1",
                    "repo_url": "https://github.com/org/svc-c",
                },
                {
                    "name": "svc-d",
                    "team_name": "GraphTeam",
                    "tier": "P2",
                    "repo_url": "https://github.com/org/svc-d",
                },
            ],
        },
    )
    assert resp.status_code == 200
    return {s["name"]: s["id"] for s in resp.json()["services"]}


async def test_blast_radius_4_level_chain_and_cycle_safety(client: AsyncClient) -> None:
    """Blast-radius traverses A->B->C->D with depths 1,2,3 and handles cycles safely."""
    services = await _bootstrap_chain_services(client)

    # Create A -> B -> C -> D plus cycle D -> A and C -> B
    chain_extraction = LLMExtractionResult(
        doc_type="RFC",
        ai_summary="Service call chain A -> B -> C -> D with cycle back to A.",
        tags=["topology"],
        key_decisions=[],
        affected_components=["svc-a", "svc-b", "svc-c", "svc-d"],
        service_links=[
            ExtractedServiceLink(service_name="svc-a", relation_type="OWNED"),
        ],
        dependencies=[
            ExtractedDependency(upstream_service="svc-a", downstream_service="svc-b"),
            ExtractedDependency(upstream_service="svc-b", downstream_service="svc-c"),
            ExtractedDependency(upstream_service="svc-c", downstream_service="svc-d"),
            ExtractedDependency(upstream_service="svc-d", downstream_service="svc-a"),
            ExtractedDependency(upstream_service="svc-c", downstream_service="svc-b"),
        ],
        conflicts=[],
    )

    with patch(
        "app.services.extractor._call_openai_structured",
        new=AsyncMock(return_value=chain_extraction),
    ):
        ingest_resp = await client.post(
            "/v1/documents/ingest",
            json={
                "title": "RFC: Service Topology",
                "raw_content": "svc-a calls svc-b calls svc-c calls svc-d",
                "author": "arch@archvault.dev",
            },
        )
    assert ingest_resp.status_code == 201
    assert ingest_resp.json()["dependencies_created"] == 5

    blast_resp = await client.get(f"/v1/services/{services['svc-a']}/blast-radius")
    assert blast_resp.status_code == 200
    body = blast_resp.json()
    assert body["root_service_id"] == services["svc-a"]
    depths_by_name = {item["name"]: item["depth"] for item in body["impacted_services"]}
    # Impact flows to callers: svc-d calls svc-a, svc-c calls svc-d, svc-b calls svc-c.
    # The cycle back to svc-a (and the extra svc-c -> svc-b edge) must not loop forever.
    assert depths_by_name == {"svc-d": 1, "svc-c": 2, "svc-b": 3}

    leaf_resp = await client.get(f"/v1/services/{services['svc-b']}/blast-radius")
    leaf_depths = {item["name"]: item["depth"] for item in leaf_resp.json()["impacted_services"]}
    assert leaf_depths == {"svc-a": 1, "svc-c": 1, "svc-d": 2}


async def test_service_conflicts_status_filtering(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    """GET /v1/services/{id}/conflicts filters by OPEN and RESOLVED status."""
    services = await _bootstrap_chain_services(client)

    base_decision = LLMExtractionResult(
        doc_type="DECISION",
        ai_summary="Use PostgreSQL for svc-a.",
        tags=["db"],
        key_decisions=["Postgres"],
        affected_components=["svc-a"],
        service_links=[ExtractedServiceLink(service_name="svc-a", relation_type="OWNED")],
        dependencies=[],
        conflicts=[],
    )
    with patch(
        "app.services.extractor._call_openai_structured",
        new=AsyncMock(return_value=base_decision),
    ):
        r1 = await client.post(
            "/v1/documents/ingest",
            json={"title": "ADR-1", "raw_content": "svc-a uses Postgres", "author": "a@dev"},
        )
    doc1_id = UUID(r1.json()["document_id"])

    for idx, content in enumerate(["svc-a uses MySQL", "svc-a uses DynamoDB"], start=2):
        conflict_res = LLMExtractionResult(
            doc_type="DECISION",
            ai_summary=f"Conflict {idx}",
            tags=["db"],
            key_decisions=[content],
            affected_components=["svc-a"],
            service_links=[ExtractedServiceLink(service_name="svc-a", relation_type="OWNED")],
            dependencies=[],
            conflicts=[
                ExtractedConflict(
                    service_name="svc-a",
                    conflicting_doc_id=doc1_id,
                    conflict_summary=f"Conflicts with ADR-1 ({idx})",
                )
            ],
        )
        with patch(
            "app.services.extractor._call_openai_structured",
            new=AsyncMock(return_value=conflict_res),
        ):
            r = await client.post(
                "/v1/documents/ingest",
                json={"title": f"ADR-{idx}", "raw_content": content, "author": "b@dev"},
            )
            assert r.status_code == 201

    all_resp = await client.get(f"/v1/services/{services['svc-a']}/conflicts")
    assert all_resp.status_code == 200
    all_conflicts = all_resp.json()
    assert len(all_conflicts) == 2

    # Mark one conflict RESOLVED directly in DB to verify filtering
    first_conflict_id = UUID(all_conflicts[0]["id"])
    await db_session.execute(
        update(DecisionConflict)
        .where(DecisionConflict.id == first_conflict_id)
        .values(status="RESOLVED")
    )
    await db_session.commit()

    open_resp = await client.get(
        f"/v1/services/{services['svc-a']}/conflicts",
        params={"status": "OPEN"},
    )
    assert open_resp.status_code == 200
    assert len(open_resp.json()) == 1
    assert open_resp.json()[0]["status"] == "OPEN"

    resolved_resp = await client.get(
        f"/v1/services/{services['svc-a']}/conflicts",
        params={"status": "RESOLVED"},
    )
    assert resolved_resp.status_code == 200
    assert len(resolved_resp.json()) == 1
    assert resolved_resp.json()[0]["status"] == "RESOLVED"


async def test_analytics_hotspots_dense_rank(client: AsyncClient) -> None:
    """GET /v1/analytics/hotspots ranks services with DENSE_RANK() over postmortems + conflicts."""
    await _bootstrap_chain_services(client)

    # Give svc-a 2 postmortems (score=2, rank=1)
    for i in range(2):
        pm = LLMExtractionResult(
            doc_type="POSTMORTEM",
            ai_summary=f"Incident {i} on svc-a",
            tags=["incident"],
            key_decisions=[],
            affected_components=["svc-a"],
            service_links=[ExtractedServiceLink(service_name="svc-a", relation_type="IMPACTED")],
            dependencies=[],
            conflicts=[],
        )
        with patch(
            "app.services.extractor._call_openai_structured",
            new=AsyncMock(return_value=pm),
        ):
            r = await client.post(
                "/v1/documents/ingest",
                json={
                    "title": f"PM-A-{i}",
                    "raw_content": f"Incident {i} details for svc-a",
                    "author": "oncall@dev",
                },
            )
            assert r.status_code == 201

    # Give svc-b and svc-c 1 postmortem each (tie: score=1, rank=2), svc-d has 0 (score=0, rank=3)
    for svc_name in ("svc-b", "svc-c"):
        pm = LLMExtractionResult(
            doc_type="POSTMORTEM",
            ai_summary=f"Incident on {svc_name}",
            tags=["incident"],
            key_decisions=[],
            affected_components=[svc_name],
            service_links=[ExtractedServiceLink(service_name=svc_name, relation_type="IMPACTED")],
            dependencies=[],
            conflicts=[],
        )
        with patch(
            "app.services.extractor._call_openai_structured",
            new=AsyncMock(return_value=pm),
        ):
            r = await client.post(
                "/v1/documents/ingest",
                json={
                    "title": f"PM-{svc_name}",
                    "raw_content": f"Incident details for {svc_name}",
                    "author": "oncall@dev",
                },
            )
            assert r.status_code == 201

    resp = await client.get("/v1/analytics/hotspots")
    assert resp.status_code == 200
    items = resp.json()["items"]
    by_name = {item["service_name"]: item for item in items}

    assert by_name["svc-a"]["total_score"] == 2
    assert by_name["svc-a"]["rank"] == 1
    assert by_name["svc-b"]["total_score"] == 1
    assert by_name["svc-b"]["rank"] == 2
    assert by_name["svc-c"]["total_score"] == 1
    assert by_name["svc-c"]["rank"] == 2
    assert by_name["svc-d"]["total_score"] == 0
    assert by_name["svc-d"]["rank"] == 3
