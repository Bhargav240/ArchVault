from unittest.mock import AsyncMock, patch

from httpx import AsyncClient

from app.models import EMBEDDING_DIMENSIONS
from app.schemas import ExtractedServiceLink, LLMExtractionResult
from scripts.eval_extraction import GOLDEN_CASES, evaluate_predictions


async def test_health_check_verifies_database(client: AsyncClient) -> None:
    """GET /health checks PostgreSQL connectivity and GET / serves dashboard."""
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "database": "connected"}

    ui_resp = await client.get("/")
    assert ui_resp.status_code == 200
    assert "ArchVault" in ui_resp.text


def _vec(*head: float) -> list[float]:
    """A test embedding of the stored size: the given values, then zeros."""
    return [*head, *([0.0] * (EMBEDDING_DIMENSIONS - len(head)))]


async def test_hybrid_search_and_similar_documents(client: AsyncClient) -> None:
    """Cosine similarity and RRF hybrid search rank semantically close docs."""
    await client.post(
        "/v1/orgs/bootstrap",
        json={
            "teams": [
                {
                    "name": "Core",
                    "slack_channel": "#core",
                    "lead_email": "core@archvault.dev",
                }
            ],
            "services": [
                {
                    "name": "auth-service",
                    "team_name": "Core",
                    "tier": "P0",
                    "repo_url": "https://github.com/org/auth-service",
                }
            ],
        },
    )

    docs = [
        (
            "RFC: Token Rotation",
            "auth-service rotates signing keys every 24h.",
            _vec(1.0, 0.0, 0.0),
        ),
        (
            "ADR: Session Expiry",
            "auth-service expires refresh tokens after 7 days.",
            _vec(0.9, 0.1, 0.0),
        ),
        (
            "Runbook: Database Backup",
            "Nightly pg_dump snapshots to encrypted bucket.",
            _vec(0.0, 0.0, 1.0),
        ),
    ]

    doc_ids: list[str] = []
    for title, content, vec in docs:
        extraction = LLMExtractionResult(
            doc_type="RFC",
            ai_summary=content,
            tags=["auth"],
            key_decisions=[],
            affected_components=["auth-service"],
            service_links=[
                ExtractedServiceLink(service_name="auth-service", relation_type="OWNED")
            ],
            dependencies=[],
            conflicts=[],
        )
        with (
            patch(
                "app.services.extractor._call_openai_structured",
                new=AsyncMock(return_value=extraction),
            ),
            patch(
                "app.services.extractor._call_openai_embedding",
                new=AsyncMock(return_value=vec),
            ),
        ):
            resp = await client.post(
                "/v1/documents/ingest",
                json={"title": title, "raw_content": content, "author": "sec@archvault.dev"},
            )
            assert resp.status_code == 201
            doc_ids.append(resp.json()["document_id"])

    sim_resp = await client.get(f"/v1/documents/{doc_ids[0]}/similar")
    assert sim_resp.status_code == 200
    similar = sim_resp.json()["similar_documents"]
    assert len(similar) == 2
    assert similar[0]["id"] == doc_ids[1]
    assert similar[0]["similarity"] > similar[1]["similarity"]

    hybrid_resp = await client.get(
        "/v1/search",
        params={"q": "signing keys", "similar_to_doc_id": doc_ids[0]},
    )
    assert hybrid_resp.status_code == 200
    results = hybrid_resp.json()["results"]
    assert len(results) >= 2
    assert results[0]["rank"] >= results[1]["rank"]


async def test_sql_injection_and_blank_input_safety(client: AsyncClient) -> None:
    """SQL injection strings and blank inputs are safely parameterized or rejected."""
    sqli_payload = "'; DROP TABLE documents; --"
    search_resp = await client.get("/v1/search", params={"q": sqli_payload})
    assert search_resp.status_code == 200
    assert search_resp.json()["results"] == []

    tag_resp = await client.get("/v1/documents", params={"tag": sqli_payload})
    assert tag_resp.status_code == 200
    assert tag_resp.json()["items"] == []

    blank_search = await client.get("/v1/search", params={"q": "   "})
    assert blank_search.status_code == 422

    blank_ingest = await client.post(
        "/v1/documents/ingest",
        json={"title": "   ", "raw_content": "valid", "author": "a@b.dev"},
    )
    assert blank_ingest.status_code == 422


def test_extraction_eval_metrics() -> None:
    """Golden extraction evaluation computes accuracy and F1 cleanly."""
    metrics = evaluate_predictions(GOLDEN_CASES, [c.expected for c in GOLDEN_CASES])
    assert metrics.doc_type_accuracy == 1.0
    assert metrics.service_link_f1 == 1.0
    assert metrics.dependency_f1 == 1.0


async def test_edge_cases_oversized_invalid_cursor_and_404s(client: AsyncClient) -> None:
    """Oversized payloads, invalid cursors, and unknown UUIDs return clean 4xx errors."""
    oversized = await client.post(
        "/v1/documents/ingest",
        json={
            "title": "Too Large",
            "raw_content": "x" * 200_001,
            "author": "dev@archvault.dev",
        },
    )
    assert oversized.status_code == 422

    bad_cursor = await client.get("/v1/documents", params={"cursor": "not-valid-base64"})
    assert bad_cursor.status_code == 400

    missing_uuid = "00000000-0000-0000-0000-000000000000"
    assert (await client.get(f"/v1/documents/{missing_uuid}")).status_code == 404
    assert (await client.get(f"/v1/documents/{missing_uuid}/similar")).status_code == 404
    assert (await client.get(f"/v1/services/{missing_uuid}/context")).status_code == 404
    assert (await client.get(f"/v1/services/{missing_uuid}/blast-radius")).status_code == 404
    assert (await client.get(f"/v1/services/{missing_uuid}/conflicts")).status_code == 404
