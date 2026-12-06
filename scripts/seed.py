import asyncio
import hashlib
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import async_session_factory, engine
from app.models import (
    DecisionConflict,
    Document,
    Service,
    ServiceDependency,
    ServiceDocLink,
    Team,
)
from app.schema_upgrade import prepare_database
from app.schemas import OrgBootstrapRequest, ServiceInput, TeamInput
from app.services.ingestion import bootstrap_organization

TEAMS: list[TeamInput] = [
    TeamInput(
        name="Payments",
        slack_channel="#team-payments",
        lead_email="payments-lead@archvault.dev",
    ),
    TeamInput(
        name="Platform",
        slack_channel="#team-platform",
        lead_email="platform-lead@archvault.dev",
    ),
    TeamInput(
        name="Identity",
        slack_channel="#team-identity",
        lead_email="identity-lead@archvault.dev",
    ),
    TeamInput(
        name="Data",
        slack_channel="#team-data",
        lead_email="data-lead@archvault.dev",
    ),
]

SERVICES: list[ServiceInput] = [
    ServiceInput(
        name="checkout-api",
        team_name="Payments",
        tier="P0",
        repo_url="https://github.com/org/checkout-api",
    ),
    ServiceInput(
        name="ledger-service",
        team_name="Payments",
        tier="P0",
        repo_url="https://github.com/org/ledger-service",
    ),
    ServiceInput(
        name="billing-worker",
        team_name="Payments",
        tier="P1",
        repo_url="https://github.com/org/billing-worker",
    ),
    ServiceInput(
        name="api-gateway",
        team_name="Platform",
        tier="P0",
        repo_url="https://github.com/org/api-gateway",
    ),
    ServiceInput(
        name="rate-limiter",
        team_name="Platform",
        tier="P1",
        repo_url="https://github.com/org/rate-limiter",
    ),
    ServiceInput(
        name="notification-hub",
        team_name="Platform",
        tier="P2",
        repo_url="https://github.com/org/notification-hub",
    ),
    ServiceInput(
        name="auth-service",
        team_name="Identity",
        tier="P0",
        repo_url="https://github.com/org/auth-service",
    ),
    ServiceInput(
        name="session-store",
        team_name="Identity",
        tier="P1",
        repo_url="https://github.com/org/session-store",
    ),
    ServiceInput(
        name="event-ingestor",
        team_name="Data",
        tier="P1",
        repo_url="https://github.com/org/event-ingestor",
    ),
    ServiceInput(
        name="analytics-warehouse",
        team_name="Data",
        tier="P2",
        repo_url="https://github.com/org/analytics-warehouse",
    ),
]

DEPENDENCIES: list[tuple[str, str]] = [
    ("api-gateway", "auth-service"),
    ("api-gateway", "rate-limiter"),
    ("api-gateway", "checkout-api"),
    ("auth-service", "session-store"),
    ("checkout-api", "ledger-service"),
    ("checkout-api", "billing-worker"),
    ("billing-worker", "notification-hub"),
    ("checkout-api", "event-ingestor"),
    ("event-ingestor", "analytics-warehouse"),
]


def _build_seed_documents() -> list[dict[str, Any]]:
    """Generate 30 realistic engineering documents across RFCs, post-mortems, runbooks, ADRs."""
    docs: list[dict[str, Any]] = []
    authors = [
        "alice@archvault.dev",
        "bob@archvault.dev",
        "carol@archvault.dev",
        "dave@archvault.dev",
        "eve@archvault.dev",
    ]
    service_names = [s.name for s in SERVICES]

    for i in range(1, 11):
        svc = service_names[(i - 1) % len(service_names)]
        docs.append(
            {
                "title": f"RFC-{i:03d}: {svc} Architecture & Scaling Proposal",
                "doc_type": "RFC",
                "raw_content": (
                    f"Proposal to scale {svc} using horizontal partitioning, "
                    f"connection pooling, and circuit breaking for P0 reliability (doc #{i})."
                ),
                "ai_summary": f"Scaling and resilience design proposal for {svc}.",
                "tags": ["architecture", "scaling", svc],
                "service": svc,
                "relation": "OWNED",
                "author": authors[i % len(authors)],
            }
        )

    for i in range(1, 9):
        svc = service_names[(i - 1) % 5]
        docs.append(
            {
                "title": f"Postmortem-{i:03d}: {svc} Latency & Error Spike",
                "doc_type": "POSTMORTEM",
                "raw_content": (
                    f"Incident report for {svc}: elevated p99 latency caused by "
                    f"database lock contention and retry storms during peak "
                    f"traffic (incident #{i})."
                ),
                "ai_summary": f"Root cause analysis of {svc} latency spike and remediation.",
                "tags": ["incident", "postmortem", svc],
                "service": svc,
                "relation": "IMPACTED",
                "author": authors[i % len(authors)],
            }
        )

    for i in range(1, 7):
        svc = service_names[(i + 3) % len(service_names)]
        docs.append(
            {
                "title": f"Runbook-{i:03d}: {svc} On-Call Recovery Playbook",
                "doc_type": "RUNBOOK",
                "raw_content": (
                    f"Operational runbook for {svc}: check health metrics, drain queues, "
                    f"and fail over read replicas safely (runbook #{i})."
                ),
                "ai_summary": f"Step-by-step on-call recovery procedures for {svc}.",
                "tags": ["runbook", "oncall", svc],
                "service": svc,
                "relation": "OWNED",
                "author": authors[i % len(authors)],
            }
        )

    for i in range(1, 7):
        svc = service_names[(i - 1) % 3]
        docs.append(
            {
                "title": f"ADR-{i:03d}: {svc} Protocol & Storage Decision",
                "doc_type": "DECISION",
                "raw_content": (
                    f"Architectural decision record for {svc}: standardizing serialization, "
                    f"schema evolution, and transactional guarantees (ADR #{i})."
                ),
                "ai_summary": f"Formal architectural decision governing {svc}.",
                "tags": ["decision", "adr", svc],
                "service": svc,
                "relation": "OWNED",
                "author": authors[i % len(authors)],
            }
        )

    return docs


async def seed_database(session: AsyncSession) -> None:
    """Idempotently seed 4 teams, 10 services, dependencies, 30 documents, and conflicts."""
    await bootstrap_organization(
        session,
        OrgBootstrapRequest(teams=TEAMS, services=SERVICES),
    )

    services_result = await session.execute(select(Service))
    services_by_name = {s.name: s for s in services_result.scalars().all()}

    seed_docs = _build_seed_documents()
    base_time = datetime(2026, 1, 1, 9, 0, 0, tzinfo=UTC)
    created_docs: list[Document] = []

    for idx, spec in enumerate(seed_docs):
        content_hash = hashlib.sha256(spec["raw_content"].encode("utf-8")).hexdigest()
        existing = await session.scalar(
            select(Document).where(Document.content_hash == content_hash)
        )
        if existing is not None:
            created_docs.append(existing)
            continue

        doc = Document(
            content_hash=content_hash,
            title=spec["title"],
            doc_type=spec["doc_type"],
            raw_content=spec["raw_content"],
            ai_summary=spec["ai_summary"],
            extracted_metadata={
                "tags": spec["tags"],
                "key_decisions": [spec["ai_summary"]],
                "affected_components": [spec["service"]],
            },
            author=spec["author"],
            created_at=base_time + timedelta(hours=idx),
        )
        session.add(doc)
        await session.flush()

        svc = services_by_name[spec["service"]]
        session.add(
            ServiceDocLink(
                service_id=svc.id,
                document_id=doc.id,
                relation_type=spec["relation"],
            )
        )
        created_docs.append(doc)

    # Seed dependency edges using the first RFC document as source_doc_id
    source_doc_id = created_docs[0].id
    for upstream_name, downstream_name in DEPENDENCIES:
        up = services_by_name[upstream_name]
        down = services_by_name[downstream_name]
        await session.execute(
            pg_insert(ServiceDependency)
            .values(
                upstream_service_id=up.id,
                downstream_service_id=down.id,
                source_doc_id=source_doc_id,
            )
            .on_conflict_do_nothing(constraint="uq_service_dependency_pair")
        )

    # Seed 2 realistic decision conflicts if none exist yet
    existing_conflict = await session.scalar(select(DecisionConflict.id).limit(1))
    decision_docs = [d for d in created_docs if d.doc_type == "DECISION"]
    if existing_conflict is None and len(decision_docs) >= 4:
        session.add(
            DecisionConflict(
                service_id=services_by_name["checkout-api"].id,
                new_doc_id=decision_docs[3].id,
                conflicting_doc_id=decision_docs[0].id,
                conflict_summary="Conflicting serialization protocol choice for checkout-api.",
                status="OPEN",
            )
        )
        session.add(
            DecisionConflict(
                service_id=services_by_name["ledger-service"].id,
                new_doc_id=decision_docs[4].id,
                conflicting_doc_id=decision_docs[1].id,
                conflict_summary="Resolved storage isolation level discrepancy.",
                status="RESOLVED",
            )
        )

    await session.commit()

    team_count = len((await session.execute(select(Team))).scalars().all())
    svc_count = len((await session.execute(select(Service))).scalars().all())
    doc_count = len((await session.execute(select(Document))).scalars().all())
    print(f"Seeded {team_count} teams, {svc_count} services, and {doc_count} documents.")


async def main() -> None:
    """Create tables if missing and run the idempotent seed."""
    async with engine.begin() as conn:
        await prepare_database(conn)

    async with async_session_factory() as session:
        await seed_database(session)

    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
