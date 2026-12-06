import asyncio
import hashlib
from dataclasses import dataclass, field
from uuid import UUID

from fastapi import HTTPException, status
from sqlalchemy import delete, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import (
    DecisionConflict,
    Document,
    Service,
    ServiceDependency,
    ServiceDocLink,
    Team,
)
from app.schemas import (
    DocumentIngestRequest,
    DocumentIngestResponse,
    LLMExtractionResult,
    OrgBootstrapRequest,
    OrgBootstrapResponse,
    ServiceOut,
    TeamOut,
)
from app.services.extractor import extract_document_metadata, generate_embedding


async def bootstrap_organization(
    db: AsyncSession,
    payload: OrgBootstrapRequest,
) -> OrgBootstrapResponse:
    """Idempotently create teams and services in PostgreSQL."""
    # One bootstrap at a time: two parallel calls could otherwise both try to insert the
    # same team name and hit the unique constraint (500). Released on commit/rollback.
    await db.execute(text("SELECT pg_advisory_xact_lock(hashtext('archvault:bootstrap'))"))
    team_names = [t.name for t in payload.teams]
    existing_teams_result = await db.execute(select(Team).where(Team.name.in_(team_names)))
    teams_by_name: dict[str, Team] = {t.name: t for t in existing_teams_result.scalars().all()}

    teams_created = 0
    for team_in in payload.teams:
        if team_in.name not in teams_by_name:
            team = Team(
                name=team_in.name,
                slack_channel=team_in.slack_channel,
                lead_email=team_in.lead_email,
            )
            db.add(team)
            teams_by_name[team_in.name] = team
            teams_created += 1

    await db.flush()

    # Load all teams needed by services (including pre-existing teams not in payload.teams)
    needed_team_names = {s.team_name for s in payload.services} - set(teams_by_name.keys())
    if needed_team_names:
        extra_teams_result = await db.execute(select(Team).where(Team.name.in_(needed_team_names)))
        for team in extra_teams_result.scalars().all():
            teams_by_name[team.name] = team

    service_names = [s.name for s in payload.services]
    existing_services_result = await db.execute(
        select(Service).where(Service.name.in_(service_names))
    )
    services_by_name: dict[str, Service] = {
        s.name: s for s in existing_services_result.scalars().all()
    }

    services_created = 0
    for svc_in in payload.services:
        team_obj = teams_by_name.get(svc_in.team_name)
        if team_obj is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unknown team_name '{svc_in.team_name}' for service '{svc_in.name}'",
            )
        if svc_in.name not in services_by_name:
            service = Service(
                name=svc_in.name,
                team_id=team_obj.id,
                tier=svc_in.tier,
                repo_url=svc_in.repo_url,
            )
            db.add(service)
            services_by_name[svc_in.name] = service
            services_created += 1

    await db.commit()

    unique_team_names = list(dict.fromkeys(t.name for t in payload.teams))
    unique_service_names = list(dict.fromkeys(s.name for s in payload.services))
    all_teams = [TeamOut.model_validate(teams_by_name[name]) for name in unique_team_names]
    all_services = [
        ServiceOut.model_validate(services_by_name[name]) for name in unique_service_names
    ]

    return OrgBootstrapResponse(
        teams_created=teams_created,
        teams_total=len(all_teams),
        services_created=services_created,
        services_total=len(all_services),
        teams=all_teams,
        services=all_services,
    )


@dataclass
class _HashLock:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    users: int = 0


# Uploads of the same content inside this process wait for each other, so the LLM is called
# once. The PostgreSQL advisory lock below covers several processes.
_hash_locks: dict[str, _HashLock] = {}


async def ingest_document(
    db: AsyncSession,
    payload: DocumentIngestRequest,
) -> tuple[DocumentIngestResponse, bool]:
    """Ingest a document with SHA-256 deduplication and write-time LLM extraction.

    Returns a tuple of (response, deduplicated).
    """
    content_hash = hashlib.sha256(payload.raw_content.encode("utf-8")).hexdigest()

    entry = _hash_locks.setdefault(content_hash, _HashLock())
    entry.users += 1
    try:
        async with entry.lock:
            return await _ingest_once(db, payload, content_hash)
    finally:
        entry.users -= 1
        if entry.users == 0:
            _hash_locks.pop(content_hash, None)


async def _ingest_once(
    db: AsyncSession,
    payload: DocumentIngestRequest,
    content_hash: str,
) -> tuple[DocumentIngestResponse, bool]:
    duplicate = await _existing_document_response(db, content_hash)
    if duplicate is not None:
        return duplicate, True

    service_ids, existing_decisions = await load_extraction_context(db)
    existing_decision_ids = {UUID(d["id"]) for d in existing_decisions}

    # Give the connection back to the pool while the LLM works (it can take seconds);
    # holding it would let a few slow uploads block every other request.
    await db.rollback()

    extraction, embedding = await asyncio.gather(
        extract_document_metadata(
            title=payload.title,
            raw_content=payload.raw_content,
            known_services=sorted(service_ids),
            existing_decisions=existing_decisions,
        ),
        generate_embedding(text=f"{payload.title}\n\n{payload.raw_content}"),
    )

    # Another process may have saved the same content meanwhile: lock the hash and re-check.
    await db.execute(
        text("SELECT pg_advisory_xact_lock(hashtextextended(:h, 0))"), {"h": content_hash}
    )
    duplicate = await _existing_document_response(db, content_hash)
    if duplicate is not None:
        return duplicate, True

    document = Document(
        content_hash=content_hash,
        title=payload.title,
        doc_type=extraction.doc_type,
        raw_content=payload.raw_content,
        ai_summary=extraction.ai_summary,
        extracted_metadata={
            "tags": extraction.tags,
            "key_decisions": extraction.key_decisions,
            "affected_components": extraction.affected_components,
        },
        embedding=embedding,
        author=payload.author,
    )
    db.add(document)
    await db.flush()

    linked_services, dependencies_created, conflicts_created = await apply_extraction(
        db, document.id, extraction, service_ids, existing_decision_ids
    )

    await db.commit()

    return (
        DocumentIngestResponse(
            document_id=document.id,
            content_hash=document.content_hash,
            title=document.title,
            doc_type=document.doc_type,
            ai_summary=document.ai_summary,
            deduplicated=False,
            linked_services=linked_services,
            dependencies_created=dependencies_created,
            conflicts_created=conflicts_created,
        ),
        False,
    )


async def _existing_document_response(
    db: AsyncSession, content_hash: str
) -> DocumentIngestResponse | None:
    """Return the dedup response if a document with this content hash already exists."""
    existing = (
        await db.execute(
            select(
                Document.id,
                Document.content_hash,
                Document.title,
                Document.doc_type,
                Document.ai_summary,
            ).where(Document.content_hash == content_hash)
        )
    ).one_or_none()
    if existing is None:
        return None
    linked_names = (
        await db.scalars(
            select(Service.name)
            .join(ServiceDocLink, ServiceDocLink.service_id == Service.id)
            .where(ServiceDocLink.document_id == existing.id)
            .order_by(Service.name)
        )
    ).all()
    return DocumentIngestResponse(
        document_id=existing.id,
        content_hash=existing.content_hash,
        title=existing.title,
        doc_type=existing.doc_type,
        ai_summary=existing.ai_summary,
        deduplicated=True,
        linked_services=list(linked_names),
        dependencies_created=0,
        conflicts_created=0,
    )


async def apply_extraction(
    db: AsyncSession,
    document_id: UUID,
    extraction: LLMExtractionResult,
    service_ids: dict[str, UUID],
    existing_decision_ids: set[UUID],
) -> tuple[list[str], int, int]:
    """Save the links, dependency changes and conflicts from an extraction.

    Names the LLM made up are ignored. Returns (linked services, edges added, conflicts added).
    """
    seen_service_ids: set[UUID] = set()
    linked_services: list[str] = []
    for link in extraction.service_links:
        service_id = service_ids.get(link.service_name)
        if service_id is not None and service_id not in seen_service_ids:
            seen_service_ids.add(service_id)
            linked_services.append(link.service_name)
            db.add(
                ServiceDocLink(
                    service_id=service_id,
                    document_id=document_id,
                    relation_type=link.relation_type,
                )
            )

    dependencies_created = 0
    seen_edges: set[tuple[UUID, UUID]] = set()
    for dep in extraction.dependencies:
        upstream_id = service_ids.get(dep.upstream_service)
        downstream_id = service_ids.get(dep.downstream_service)
        if upstream_id is None or downstream_id is None or upstream_id == downstream_id:
            continue
        edge = (upstream_id, downstream_id)
        if edge in seen_edges:
            continue
        seen_edges.add(edge)
        stmt = (
            pg_insert(ServiceDependency)
            .values(
                upstream_service_id=upstream_id,
                downstream_service_id=downstream_id,
                source_doc_id=document_id,
            )
            .on_conflict_do_nothing(constraint="uq_service_dependency_pair")
            .returning(ServiceDependency.id)
        )
        inserted_id = await db.scalar(stmt)
        if inserted_id is not None:
            dependencies_created += 1

    for dep in extraction.removed_dependencies:
        upstream_id = service_ids.get(dep.upstream_service)
        downstream_id = service_ids.get(dep.downstream_service)
        if upstream_id is None or downstream_id is None:
            continue
        await db.execute(
            delete(ServiceDependency).where(
                ServiceDependency.upstream_service_id == upstream_id,
                ServiceDependency.downstream_service_id == downstream_id,
            )
        )

    conflicts_created = 0
    seen_conflicts: set[tuple[UUID, UUID]] = set()
    for conflict in extraction.conflicts:
        service_id = service_ids.get(conflict.service_name)
        if (
            service_id is not None
            and conflict.conflicting_doc_id in existing_decision_ids
            and (service_id, conflict.conflicting_doc_id) not in seen_conflicts
        ):
            seen_conflicts.add((service_id, conflict.conflicting_doc_id))
            db.add(
                DecisionConflict(
                    service_id=service_id,
                    new_doc_id=document_id,
                    conflicting_doc_id=conflict.conflicting_doc_id,
                    conflict_summary=conflict.conflict_summary,
                    status="OPEN",
                )
            )
            conflicts_created += 1

    return linked_services, dependencies_created, conflicts_created


async def load_extraction_context(
    db: AsyncSession, exclude_doc_id: UUID | None = None
) -> tuple[dict[str, UUID], list[dict[str, str]]]:
    """Known services (name -> id) and the 50 latest DECISION documents, for the LLM prompt."""
    service_ids = {
        row.name: row.id for row in (await db.execute(select(Service.id, Service.name))).all()
    }
    decisions_stmt = (
        select(Document.id, Document.title, Document.ai_summary)
        .where(Document.doc_type == "DECISION")
        .order_by(Document.created_at.desc())
        .limit(50)
    )
    if exclude_doc_id is not None:
        decisions_stmt = decisions_stmt.where(Document.id != exclude_doc_id)
    decisions = [
        {"id": str(row.id), "title": row.title, "ai_summary": row.ai_summary}
        for row in (await db.execute(decisions_stmt)).all()
    ]
    return service_ids, decisions
