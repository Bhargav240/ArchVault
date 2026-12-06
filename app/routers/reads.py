import base64
import json
from datetime import datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import and_, distinct, func, literal, or_, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.database import get_db
from app.models import (
    DecisionConflict,
    Document,
    Service,
    ServiceDependency,
    ServiceDocLink,
    Team,
)
from app.schemas import (
    BlastRadiusItem,
    BlastRadiusResponse,
    ConflictOut,
    ConflictStatus,
    DocType,
    DocumentDetailOut,
    DocumentListResponse,
    DocumentOut,
    DocumentSummaryOut,
    HotspotItem,
    HotspotResponse,
    LinkedServiceOut,
    SearchResponse,
    SearchResultItem,
    ServiceContextOut,
    ServiceOut,
    ServiceTier,
    SimilarDocumentItem,
    SimilarDocumentsResponse,
    TeamOut,
    TeamSummaryOut,
)

router = APIRouter(prefix="/v1", tags=["reads"])

CONTEXT_DOCUMENT_LIMIT = 50

# Columns for document lists: everything except the full text and the embedding.
DOCUMENT_SUMMARY_COLUMNS = (
    Document.id,
    Document.content_hash,
    Document.title,
    Document.doc_type,
    Document.ai_summary,
    Document.extracted_metadata,
    Document.author,
    Document.created_at,
)
DbSession = Annotated[AsyncSession, Depends(get_db)]


async def _set_vector_search_breadth(db: AsyncSession) -> None:
    """Set hnsw.ef_search for this transaction (pgvector's default of 40 returns 40 rows max)."""
    await db.execute(
        text("SELECT set_config('hnsw.ef_search', :value, true)"),
        {"value": str(get_settings().hnsw_ef_search)},
    )


def _encode_cursor(created_at: datetime, doc_id: UUID) -> str:
    """Encode keyset pagination cursor as URL-safe base64 JSON."""
    payload = json.dumps({"created_at": created_at.isoformat(), "id": str(doc_id)})
    return base64.urlsafe_b64encode(payload.encode("utf-8")).decode("ascii")


def _decode_cursor(cursor: str) -> tuple[datetime, UUID]:
    """Decode keyset pagination cursor or raise 400 Bad Request."""
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8")
        data = json.loads(raw)
        created_at = datetime.fromisoformat(data["created_at"])
        if created_at.tzinfo is None:
            raise ValueError("cursor timestamp must include a timezone")
        return created_at, UUID(data["id"])
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid pagination cursor",
        ) from exc


@router.get("/teams", response_model=list[TeamSummaryOut])
async def list_teams(db: DbSession) -> list[TeamSummaryOut]:
    """List all teams with aggregated service_count and open_conflict_count."""
    stmt = (
        select(
            Team.id,
            Team.name,
            Team.slack_channel,
            Team.lead_email,
            func.count(distinct(Service.id)).label("service_count"),
            func.count(distinct(DecisionConflict.id)).label("open_conflict_count"),
        )
        .outerjoin(Service, Service.team_id == Team.id)
        .outerjoin(
            DecisionConflict,
            and_(
                DecisionConflict.service_id == Service.id,
                DecisionConflict.status == "OPEN",
            ),
        )
        .group_by(Team.id)
        .order_by(Team.name)
    )
    rows = (await db.execute(stmt)).all()
    return [
        TeamSummaryOut(
            id=row.id,
            name=row.name,
            slack_channel=row.slack_channel,
            lead_email=row.lead_email,
            service_count=int(row.service_count),
            open_conflict_count=int(row.open_conflict_count),
        )
        for row in rows
    ]


@router.get("/services", response_model=list[ServiceOut])
async def list_services(
    db: DbSession,
    team_id: UUID | None = None,
    tier: ServiceTier | None = None,
) -> list[ServiceOut]:
    """List services, optionally filtered by team_id and/or tier."""
    stmt = select(Service)
    if team_id is not None:
        stmt = stmt.where(Service.team_id == team_id)
    if tier is not None:
        stmt = stmt.where(Service.tier == tier)
    stmt = stmt.order_by(Service.name)
    services = (await db.execute(stmt)).scalars().all()
    return [ServiceOut.model_validate(svc) for svc in services]


@router.get("/services/{service_id}/context", response_model=ServiceContextOut)
async def get_service_context(service_id: UUID, db: DbSession) -> ServiceContextOut:
    """Return service metadata, owning team, linked documents, and open conflicts."""
    row = (
        await db.execute(
            select(Service, Team)
            .join(Team, Service.team_id == Team.id)
            .where(Service.id == service_id)
        )
    ).first()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Service not found")
    service_obj, team_obj = row

    document_count = await db.scalar(
        select(func.count()).where(ServiceDocLink.service_id == service_id)
    )
    docs = (
        await db.execute(
            select(*DOCUMENT_SUMMARY_COLUMNS)
            .join(ServiceDocLink, ServiceDocLink.document_id == Document.id)
            .where(ServiceDocLink.service_id == service_id)
            .order_by(Document.created_at.desc(), Document.id.desc())
            .limit(CONTEXT_DOCUMENT_LIMIT)
        )
    ).all()

    conflicts = (
        (
            await db.execute(
                select(DecisionConflict)
                .where(
                    DecisionConflict.service_id == service_id,
                    DecisionConflict.status == "OPEN",
                )
                .order_by(DecisionConflict.created_at.desc())
            )
        )
        .scalars()
        .all()
    )

    return ServiceContextOut(
        service=ServiceOut.model_validate(service_obj),
        team=TeamOut.model_validate(team_obj),
        document_count=document_count or 0,
        documents=[DocumentSummaryOut.model_validate(doc) for doc in docs],
        open_conflicts=[ConflictOut.model_validate(c) for c in conflicts],
    )


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(
    db: DbSession,
    cursor: str | None = None,
    limit: int = Query(default=20, ge=1, le=100),
    doc_type: DocType | None = None,
    author: str | None = None,
    tag: str | None = None,
) -> DocumentListResponse:
    """Return a cursor-paginated feed of documents with optional metadata filters."""
    stmt = select(*DOCUMENT_SUMMARY_COLUMNS)
    if doc_type is not None:
        stmt = stmt.where(Document.doc_type == doc_type)
    if author is not None:
        stmt = stmt.where(Document.author == author)
    if tag is not None:
        stmt = stmt.where(Document.extracted_metadata.op("@>")({"tags": [tag]}))

    if cursor is not None:
        cursor_created_at, cursor_id = _decode_cursor(cursor)
        stmt = stmt.where(
            or_(
                Document.created_at < cursor_created_at,
                and_(
                    Document.created_at == cursor_created_at,
                    Document.id < cursor_id,
                ),
            )
        )

    stmt = stmt.order_by(Document.created_at.desc(), Document.id.desc()).limit(limit + 1)
    rows = list((await db.execute(stmt)).all())

    has_more = len(rows) > limit
    page_items = rows[:limit]
    next_cursor = (
        _encode_cursor(page_items[-1].created_at, page_items[-1].id)
        if has_more and page_items
        else None
    )

    return DocumentListResponse(
        items=[DocumentSummaryOut.model_validate(doc) for doc in page_items],
        next_cursor=next_cursor,
    )


@router.get("/documents/{doc_id}", response_model=DocumentDetailOut)
async def get_document_detail(doc_id: UUID, db: DbSession) -> DocumentDetailOut:
    """Return a single document along with its linked services."""
    doc = await db.scalar(select(Document).where(Document.id == doc_id))
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    linked_rows = (
        await db.execute(
            select(
                Service.id,
                Service.name,
                Service.tier,
                ServiceDocLink.relation_type,
            )
            .join(ServiceDocLink, ServiceDocLink.service_id == Service.id)
            .where(ServiceDocLink.document_id == doc_id)
            .order_by(Service.name)
        )
    ).all()

    base = DocumentOut.model_validate(doc)
    return DocumentDetailOut(
        **base.model_dump(),
        linked_services=[
            LinkedServiceOut(
                service_id=row.id,
                service_name=row.name,
                tier=row.tier,
                relation_type=row.relation_type,
            )
            for row in linked_rows
        ],
    )


@router.get("/documents/{doc_id}/similar", response_model=SimilarDocumentsResponse)
async def get_similar_documents(
    doc_id: UUID,
    db: DbSession,
    limit: int = Query(default=5, ge=1, le=50),
) -> SimilarDocumentsResponse:
    """Return the nearest documents by embedding (pgvector cosine distance, HNSW index)."""
    source_doc = (
        await db.execute(select(Document.id, Document.embedding).where(Document.id == doc_id))
    ).one_or_none()
    if source_doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    if source_doc.embedding is None:
        return SimilarDocumentsResponse(source_document_id=doc_id, similar_documents=[])

    # pgvector cosine distance (<=>). Ordering by the distance alone lets the HNSW index serve it.
    await _set_vector_search_breadth(db)
    distance = Document.embedding.cosine_distance(source_doc.embedding)
    stmt = (
        select(
            Document.id,
            Document.title,
            Document.doc_type,
            Document.ai_summary,
            Document.author,
            Document.created_at,
            (1 - distance).label("similarity"),
        )
        .where(Document.id != doc_id, Document.embedding.is_not(None))
        .order_by(distance)
        .limit(limit)
    )
    rows = (await db.execute(stmt)).all()
    return SimilarDocumentsResponse(
        source_document_id=doc_id,
        similar_documents=[
            SimilarDocumentItem(
                id=row.id,
                title=row.title,
                doc_type=row.doc_type,
                ai_summary=row.ai_summary,
                author=row.author,
                created_at=row.created_at,
                similarity=float(row.similarity),
            )
            for row in rows
        ],
    )


@router.get("/search", response_model=SearchResponse)
async def search_documents(
    db: DbSession,
    q: str = Query(min_length=1, max_length=500),
    similar_to_doc_id: UUID | None = None,
    limit: int = Query(default=20, ge=1, le=100),
) -> SearchResponse:
    """Full-text search ranked by ts_rank, with optional RRF hybrid semantic fusion."""
    q_clean = q.strip()
    if not q_clean:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Search query must not be blank",
        )

    if similar_to_doc_id is not None:
        await _set_vector_search_breadth(db)
        hybrid_stmt = text("""
            WITH fts_hits AS (
                SELECT
                    d.id,
                    ROW_NUMBER() OVER (
                        ORDER BY ts_rank(
                            d.rank_vector,
                            websearch_to_tsquery('english', :q)
                        ) DESC,
                        d.created_at DESC
                    ) AS fts_pos
                FROM documents d
                WHERE d.search_vector @@ websearch_to_tsquery('english', :q)
                  AND d.id <> :similar_to_doc_id
                ORDER BY fts_pos
                LIMIT 100
            ),
            vec_hits AS (
                -- Nearest 100 by pgvector cosine distance (HNSW index), then ranked.
                SELECT id, ROW_NUMBER() OVER (ORDER BY dist) AS vec_pos
                FROM (
                    SELECT
                        d.id,
                        d.embedding <=> (
                            SELECT embedding FROM documents WHERE id = :similar_to_doc_id
                        ) AS dist
                    FROM documents d
                    WHERE d.id <> :similar_to_doc_id
                      AND d.embedding IS NOT NULL
                    ORDER BY dist
                    LIMIT 100
                ) AS nearest
                WHERE dist IS NOT NULL
            ),
            fused AS (
                SELECT
                    COALESCE(f.id, v.id) AS doc_id,
                    (
                        COALESCE(1.0 / (60.0 + f.fts_pos), 0.0)
                        + COALESCE(1.0 / (60.0 + v.vec_pos), 0.0)
                    ) AS rrf_score
                FROM fts_hits f
                FULL OUTER JOIN vec_hits v ON f.id = v.id
            )
            SELECT
                d.id,
                d.title,
                d.doc_type,
                d.ai_summary,
                d.author,
                d.created_at,
                fused.rrf_score AS rank
            FROM fused
            JOIN documents d ON d.id = fused.doc_id
            ORDER BY fused.rrf_score DESC, d.created_at DESC
            LIMIT :limit
        """)
        hybrid_rows = (
            await db.execute(
                hybrid_stmt,
                {
                    "q": q_clean,
                    "similar_to_doc_id": similar_to_doc_id,
                    "limit": limit,
                },
            )
        ).all()
        return SearchResponse(
            query=q_clean,
            results=[
                SearchResultItem(
                    id=row.id,
                    title=row.title,
                    doc_type=row.doc_type,
                    ai_summary=row.ai_summary,
                    author=row.author,
                    created_at=row.created_at,
                    rank=float(row.rank),
                )
                for row in hybrid_rows
            ],
        )

    ts_vector = Document.search_vector
    ts_query = func.websearch_to_tsquery("english", q_clean)
    rank_expr = func.ts_rank(Document.rank_vector, ts_query).label("rank")

    stmt = (
        select(
            Document.id,
            Document.title,
            Document.doc_type,
            Document.ai_summary,
            Document.author,
            Document.created_at,
            rank_expr,
        )
        .where(ts_vector.op("@@")(ts_query))
        .order_by(rank_expr.desc(), Document.created_at.desc())
        .limit(limit)
    )
    rows = (await db.execute(stmt)).all()
    return SearchResponse(
        query=q_clean,
        results=[
            SearchResultItem(
                id=row.id,
                title=row.title,
                doc_type=row.doc_type,
                ai_summary=row.ai_summary,
                author=row.author,
                created_at=row.created_at,
                rank=float(row.rank),
            )
            for row in rows
        ],
    )


@router.get("/services/{service_id}/blast-radius", response_model=BlastRadiusResponse)
async def get_service_blast_radius(service_id: UUID, db: DbSession) -> BlastRadiusResponse:
    """Find services impacted if this one fails: its callers, their callers, ... up to depth 5.

    An edge upstream -> downstream means "upstream calls downstream", so we walk the edges
    backwards from the root service.
    """
    exists = await db.scalar(select(Service.id).where(Service.id == service_id))
    if exists is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Service not found")

    # Breadth-first walk over (service, depth) pairs. UNION drops repeated pairs, so the
    # work is at most services x 5 rows however many paths the graph has; the depth limit
    # also stops cycles.
    base_case = (
        select(
            ServiceDependency.upstream_service_id.label("service_id"),
            literal(1).label("depth"),
        )
        .where(ServiceDependency.downstream_service_id == service_id)
        .cte(name="blast_tree", recursive=True)
    )
    recursive_step = (
        select(
            ServiceDependency.upstream_service_id,
            (base_case.c.depth + 1).label("depth"),
        )
        .join(ServiceDependency, ServiceDependency.downstream_service_id == base_case.c.service_id)
        .where(base_case.c.depth < 5)
    )
    cte = base_case.union(recursive_step)
    min_depth = func.min(cte.c.depth).label("depth")
    stmt = (
        select(
            Service.id.label("service_id"),
            Service.name,
            Service.tier,
            min_depth,
        )
        .join(cte, cte.c.service_id == Service.id)
        .where(Service.id != service_id)
        .group_by(Service.id, Service.name, Service.tier)
        .order_by(min_depth.asc(), Service.name.asc())
    )

    rows = (await db.execute(stmt)).all()
    return BlastRadiusResponse(
        root_service_id=service_id,
        impacted_services=[
            BlastRadiusItem(
                service_id=row.service_id,
                name=row.name,
                tier=row.tier,
                depth=int(row.depth),
            )
            for row in rows
        ],
    )


@router.get("/services/{service_id}/conflicts", response_model=list[ConflictOut])
async def get_service_conflicts(
    service_id: UUID,
    db: DbSession,
    status_filter: Annotated[ConflictStatus | None, Query(alias="status")] = None,
) -> list[ConflictOut]:
    """List architectural decision conflicts for a service, optionally filtered by status."""
    exists = await db.scalar(select(Service.id).where(Service.id == service_id))
    if exists is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Service not found")

    stmt = select(DecisionConflict).where(DecisionConflict.service_id == service_id)
    if status_filter is not None:
        stmt = stmt.where(DecisionConflict.status == status_filter)
    stmt = stmt.order_by(DecisionConflict.created_at.desc())

    conflicts = (await db.execute(stmt)).scalars().all()
    return [ConflictOut.model_validate(c) for c in conflicts]


@router.get("/analytics/hotspots", response_model=HotspotResponse)
async def get_analytics_hotspots(db: DbSession) -> HotspotResponse:
    """Rank services by post-mortem and conflict counts using PostgreSQL DENSE_RANK()."""
    pm_subq = (
        select(
            ServiceDocLink.service_id.label("service_id"),
            func.count(distinct(Document.id)).label("pm_count"),
        )
        .join(
            Document,
            and_(
                Document.id == ServiceDocLink.document_id,
                Document.doc_type == "POSTMORTEM",
            ),
        )
        .group_by(ServiceDocLink.service_id)
        .subquery()
    )

    conflict_subq = (
        select(
            DecisionConflict.service_id.label("service_id"),
            func.count(distinct(DecisionConflict.id)).label("conflict_count"),
        )
        .group_by(DecisionConflict.service_id)
        .subquery()
    )

    pm_count_expr = func.coalesce(pm_subq.c.pm_count, 0)
    conflict_count_expr = func.coalesce(conflict_subq.c.conflict_count, 0)
    total_score_expr = (pm_count_expr + conflict_count_expr).label("total_score")
    rank_expr = func.dense_rank().over(order_by=total_score_expr.desc()).label("rank")

    stmt = (
        select(
            Service.id.label("service_id"),
            Service.name.label("service_name"),
            Service.tier,
            pm_count_expr.label("postmortem_count"),
            conflict_count_expr.label("conflict_count"),
            total_score_expr,
            rank_expr,
        )
        .outerjoin(pm_subq, pm_subq.c.service_id == Service.id)
        .outerjoin(conflict_subq, conflict_subq.c.service_id == Service.id)
        .order_by(rank_expr.asc(), Service.name.asc())
    )

    rows = (await db.execute(stmt)).all()
    return HotspotResponse(
        items=[
            HotspotItem(
                service_id=row.service_id,
                service_name=row.service_name,
                tier=row.tier,
                postmortem_count=int(row.postmortem_count),
                conflict_count=int(row.conflict_count),
                total_score=int(row.total_score),
                rank=int(row.rank),
            )
            for row in rows
        ]
    )
