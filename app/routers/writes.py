from typing import Annotated

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.schemas import (
    DocumentIngestRequest,
    DocumentIngestResponse,
    OrgBootstrapRequest,
    OrgBootstrapResponse,
)
from app.services.ingestion import bootstrap_organization, ingest_document

router = APIRouter(prefix="/v1", tags=["writes"])
DbSession = Annotated[AsyncSession, Depends(get_db)]


@router.post(
    "/orgs/bootstrap",
    response_model=OrgBootstrapResponse,
    status_code=status.HTTP_200_OK,
)
async def bootstrap_orgs_endpoint(
    payload: OrgBootstrapRequest,
    db: DbSession,
) -> OrgBootstrapResponse:
    """Idempotently bulk-create teams and services."""
    return await bootstrap_organization(db, payload)


@router.post(
    "/documents/ingest",
    response_model=DocumentIngestResponse,
    status_code=status.HTTP_201_CREATED,
)
async def ingest_document_endpoint(
    payload: DocumentIngestRequest,
    response: Response,
    db: DbSession,
) -> DocumentIngestResponse:
    """Ingest a document with SHA-256 deduplication and write-time LLM extraction."""
    result, deduplicated = await ingest_document(db, payload)
    response.status_code = status.HTTP_200_OK if deduplicated else status.HTTP_201_CREATED
    return result
