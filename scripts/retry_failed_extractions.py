"""Run LLM extraction again for documents saved while the LLM was unavailable.

Those documents are UNCLASSIFIED with the fallback summary. Run with:
    uv run python -m scripts.retry_failed_extractions
It stops at the first failure (usually a rate limit), so it is safe to run again later.
"""

import asyncio
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import async_session_factory, engine
from app.models import Document
from app.services.extractor import FALLBACK_SUMMARY_PREFIX, extract_document_metadata
from app.services.ingestion import apply_extraction, load_extraction_context


async def retry_failed_extractions(db: AsyncSession) -> tuple[int, int]:
    """Re-extract failed documents, oldest first. Returns (fixed, still_failed)."""
    failed = (
        await db.execute(
            select(Document.id, Document.title, Document.raw_content)
            .where(
                Document.doc_type == "UNCLASSIFIED",
                Document.ai_summary.startswith(FALLBACK_SUMMARY_PREFIX),
            )
            .order_by(Document.created_at)
        )
    ).all()

    fixed = 0
    for doc in failed:
        service_ids, decisions = await load_extraction_context(db, exclude_doc_id=doc.id)
        await db.rollback()  # free the connection while the LLM works

        extraction = await extract_document_metadata(
            title=doc.title,
            raw_content=doc.raw_content,
            known_services=sorted(service_ids),
            existing_decisions=decisions,
        )
        if extraction.ai_summary.startswith(FALLBACK_SUMMARY_PREFIX):
            break  # the LLM is still unavailable; try again later

        await db.execute(
            update(Document)
            .where(Document.id == doc.id)
            .values(
                doc_type=extraction.doc_type,
                ai_summary=extraction.ai_summary,
                extracted_metadata={
                    "tags": extraction.tags,
                    "key_decisions": extraction.key_decisions,
                    "affected_components": extraction.affected_components,
                },
            )
        )
        decision_ids = {UUID(d["id"]) for d in decisions}
        await apply_extraction(db, doc.id, extraction, service_ids, decision_ids)
        await db.commit()
        fixed += 1
    return fixed, len(failed) - fixed


async def _main() -> None:
    async with async_session_factory() as db:
        fixed, still_failed = await retry_failed_extractions(db)
    await engine.dispose()
    print(f"Documents fixed: {fixed}. Still failed: {still_failed}.")


if __name__ == "__main__":
    asyncio.run(_main())
