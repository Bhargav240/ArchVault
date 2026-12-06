"""Create embeddings for documents that do not have one yet.

Use it after switching embedding provider or size, or for documents saved while the
LLM was unavailable. Run with: uv run python -m scripts.backfill_embeddings
"""

import asyncio

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import async_session_factory, engine
from app.models import Document
from app.services.extractor import generate_embedding


async def backfill_embeddings(db: AsyncSession) -> tuple[int, int]:
    """Fill missing embeddings one document at a time. Returns (filled, still_missing)."""
    rows = (
        await db.execute(
            select(Document.id, Document.title, Document.raw_content)
            .where(Document.embedding.is_(None))
            .order_by(Document.created_at)
        )
    ).all()

    filled = 0
    for row in rows:
        vector = await generate_embedding(text=f"{row.title}\n\n{row.raw_content}")
        if vector is None:
            continue
        await db.execute(update(Document).where(Document.id == row.id).values(embedding=vector))
        await db.commit()
        filled += 1
    return filled, len(rows) - filled


async def _main() -> None:
    async with async_session_factory() as db:
        filled, missing = await backfill_embeddings(db)
    await engine.dispose()
    print(f"Embeddings filled: {filled}. Still missing: {missing}.")


if __name__ == "__main__":
    asyncio.run(_main())
