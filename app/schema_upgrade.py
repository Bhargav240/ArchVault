"""Create the schema on a new database and upgrade an existing one in place.

Every step is safe to run on each startup: it does nothing when the database is already up to date.
"""

from sqlalchemy import Connection, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncConnection

from app.database import Base
from app.models import EMBEDDING_DIMENSIONS, RANK_VECTOR_SQL, SEARCH_VECTOR_SQL

PGVECTOR_MISSING = (
    "PostgreSQL does not have the pgvector extension. Use the pgvector/pgvector:pg16 image "
    "from docker-compose.yml, or install pgvector for your local PostgreSQL."
)


async def prepare_database(conn: AsyncConnection) -> None:
    """Enable pgvector, create missing tables, and upgrade older schemas."""
    try:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    except DBAPIError as exc:
        raise RuntimeError(PGVECTOR_MISSING) from exc

    await conn.run_sync(Base.metadata.create_all)
    await _upgrade_search_vector(conn)
    await _upgrade_embedding_column(conn)
    # create_all skips tables that already exist, so add indexes introduced after them.
    await conn.run_sync(_create_missing_indexes)
    await conn.execute(text("DROP INDEX IF EXISTS ix_documents_fts_gin"))


def _create_missing_indexes(sync_conn: Connection) -> None:
    for table in Base.metadata.sorted_tables:
        for index in table.indexes:
            index.create(sync_conn, checkfirst=True)


async def _upgrade_search_vector(conn: AsyncConnection) -> None:
    """Add the stored full-text columns to databases created before they existed."""
    for column, expression in [
        ("search_vector", SEARCH_VECTOR_SQL),
        ("rank_vector", RANK_VECTOR_SQL),
    ]:
        await conn.execute(
            text(
                f"ALTER TABLE documents ADD COLUMN IF NOT EXISTS {column} tsvector "
                f"GENERATED ALWAYS AS ({expression}) STORED"
            )
        )


async def _upgrade_embedding_column(conn: AsyncConnection) -> None:
    """Move embeddings from the old float[] column to a pgvector column with an HNSW index."""
    current_type = await conn.scalar(
        text(
            "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
            "WHERE attrelid = 'documents'::regclass AND attname = 'embedding' "
            "AND NOT attisdropped"
        )
    )
    wanted_type = f"vector({EMBEDDING_DIMENSIONS})"

    if current_type is None:
        await conn.execute(text(f"ALTER TABLE documents ADD COLUMN embedding {wanted_type}"))
    elif current_type == "double precision[]":
        # Keep old embeddings that are long enough, cut to the configured size. Shorter ones
        # become NULL; scripts/backfill_embeddings.py creates fresh ones.
        await conn.execute(text(f"ALTER TABLE documents ADD COLUMN embedding_new {wanted_type}"))
        await conn.execute(
            text(
                f"UPDATE documents SET embedding_new = "
                f"(embedding[1:{EMBEDDING_DIMENSIONS}])::{wanted_type} "
                f"WHERE array_length(embedding, 1) >= {EMBEDDING_DIMENSIONS}"
            )
        )
        await conn.execute(text("ALTER TABLE documents DROP COLUMN embedding"))
        await conn.execute(text("ALTER TABLE documents RENAME COLUMN embedding_new TO embedding"))
    elif current_type != wanted_type:
        raise RuntimeError(
            f"documents.embedding is {current_type} but EMBEDDING_DIMENSIONS needs {wanted_type}. "
            "Set EMBEDDING_DIMENSIONS back, or reset the database and run "
            "`uv run python -m scripts.backfill_embeddings`."
        )
