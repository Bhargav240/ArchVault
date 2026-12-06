import math
import random
from unittest.mock import AsyncMock, patch

import pytest
from httpx import AsyncClient
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.models import EMBEDDING_DIMENSIONS, Document
from app.routers.reads import _set_vector_search_breadth
from app.schema_upgrade import prepare_database
from app.services.extractor import fit_embedding
from scripts.backfill_embeddings import backfill_embeddings

DIM = EMBEDDING_DIMENSIONS


def _random_unit_vector(rng: random.Random) -> list[float]:
    values = [rng.gauss(0.0, 1.0) for _ in range(DIM)]
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values]


def _doc(i: int, embedding: list[float] | None) -> Document:
    return Document(
        content_hash=f"{i:064d}",
        title=f"doc {i}",
        doc_type="RFC",
        raw_content=f"content {i}",
        ai_summary="",
        extracted_metadata={},
        embedding=embedding,
        author="qa",
    )


def test_fit_embedding_cuts_long_and_rejects_short_vectors() -> None:
    """Provider vectors are cut to the stored size; too-short ones cannot be stored."""
    assert fit_embedding([1.0] * (DIM + 100), DIM) == [1.0] * DIM
    assert fit_embedding([1.0] * DIM, DIM) == [1.0] * DIM
    assert fit_embedding([1.0] * (DIM - 1), DIM) is None


async def test_similar_documents_returns_nearest_by_cosine(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    """/similar ranks by pgvector cosine distance and reports similarity = 1 - distance."""
    rng = random.Random(7)
    source = _random_unit_vector(rng)
    near = [s + 0.05 * n for s, n in zip(source, _random_unit_vector(rng), strict=True)]
    far = [-s for s in source]
    docs = [_doc(1, source), _doc(2, far), _doc(3, near), _doc(4, None)]
    db_session.add_all(docs)
    await db_session.commit()

    resp = await client.get(f"/v1/documents/{docs[0].id}/similar")
    assert resp.status_code == 200
    items = resp.json()["similar_documents"]
    assert [item["title"] for item in items] == ["doc 3", "doc 2"]
    assert items[0]["similarity"] > 0.99
    assert items[1]["similarity"] == pytest.approx(-1.0, abs=1e-5)


async def test_vector_queries_can_use_the_hnsw_index(db_session: AsyncSession) -> None:
    """The query shapes used by /similar and hybrid search are served by the HNSW index."""
    rng = random.Random(11)
    db_session.add_all([_doc(i, _random_unit_vector(rng)) for i in range(300)])
    await db_session.commit()
    source_id = (await db_session.scalars(select(Document.id).limit(1))).one()

    await db_session.execute(text("SET LOCAL enable_seqscan = off"))
    plans = []
    for sql in [
        # /similar: query vector passed as a parameter
        "EXPLAIN SELECT id FROM documents WHERE id <> :id AND embedding IS NOT NULL "
        "ORDER BY embedding <=> (SELECT embedding FROM documents WHERE id = :id) LIMIT 5",
        # hybrid search: nearest 100 by the source document's embedding
        "EXPLAIN SELECT d.id, d.embedding <=> (SELECT embedding FROM documents WHERE id = :id) "
        "AS dist FROM documents d WHERE d.id <> :id AND d.embedding IS NOT NULL "
        "ORDER BY dist LIMIT 100",
    ]:
        rows = (await db_session.execute(text(sql), {"id": source_id})).scalars().all()
        plans.append("\n".join(rows))
    await db_session.rollback()

    for plan in plans:
        assert "ix_documents_embedding_hnsw" in plan, plan


async def test_old_float_array_column_is_upgraded(
    db_engine: AsyncEngine, db_session: AsyncSession
) -> None:
    """A database from before pgvector keeps long-enough embeddings and gets the HNSW index."""
    long_vector = [float(i) for i in range(DIM + 10)]
    async with db_engine.begin() as conn:
        await conn.execute(text("ALTER TABLE documents DROP COLUMN embedding"))
        await conn.execute(text("ALTER TABLE documents ADD COLUMN embedding double precision[]"))
        await conn.execute(
            text(
                "INSERT INTO documents (id, content_hash, title, doc_type, raw_content, "
                "ai_summary, extracted_metadata, embedding, author) VALUES "
                "(gen_random_uuid(), :h1, 'long', 'RFC', 'a', '', '{}', :v1, 'qa'), "
                "(gen_random_uuid(), :h2, 'short', 'RFC', 'b', '', '{}', :v2, 'qa')"
            ),
            {"h1": "a" * 64, "h2": "b" * 64, "v1": long_vector, "v2": [1.0, 2.0]},
        )
        await prepare_database(conn)

    async with db_engine.connect() as conn:
        column_type = await conn.scalar(
            text(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = 'documents'::regclass AND attname = 'embedding' "
                "AND NOT attisdropped"
            )
        )
        has_index = await conn.scalar(
            text("SELECT 1 FROM pg_indexes WHERE indexname = 'ix_documents_embedding_hnsw'")
        )
        kept = await conn.scalar(text("SELECT embedding::text FROM documents WHERE title = 'long'"))
        dropped = await conn.scalar(text("SELECT embedding FROM documents WHERE title = 'short'"))

    assert column_type == f"vector({DIM})"
    assert has_index == 1
    assert kept is not None and kept.startswith("[0,1,2,")
    assert dropped is None


async def test_wrong_embedding_size_stops_startup_with_clear_error(
    db_engine: AsyncEngine, db_session: AsyncSession
) -> None:
    """If the stored vector size differs from EMBEDDING_DIMENSIONS, startup says how to fix it."""
    async with db_engine.begin() as conn:
        await conn.execute(text("ALTER TABLE documents DROP COLUMN embedding"))
        await conn.execute(text("ALTER TABLE documents ADD COLUMN embedding vector(3)"))

    with pytest.raises(RuntimeError, match="EMBEDDING_DIMENSIONS"):
        async with db_engine.begin() as conn:
            await prepare_database(conn)

    async with db_engine.begin() as conn:
        await conn.execute(text("ALTER TABLE documents DROP COLUMN embedding"))
        await prepare_database(conn)
        restored = await conn.scalar(
            text(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = 'documents'::regclass AND attname = 'embedding' "
                "AND NOT attisdropped"
            )
        )
    assert restored == f"vector({DIM})"


async def test_backfill_fills_only_missing_embeddings(db_session: AsyncSession) -> None:
    """The backfill script embeds documents without a vector and leaves the others alone."""
    existing = [0.5] * DIM
    db_session.add_all([_doc(1, existing), _doc(2, None), _doc(3, None)])
    await db_session.commit()

    provider = AsyncMock(return_value=[1.0] * (DIM + 50))
    with patch("app.services.extractor._call_openai_embedding", new=provider):
        filled, missing = await backfill_embeddings(db_session)

    assert (filled, missing) == (2, 0)
    assert provider.await_count == 2
    db_session.expire_all()
    rows = (await db_session.execute(select(Document.title, Document.embedding))).all()
    vectors = {r.title: list(r.embedding) if r.embedding is not None else None for r in rows}
    assert vectors["doc 1"] == existing
    assert vectors["doc 2"] == [1.0] * DIM
    assert vectors["doc 3"] == [1.0] * DIM


async def test_vector_search_breadth_allows_100_candidates(db_session: AsyncSession) -> None:
    """HNSW returns at most ef_search rows (pgvector default 40); hybrid search needs 100."""
    rng = random.Random(5)
    docs = [_doc(i, _random_unit_vector(rng)) for i in range(300)]
    db_session.add_all(docs)
    await db_session.commit()

    nearest_100 = text(
        "SELECT count(*) FROM (SELECT id FROM documents "
        "ORDER BY embedding <=> (SELECT embedding FROM documents WHERE id = :id) LIMIT 100) AS n"
    )
    await db_session.execute(text("SET LOCAL enable_seqscan = off"))
    default_count = await db_session.scalar(nearest_100, {"id": docs[0].id})
    await _set_vector_search_breadth(db_session)
    tuned_count = await db_session.scalar(nearest_100, {"id": docs[0].id})
    await db_session.rollback()

    assert default_count == 40
    assert tuned_count == 100
