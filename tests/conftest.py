import asyncio
import re
from collections.abc import AsyncGenerator
from urllib.parse import urlparse

import asyncpg
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.pool import NullPool

from app.config import get_settings
from app.database import Base, get_db
from app.main import app
from app.schema_upgrade import prepare_database


async def _ensure_test_database_and_schema() -> None:
    """Create the test database if needed and recreate all tables cleanly."""
    settings = get_settings()
    parsed = urlparse(settings.test_database_url.replace("+asyncpg", ""))
    db_name = parsed.path.lstrip("/")
    if not re.fullmatch(r"[a-zA-Z0-9_]+", db_name):
        raise ValueError(f"Unsafe test database name: {db_name!r}")
    admin_url = (
        f"postgresql://{parsed.username}:{parsed.password}"
        f"@{parsed.hostname}:{parsed.port or 5432}/postgres"
    )

    conn = await asyncpg.connect(admin_url)
    try:
        exists = await conn.fetchval(
            "SELECT 1 FROM pg_database WHERE datname = $1",
            db_name,
        )
        if not exists:
            await conn.execute(f'CREATE DATABASE "{db_name}"')
    finally:
        await conn.close()

    # Import models to register all tables and indexes on Base.metadata
    import app.models  # noqa: F401

    engine = create_async_engine(settings.test_database_url, poolclass=NullPool)
    try:
        async with engine.begin() as conn_sa:
            await conn_sa.run_sync(Base.metadata.drop_all)
            await prepare_database(conn_sa)
    finally:
        await engine.dispose()


@pytest.fixture(scope="session", autouse=True)
def setup_test_database() -> None:
    """Initialize the PostgreSQL test database schema once per test session."""
    asyncio.run(_ensure_test_database_and_schema())


@pytest.fixture
async def db_engine() -> AsyncGenerator[AsyncEngine, None]:
    """Provide a per-test NullPool async engine bound to the current event loop."""
    settings = get_settings()
    engine = create_async_engine(settings.test_database_url, poolclass=NullPool)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture
async def db_session(db_engine: AsyncEngine) -> AsyncGenerator[AsyncSession, None]:
    """Provide a clean database session with all tables truncated before each test."""
    async with AsyncSession(db_engine, expire_on_commit=False) as session:
        await session.execute(
            text(
                "TRUNCATE TABLE decision_conflicts, service_dependencies, "
                "service_doc_links, documents, services, teams CASCADE"
            )
        )
        await session.commit()
        yield session


@pytest.fixture
async def client(db_session: AsyncSession) -> AsyncGenerator[AsyncClient, None]:
    """Provide an HTTPX AsyncClient wired to the FastAPI app with test DB override."""

    async def _override_get_db() -> AsyncGenerator[AsyncSession, None]:
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as async_client:
            yield async_client
    finally:
        app.dependency_overrides.clear()
