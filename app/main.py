from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Request, status
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import engine, get_db
from app.routers import reads, writes
from app.schema_upgrade import prepare_database


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    """Create or upgrade the database schema on startup and dispose engine on shutdown."""
    async with engine.begin() as conn:
        await prepare_database(conn)
    try:
        yield
    finally:
        await engine.dispose()


app = FastAPI(
    title="ArchVault",
    description="Engineering Knowledge & Service Context API",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(writes.router)
app.include_router(reads.router)


@app.exception_handler(SQLAlchemyError)
async def sqlalchemy_exception_handler(_: Request, __: SQLAlchemyError) -> JSONResponse:
    """Return a sanitized 500 response without leaking internal SQL details."""
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Database operation failed"},
    )


@app.get("/", include_in_schema=False)
async def dashboard() -> FileResponse:
    """Serve the minimal ArchVault web dashboard."""
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health", tags=["health"])
async def health_check(db: Annotated[AsyncSession, Depends(get_db)]) -> dict[str, str]:
    """Verify API and PostgreSQL database connectivity."""
    await db.execute(text("SELECT 1"))
    return {"status": "ok", "database": "connected"}
