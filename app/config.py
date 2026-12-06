from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    database_url: str = "postgresql+asyncpg://archvault:archvault@localhost:5432/archvault"
    test_database_url: str = "postgresql+asyncpg://archvault:archvault@localhost:5432/archvault_test"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str | None = None
    embedding_model: str = "text-embedding-3-small"
    # Stored vector size. Longer provider embeddings are cut to this length (see extractor).
    embedding_dimensions: int = 768
    # HNSW search breadth: higher = more accurate nearest neighbours, a little slower.
    # Must stay >= 100 because hybrid search asks the index for 100 candidates.
    hnsw_ef_search: int = 200
    llm_timeout_seconds: float = 15.0
    # Only the start of very long documents goes to the LLM, so big files do not time out.
    llm_max_input_chars: int = 30_000

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
