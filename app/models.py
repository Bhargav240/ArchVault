import uuid
from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CHAR,
    CheckConstraint,
    Computed,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.config import get_settings
from app.database import Base

SEARCH_VECTOR_SQL = "to_tsvector('english', title || ' ' || raw_content)"
# Ranking reads a small vector (title weighted high + start of the text) instead of the full one:
# much faster on long documents, and title matches come first.
RANK_VECTOR_SQL = (
    "setweight(to_tsvector('english', title), 'A') || "
    "to_tsvector('english', left(raw_content, 2000))"
)
EMBEDDING_DIMENSIONS = get_settings().embedding_dimensions


class Team(Base):
    """Engineering team owning one or more services."""

    __tablename__ = "teams"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    slack_channel: Mapped[str] = mapped_column(String(255), nullable=False)
    lead_email: Mapped[str] = mapped_column(String(255), nullable=False)

    services: Mapped[list["Service"]] = relationship(
        back_populates="team",
        cascade="all, delete-orphan",
    )


class Service(Base):
    """Software service owned by an engineering team."""

    __tablename__ = "services"
    __table_args__ = (CheckConstraint("tier IN ('P0', 'P1', 'P2')", name="ck_services_tier"),)

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    team_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("teams.id", ondelete="CASCADE"),
        nullable=False,
    )
    tier: Mapped[str] = mapped_column(String(10), nullable=False)
    repo_url: Mapped[str] = mapped_column(String(512), nullable=False)

    team: Mapped["Team"] = relationship(back_populates="services")
    doc_links: Mapped[list["ServiceDocLink"]] = relationship(
        back_populates="service",
        cascade="all, delete-orphan",
    )
    conflicts: Mapped[list["DecisionConflict"]] = relationship(
        back_populates="service",
        cascade="all, delete-orphan",
    )


class Document(Base):
    """Ingested engineering document with SHA-256 deduplication and extracted metadata."""

    __tablename__ = "documents"
    __table_args__ = (
        Index(
            "ix_documents_extracted_metadata_gin",
            "extracted_metadata",
            postgresql_using="gin",
        ),
        Index(
            "ix_documents_search_vector",
            "search_vector",
            postgresql_using="gin",
        ),
        # Feed order (newest first) and the author filter, so pages never sort the whole table.
        Index("ix_documents_created_at_id", text("created_at DESC"), text("id DESC")),
        Index(
            "ix_documents_author_created_at_id",
            "author",
            text("created_at DESC"),
            text("id DESC"),
        ),
        Index(
            "ix_documents_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index(
            "ix_documents_doc_type_created_at",
            "doc_type",
            text("created_at DESC"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    content_hash: Mapped[str] = mapped_column(CHAR(64), unique=True, nullable=False)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    doc_type: Mapped[str] = mapped_column(String(50), nullable=False)
    raw_content: Mapped[str] = mapped_column(Text, nullable=False)
    ai_summary: Mapped[str] = mapped_column(Text, nullable=False)
    extracted_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )
    # Deferred: 768 numbers per row are only loaded when a query asks for them.
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(EMBEDDING_DIMENSIONS),
        nullable=True,
        deferred=True,
    )
    author: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    # Full-text search vector, computed once by PostgreSQL on insert (not on every search).
    search_vector: Mapped[str | None] = mapped_column(
        TSVECTOR,
        Computed(SEARCH_VECTOR_SQL, persisted=True),
        deferred=True,
    )
    rank_vector: Mapped[str | None] = mapped_column(
        TSVECTOR,
        Computed(RANK_VECTOR_SQL, persisted=True),
        deferred=True,
    )

    service_links: Mapped[list["ServiceDocLink"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
    )


class ServiceDocLink(Base):
    """Many-to-many association between services and documents with relation semantics."""

    __tablename__ = "service_doc_links"
    __table_args__ = (
        CheckConstraint(
            "relation_type IN ('OWNED', 'IMPACTED', 'REFERENCED')",
            name="ck_service_doc_links_relation_type",
        ),
        Index("ix_service_doc_links_document_id", "document_id"),
    )

    service_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("services.id", ondelete="CASCADE"),
        primary_key=True,
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        primary_key=True,
    )
    relation_type: Mapped[str] = mapped_column(String(20), nullable=False)

    service: Mapped["Service"] = relationship(back_populates="doc_links")
    document: Mapped["Document"] = relationship(back_populates="service_links")


class ServiceDependency(Base):
    """Directed dependency edge from an upstream service to a downstream service."""

    __tablename__ = "service_dependencies"
    __table_args__ = (
        UniqueConstraint(
            "upstream_service_id",
            "downstream_service_id",
            name="uq_service_dependency_pair",
        ),
        # Blast radius walks edges from the called service back to its callers.
        Index("ix_service_dependencies_downstream", "downstream_service_id"),
        Index("ix_service_dependencies_source_doc", "source_doc_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    upstream_service_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("services.id", ondelete="CASCADE"),
        nullable=False,
    )
    downstream_service_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("services.id", ondelete="CASCADE"),
        nullable=False,
    )
    source_doc_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )


class DecisionConflict(Base):
    """Recorded architectural decision conflict detected during document ingestion."""

    __tablename__ = "decision_conflicts"
    __table_args__ = (
        CheckConstraint(
            "status IN ('OPEN', 'RESOLVED')",
            name="ck_decision_conflicts_status",
        ),
        Index("ix_decision_conflicts_service_status", "service_id", "status"),
        Index("ix_decision_conflicts_new_doc", "new_doc_id"),
        Index("ix_decision_conflicts_conflicting_doc", "conflicting_doc_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    service_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("services.id", ondelete="CASCADE"),
        nullable=False,
    )
    new_doc_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    conflicting_doc_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    conflict_summary: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="OPEN")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    service: Mapped["Service"] = relationship(back_populates="conflicts")
