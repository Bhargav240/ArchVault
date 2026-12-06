from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

ServiceTier = Literal["P0", "P1", "P2"]
DocType = Literal["RFC", "POSTMORTEM", "RUNBOOK", "DECISION", "UNCLASSIFIED"]
RelationType = Literal["OWNED", "IMPACTED", "REFERENCED"]
ConflictStatus = Literal["OPEN", "RESOLVED"]


class TeamInput(BaseModel):
    """Input payload for creating or updating a team during bootstrap."""

    name: str = Field(min_length=1, max_length=255)
    slack_channel: str = Field(min_length=1, max_length=255)
    lead_email: str = Field(min_length=1, max_length=255)

    @field_validator("name", "slack_channel", "lead_email")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        """Strip whitespace and NUL bytes (PostgreSQL rejects them); reject blank strings."""
        cleaned = value.replace("\x00", "").strip()
        if not cleaned:
            raise ValueError("Field must not be blank")
        return cleaned


class ServiceInput(BaseModel):
    """Input payload for creating or updating a service during bootstrap."""

    name: str = Field(min_length=1, max_length=255)
    team_name: str = Field(min_length=1, max_length=255)
    tier: ServiceTier
    repo_url: str = Field(min_length=1, max_length=512)

    @field_validator("name", "team_name", "repo_url")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        """Strip whitespace and NUL bytes (PostgreSQL rejects them); reject blank strings."""
        cleaned = value.replace("\x00", "").strip()
        if not cleaned:
            raise ValueError("Field must not be blank")
        return cleaned


class OrgBootstrapRequest(BaseModel):
    """Bulk idempotent organization bootstrap request."""

    teams: list[TeamInput] = Field(default_factory=list)
    services: list[ServiceInput] = Field(default_factory=list)


class TeamOut(BaseModel):
    """Serialized team representation."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    slack_channel: str
    lead_email: str


class ServiceOut(BaseModel):
    """Serialized service representation."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    team_id: UUID
    tier: str
    repo_url: str


class OrgBootstrapResponse(BaseModel):
    """Response summarizing idempotent team and service creation."""

    teams_created: int
    teams_total: int
    services_created: int
    services_total: int
    teams: list[TeamOut]
    services: list[ServiceOut]


class DocumentIngestRequest(BaseModel):
    """Request payload for ingesting an engineering document."""

    title: str = Field(min_length=1, max_length=512)
    raw_content: str = Field(min_length=1, max_length=200_000)
    author: str = Field(min_length=1, max_length=255)

    @field_validator("title", "raw_content", "author")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        """Strip whitespace and NUL bytes (PostgreSQL rejects them); reject blank strings."""
        cleaned = value.replace("\x00", "").strip()
        if not cleaned:
            raise ValueError("Field must not be blank")
        return cleaned


class ExtractedServiceLink(BaseModel):
    """Service reference extracted from a document by the LLM."""

    service_name: str
    relation_type: RelationType


class ExtractedDependency(BaseModel):
    """Directed service dependency extracted from a document by the LLM."""

    upstream_service: str
    downstream_service: str


class ExtractedConflict(BaseModel):
    """Potential conflict with an existing decision document."""

    service_name: str
    conflicting_doc_id: UUID
    conflict_summary: str


class LLMExtractionResult(BaseModel):
    """Structured output schema returned by the write-time LLM extractor."""

    doc_type: DocType
    ai_summary: str
    tags: list[str] = Field(default_factory=list)
    key_decisions: list[str] = Field(default_factory=list)
    affected_components: list[str] = Field(default_factory=list)
    service_links: list[ExtractedServiceLink] = Field(default_factory=list)
    dependencies: list[ExtractedDependency] = Field(default_factory=list)
    removed_dependencies: list[ExtractedDependency] = Field(default_factory=list)
    conflicts: list[ExtractedConflict] = Field(default_factory=list)


class DocumentIngestResponse(BaseModel):
    """Response returned after ingesting or deduplicating a document."""

    document_id: UUID
    content_hash: str
    title: str
    doc_type: str
    ai_summary: str
    deduplicated: bool
    linked_services: list[str]
    dependencies_created: int
    conflicts_created: int


class TeamSummaryOut(BaseModel):
    """Team summary with aggregated service and open conflict counts."""

    id: UUID
    name: str
    slack_channel: str
    lead_email: str
    service_count: int
    open_conflict_count: int


class DocumentSummaryOut(BaseModel):
    """Document without its full text, for lists (the full text comes from the detail route)."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    content_hash: str
    title: str
    doc_type: str
    ai_summary: str
    extracted_metadata: dict[str, Any]
    author: str
    created_at: datetime


class DocumentOut(BaseModel):
    """Serialized engineering document."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    content_hash: str
    title: str
    doc_type: str
    raw_content: str
    ai_summary: str
    extracted_metadata: dict[str, Any]
    author: str
    created_at: datetime


class LinkedServiceOut(BaseModel):
    """Service linked to a document with its relation type."""

    service_id: UUID
    service_name: str
    tier: str
    relation_type: str


class DocumentDetailOut(DocumentOut):
    """Detailed document view including linked services."""

    linked_services: list[LinkedServiceOut]


class DocumentListResponse(BaseModel):
    """Cursor-paginated list of documents."""

    items: list[DocumentSummaryOut]
    next_cursor: str | None


class ConflictOut(BaseModel):
    """Serialized architectural decision conflict."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    service_id: UUID
    new_doc_id: UUID
    conflicting_doc_id: UUID
    conflict_summary: str
    status: str
    created_at: datetime


class ServiceContextOut(BaseModel):
    """Aggregated context for a single service."""

    service: ServiceOut
    team: TeamOut
    document_count: int
    documents: list[DocumentSummaryOut]  # the 50 most recent
    open_conflicts: list[ConflictOut]


class BlastRadiusItem(BaseModel):
    """Service impacted (a direct or indirect caller) with traversal depth."""

    service_id: UUID
    name: str
    tier: str
    depth: int


class BlastRadiusResponse(BaseModel):
    """Services impacted if the root service fails."""

    root_service_id: UUID
    impacted_services: list[BlastRadiusItem]


class SearchResultItem(BaseModel):
    """Full-text search hit with PostgreSQL ts_rank score."""

    id: UUID
    title: str
    doc_type: str
    ai_summary: str
    author: str
    created_at: datetime
    rank: float


class SearchResponse(BaseModel):
    """Full-text search response."""

    query: str
    results: list[SearchResultItem]


class SimilarDocumentItem(BaseModel):
    """Semantically similar document scored by cosine similarity."""

    id: UUID
    title: str
    doc_type: str
    ai_summary: str
    author: str
    created_at: datetime
    similarity: float


class SimilarDocumentsResponse(BaseModel):
    """Response containing semantically similar documents."""

    source_document_id: UUID
    similar_documents: list[SimilarDocumentItem]


class HotspotItem(BaseModel):
    """Service ranked by post-mortem and decision conflict counts."""

    service_id: UUID
    service_name: str
    tier: str
    postmortem_count: int
    conflict_count: int
    total_score: int
    rank: int


class HotspotResponse(BaseModel):
    """Analytics response containing ranked service hotspots."""

    items: list[HotspotItem]
