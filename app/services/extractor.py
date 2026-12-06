import asyncio
import json
import logging

from openai import AsyncOpenAI

from app.config import Settings, get_settings
from app.schemas import LLMExtractionResult

logger = logging.getLogger(__name__)

# Summary written when extraction fails; scripts/retry_failed_extractions.py looks for it.
FALLBACK_SUMMARY_PREFIX = "Automatic extraction unavailable for: "

_SYSTEM_PROMPT = """You are an engineering knowledge extraction assistant.
Given an engineering document (title and raw content), a list of known services, and existing
DECISION documents, extract structured metadata:
1. Classify doc_type as one of: RFC, POSTMORTEM, RUNBOOK, DECISION, UNCLASSIFIED.
2. Write a concise 1-3 sentence ai_summary.
3. Extract relevant lowercase tags, key_decisions, and affected_components.
4. Link mentioned known services in service_links with relation_type (OWNED, IMPACTED, REFERENCED).
5. Extract service dependencies using known service names. upstream_service is the CALLER and
   downstream_service is the service it calls or depends on. Example: "checkout-api calls
   ledger-service" -> upstream=checkout-api, downstream=ledger-service.
   If the document says a service NO LONGER calls or depends on another, put that pair in
   removed_dependencies instead.
6. If doc_type is DECISION and it contradicts an existing DECISION document, record it in conflicts
   using the exact conflicting_doc_id UUID from the provided existing decisions."""


async def _call_openai_structured(
    *,
    title: str,
    raw_content: str,
    known_services: list[str],
    existing_decisions: list[dict[str, str]],
    settings: Settings,
) -> LLMExtractionResult:
    """Invoke OpenAI Structured Outputs to extract metadata from a document."""
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured")

    client = AsyncOpenAI(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        timeout=settings.llm_timeout_seconds,
    )
    user_payload = json.dumps(
        {
            "title": title,
            "raw_content": raw_content,
            "known_services": known_services,
            "existing_decisions": existing_decisions,
        }
    )
    completion = await client.beta.chat.completions.parse(
        model=settings.openai_model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_payload},
        ],
        response_format=LLMExtractionResult,
        temperature=0.0,
    )
    parsed = completion.choices[0].message.parsed
    if parsed is not None:
        return parsed

    # Fallback for OpenAI-compatible endpoints (e.g. Gemini, Ollama) that don't populate .parsed
    content = completion.choices[0].message.content
    if content:
        return LLMExtractionResult.model_validate_json(content)
    raise ValueError("LLM returned empty structured output")


async def extract_document_metadata(
    *,
    title: str,
    raw_content: str,
    known_services: list[str],
    existing_decisions: list[dict[str, str]],
    settings: Settings | None = None,
) -> LLMExtractionResult:
    """Extract structured metadata via LLM, falling back to UNCLASSIFIED on any failure."""
    active_settings = settings or get_settings()
    try:
        return await asyncio.wait_for(
            _call_openai_structured(
                title=title,
                raw_content=raw_content[: active_settings.llm_max_input_chars],
                known_services=known_services,
                existing_decisions=existing_decisions,
                settings=active_settings,
            ),
            timeout=active_settings.llm_timeout_seconds,
        )
    except Exception as exc:
        logger.warning(
            "LLM extraction failed for %r (%s); falling back to UNCLASSIFIED",
            title,
            exc,
        )
        return LLMExtractionResult(
            doc_type="UNCLASSIFIED",
            ai_summary=f"{FALLBACK_SUMMARY_PREFIX}{title}",
            tags=[],
            key_decisions=[],
            affected_components=[],
            service_links=[],
            dependencies=[],
            conflicts=[],
        )


async def _call_openai_embedding(
    *,
    text: str,
    settings: Settings,
) -> list[float]:
    """Invoke OpenAI Embeddings API for semantic document indexing."""
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured")

    client = AsyncOpenAI(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        timeout=settings.llm_timeout_seconds,
    )
    response = await client.embeddings.create(
        model=settings.embedding_model,
        input=text[:8000],
    )
    return list(response.data[0].embedding)


def fit_embedding(vector: list[float], dimensions: int) -> list[float] | None:
    """Cut a provider embedding to the stored size.

    Gemini and OpenAI embedding models are trained so the leading values carry the most
    meaning, so a cut vector still works with cosine similarity. A vector shorter than the
    column cannot be stored and is dropped.
    """
    if len(vector) < dimensions:
        return None
    return vector[:dimensions]


async def generate_embedding(
    *,
    text: str,
    settings: Settings | None = None,
) -> list[float] | None:
    """Generate a document embedding at write-time, returning None on failure."""
    active_settings = settings or get_settings()
    try:
        vector = await asyncio.wait_for(
            _call_openai_embedding(text=text, settings=active_settings),
            timeout=active_settings.llm_timeout_seconds,
        )
    except Exception as exc:
        logger.warning("Embedding generation failed (%s); storing without embedding", exc)
        return None

    fitted = fit_embedding(vector, active_settings.embedding_dimensions)
    if fitted is None:
        logger.warning(
            "Embedding has %d values but EMBEDDING_DIMENSIONS is %d; storing without embedding",
            len(vector),
            active_settings.embedding_dimensions,
        )
    return fitted
