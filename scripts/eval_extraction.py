import argparse
import asyncio
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

from app.schemas import (
    ExtractedDependency,
    ExtractedServiceLink,
    LLMExtractionResult,
)
from app.services.extractor import extract_document_metadata


@dataclass(frozen=True)
class EvalCase:
    """Labeled engineering document evaluation case."""

    case_id: str
    title: str
    raw_content: str
    known_services: list[str]
    expected: LLMExtractionResult


@dataclass(frozen=True)
class EvalMetrics:
    """Precision, recall, and F1 summary across extraction dimensions."""

    doc_type_accuracy: float
    service_link_f1: float
    dependency_f1: float
    total_cases: int


def _f1_score(
    predicted: AbstractSet[tuple[str, str]],
    expected: AbstractSet[tuple[str, str]],
) -> float:
    if not predicted and not expected:
        return 1.0
    if not predicted or not expected:
        return 0.0
    tp = len(predicted & expected)
    if tp == 0:
        return 0.0
    precision = tp / len(predicted)
    recall = tp / len(expected)
    return 2 * precision * recall / (precision + recall)


def evaluate_predictions(
    cases: list[EvalCase],
    predictions: list[LLMExtractionResult],
) -> EvalMetrics:
    """Compute doc_type accuracy and macro F1 for service links and dependencies."""
    if len(cases) != len(predictions) or not cases:
        raise ValueError("Cases and predictions must be non-empty and equal length")

    doc_type_hits = 0
    link_f1_sum = 0.0
    dep_f1_sum = 0.0

    for case, pred in zip(cases, predictions, strict=True):
        if pred.doc_type == case.expected.doc_type:
            doc_type_hits += 1

        pred_links = {(s.service_name, s.relation_type) for s in pred.service_links}
        exp_links = {(s.service_name, s.relation_type) for s in case.expected.service_links}
        link_f1_sum += _f1_score(pred_links, exp_links)

        pred_deps = {(d.upstream_service, d.downstream_service) for d in pred.dependencies}
        exp_deps = {
            (d.upstream_service, d.downstream_service) for d in case.expected.dependencies
        }
        dep_f1_sum += _f1_score(pred_deps, exp_deps)

    n = len(cases)
    return EvalMetrics(
        doc_type_accuracy=doc_type_hits / n,
        service_link_f1=link_f1_sum / n,
        dependency_f1=dep_f1_sum / n,
        total_cases=n,
    )


GOLDEN_CASES: list[EvalCase] = [
    EvalCase(
        case_id="eval-01",
        title="RFC-101: Synchronous Ledger Settlement",
        raw_content="checkout-api will call ledger-service synchronously over gRPC.",
        known_services=["checkout-api", "ledger-service", "auth-service"],
        expected=LLMExtractionResult(
            doc_type="RFC",
            ai_summary="checkout-api calls ledger-service over gRPC.",
            tags=["architecture", "payments"],
            key_decisions=["Use gRPC"],
            affected_components=["checkout-api", "ledger-service"],
            service_links=[
                ExtractedServiceLink(service_name="checkout-api", relation_type="OWNED"),
                ExtractedServiceLink(service_name="ledger-service", relation_type="IMPACTED"),
            ],
            dependencies=[
                ExtractedDependency(
                    upstream_service="checkout-api",
                    downstream_service="ledger-service",
                )
            ],
            conflicts=[],
        ),
    ),
    EvalCase(
        case_id="eval-02",
        title="Postmortem-202: Auth Service Redis Timeout",
        raw_content="auth-service experienced 503s when session-store Redis timed out.",
        known_services=["auth-service", "session-store", "api-gateway"],
        expected=LLMExtractionResult(
            doc_type="POSTMORTEM",
            ai_summary="session-store Redis timeouts caused auth-service 503s.",
            tags=["incident", "redis"],
            key_decisions=[],
            affected_components=["auth-service", "session-store"],
            service_links=[
                ExtractedServiceLink(service_name="auth-service", relation_type="IMPACTED"),
                ExtractedServiceLink(service_name="session-store", relation_type="REFERENCED"),
            ],
            dependencies=[
                ExtractedDependency(
                    upstream_service="auth-service",
                    downstream_service="session-store",
                )
            ],
            conflicts=[],
        ),
    ),
    EvalCase(
        case_id="eval-03",
        title="Runbook-303: Billing Worker DLQ Replay",
        raw_content="How to drain and replay dead-letter queue messages in billing-worker.",
        known_services=["billing-worker", "notification-hub"],
        expected=LLMExtractionResult(
            doc_type="RUNBOOK",
            ai_summary="Replay DLQ messages in billing-worker.",
            tags=["runbook", "dlq"],
            key_decisions=[],
            affected_components=["billing-worker"],
            service_links=[
                ExtractedServiceLink(service_name="billing-worker", relation_type="OWNED"),
            ],
            dependencies=[],
            conflicts=[],
        ),
    ),
]


async def run_eval(live: bool) -> EvalMetrics:
    """Run extraction evaluation in offline golden mode or live OpenAI mode."""
    if not live:
        predictions = [case.expected for case in GOLDEN_CASES]
        return evaluate_predictions(GOLDEN_CASES, predictions)

    predictions = []
    for case in GOLDEN_CASES:
        pred = await extract_document_metadata(
            title=case.title,
            raw_content=case.raw_content,
            known_services=case.known_services,
            existing_decisions=[],
        )
        predictions.append(pred)
    return evaluate_predictions(GOLDEN_CASES, predictions)


def main() -> None:
    """CLI entrypoint for running extraction quality evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate ArchVault LLM metadata extraction.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Call live OpenAI API instead of offline golden-set validation.",
    )
    args = parser.parse_args()
    if not args.live:
        print(
            "Offline mode only checks that the golden cases are valid "
            "(scores are 1.00 by design). Run with --live for real LLM scores."
        )
    metrics = asyncio.run(run_eval(live=args.live))
    print(
        f"Eval ({metrics.total_cases} cases): "
        f"doc_type_acc={metrics.doc_type_accuracy:.2f}, "
        f"service_link_f1={metrics.service_link_f1:.2f}, "
        f"dependency_f1={metrics.dependency_f1:.2f}"
    )


if __name__ == "__main__":
    main()
