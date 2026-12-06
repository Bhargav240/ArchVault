import argparse
import sys
from pathlib import Path

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8000"


def _cmd_search(base_url: str, query: str) -> int:
    resp = httpx.get(f"{base_url}/v1/search", params={"q": query}, timeout=10.0)
    resp.raise_for_status()
    results = resp.json()["results"]
    if not results:
        print("No matching documents found.")
        return 0
    for item in results:
        print(f"[{item['doc_type']}] {item['title']} (rank={item['rank']:.4f})")
        print(f"  {item['ai_summary']}")
    return 0


def _cmd_hotspots(base_url: str) -> int:
    resp = httpx.get(f"{base_url}/v1/analytics/hotspots", timeout=10.0)
    resp.raise_for_status()
    items = resp.json()["items"]
    print(f"{'RANK':<6} {'SERVICE':<24} {'TIER':<6} {'PM':<5} {'CONFLICTS':<10} {'SCORE':<6}")
    print("-" * 62)
    for item in items:
        print(
            f"#{item['rank']:<5} {item['service_name']:<24} {item['tier']:<6} "
            f"{item['postmortem_count']:<5} {item['conflict_count']:<10} {item['total_score']:<6}"
        )
    return 0


def _cmd_blast_radius(base_url: str, service_name: str) -> int:
    services_resp = httpx.get(f"{base_url}/v1/services", timeout=10.0)
    services_resp.raise_for_status()
    services = {s["name"]: s["id"] for s in services_resp.json()}
    service_id = services.get(service_name)
    if service_id is None:
        print(f"Unknown service: {service_name}", file=sys.stderr)
        return 1

    blast_resp = httpx.get(f"{base_url}/v1/services/{service_id}/blast-radius", timeout=10.0)
    blast_resp.raise_for_status()
    impacted = blast_resp.json()["impacted_services"]
    if not impacted:
        print(f"No downstream dependencies for {service_name}.")
        return 0
    print(f"Downstream blast radius for {service_name}:")
    for item in impacted:
        print(f"  depth {item['depth']}: {item['name']} ({item['tier']})")
    return 0


def _cmd_ingest_dir(base_url: str, directory: Path, author: str) -> int:
    if not directory.is_dir():
        print(f"Directory not found: {directory}", file=sys.stderr)
        return 1

    files = sorted(
        p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )
    if not files:
        print(f"No .md or .txt files found in {directory}")
        return 0

    for path in files:
        content = path.read_text(encoding="utf-8", errors="replace").strip()
        if not content:
            continue
        resp = httpx.post(
            f"{base_url}/v1/documents/ingest",
            json={
                "title": path.stem,
                "raw_content": content[:200_000],
                "author": author,
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        body = resp.json()
        state = "DEDUPLICATED" if body["deduplicated"] else body["doc_type"]
        print(f"[{state}] {path.name} -> {body['document_id']}")
    return 0


def main() -> None:
    """User-friendly CLI for interacting with a running ArchVault server."""
    parser = argparse.ArgumentParser(prog="archvault", description="ArchVault Terminal CLI")
    parser.add_argument("--url", default=DEFAULT_BASE_URL, help="ArchVault API base URL")
    sub = parser.add_subparsers(dest="command", required=True)

    p_search = sub.add_parser("search", help="Search documents")
    p_search.add_argument("query", help="Search query")

    sub.add_parser("hotspots", help="Show service hotspots table")

    p_blast = sub.add_parser("blast-radius", help="Show downstream blast radius for a service")
    p_blast.add_argument("service", help="Service name (e.g. api-gateway)")

    p_ingest = sub.add_parser("ingest-dir", help="Bulk ingest .md/.txt files from a directory")
    p_ingest.add_argument("path", type=Path, help="Folder containing .md or .txt files")
    p_ingest.add_argument("--author", default="cli@archvault.dev", help="Author email")

    args = parser.parse_args()
    try:
        if args.command == "search":
            code = _cmd_search(args.url, args.query)
        elif args.command == "hotspots":
            code = _cmd_hotspots(args.url)
        elif args.command == "blast-radius":
            code = _cmd_blast_radius(args.url, args.service)
        elif args.command == "ingest-dir":
            code = _cmd_ingest_dir(args.url, args.path, args.author)
        else:
            code = 1
    except httpx.ConnectError:
        print(
            f"Could not connect to {args.url}. Start the server with: make dev",
            file=sys.stderr,
        )
        sys.exit(1)
    except httpx.HTTPStatusError as exc:
        print(f"API error ({exc.response.status_code}): {exc.response.text}", file=sys.stderr)
        sys.exit(1)
    sys.exit(code)


if __name__ == "__main__":
    main()
