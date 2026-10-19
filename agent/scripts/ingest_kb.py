#!/usr/bin/env python3
"""Ingest markdown files into the SuperSupport knowledge base.

Examples:
  python scripts/ingest_kb.py ../data/about.md ../data/pricing.md
  python scripts/ingest_kb.py --all-data
  python scripts/ingest_kb.py ../data/features.md \\
      --page-name features \\
      --description "Overview of ..."
"""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv

AGENT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = AGENT_ROOT.parent
sys.path.insert(0, str(AGENT_ROOT))
load_dotenv(AGENT_ROOT / ".env")

from kb.ingestor import Ingestor  # noqa: E402
from kb.models import Chunk  # noqa: E402


def _ingest_one(
    ingestor: Ingestor,
    path: Path,
    *,
    page_name: str | None,
    page_description: str | None,
) -> list[Chunk]:
    text, base_meta = ingestor.parse_md(path)
    if page_name:
        base_meta["page_name"] = page_name
    if page_description:
        base_meta["page_description"] = page_description
    raw = ingestor.chunk(text, name=path.name)
    overlapped = ingestor.overlap_chunks(raw)
    stored: list[Chunk] = []
    for i, body in enumerate(overlapped):
        meta = {
            **base_meta,
            "chunk_index": i,
            "chunk_count": len(overlapped),
        }
        ch = Chunk(text=body, metadata=meta, chunk_id=str(uuid.uuid4()))
        stored.append(ingestor.embed_chunk_with_metadata(ch))
    return stored


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest markdown into OpenSearch KB")
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Markdown file paths to ingest",
    )
    parser.add_argument(
        "--all-data",
        action="store_true",
        help="Ingest all *.md under repo data/ (except none)",
    )
    parser.add_argument(
        "--page-name",
        default=None,
        help="Override page_name metadata (single-file ingest)",
    )
    parser.add_argument(
        "--description",
        default=None,
        help="Override page_description metadata (single-file ingest)",
    )
    args = parser.parse_args()

    paths: list[Path] = list(args.paths)
    if args.all_data:
        data_dir = REPO_ROOT / "data"
        paths.extend(sorted(data_dir.glob("*.md")))
    if not paths:
        parser.error("Provide paths or --all-data")

    if (args.page_name or args.description) and len(paths) != 1:
        parser.error("--page-name/--description require exactly one path")

    for p in paths:
        if not p.is_file():
            parser.error(f"Not a file: {p}")

    ingestor = Ingestor()
    ingestor._embedder.ensure_ready()
    chunks: list[Chunk] = []
    for p in paths:
        chunks.extend(
            _ingest_one(
                ingestor,
                p,
                page_name=args.page_name,
                page_description=args.description,
            )
        )
    print(f"Ingested {len(chunks)} chunks from {len(paths)} file(s)")
    by_page: dict[str, int] = {}
    for c in chunks:
        by_page[c.page_name] = by_page.get(c.page_name, 0) + 1
    for name, n in sorted(by_page.items()):
        print(f"  {name}: {n}")
    if chunks:
        print(f"description: {chunks[0].page_description}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
