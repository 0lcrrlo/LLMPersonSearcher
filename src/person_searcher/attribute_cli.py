"""CLI for extracting attributes from person crops already stored in SQLite."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Sequence

from person_searcher.attribute_extraction import AttributeExtractionService
from person_searcher.vision.attributes import OllamaVisionAttributeExtractor


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract searchable attributes from already indexed person crops using Ollama vision."
    )
    parser.add_argument("--database", type=Path, default=Path("artifacts/search.db"))
    parser.add_argument("--model", required=True, help="Installed Ollama vision model name")
    parser.add_argument("--split", help="Process only one dataset split")
    parser.add_argument("--event-class", help="Process only one event class")
    parser.add_argument("--video-id", help="Process only one source video ID")
    parser.add_argument("--limit", type=int, help="Maximum detections to inspect")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reprocess crops and replace only this model's previous output",
    )
    parser.add_argument("--json", action="store_true", help="Print a JSON summary")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be greater than zero")

    try:
        extractor = OllamaVisionAttributeExtractor(model=args.model)
        service = AttributeExtractionService(args.database, extractor)
        report = service.run(
            model=args.model,
            split=args.split,
            event_class=args.event_class,
            video_id=args.video_id,
            limit=args.limit,
            force=args.force,
        )
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(
            "Attribute extraction: "
            f"processed {report['processed_count']}, "
            f"skipped {report['skipped_count']}, "
            f"failed {report['failed_count']}"
        )
        for error in report["errors"]:
            print(f"Detection {error['detection_id']}: {error['error']}")
    return 1 if report["failed_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
