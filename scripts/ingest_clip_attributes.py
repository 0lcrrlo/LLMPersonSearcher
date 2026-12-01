import argparse
import json
import sqlite3
import time
from pathlib import Path

from person_searcher.storage.sqlite import SQLiteStore
from person_searcher.vision.clip_attributes import CLIPZeroShotAttributeExtractor
from person_searcher.vision.multimodal import OpenCLIPEmbedder


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract temporary person clothing attributes with CLIP zero-shot."
    )
    parser.add_argument("--database", type=Path, default=Path("artifacts/search.db"))
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--detection-id", type=int)
    parser.add_argument("--confidence", type=float, default=0.20)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/clip_attribute_report.json"),
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if not args.database.exists():
        parser.error(f"Database does not exist: {args.database}")
    if args.limit <= 0:
        parser.error("--limit must be greater than zero.")
    if not 0.0 <= args.confidence <= 1.0:
        parser.error("--confidence must be between 0 and 1.")

    with sqlite3.connect(args.database) as connection:
        connection.row_factory = sqlite3.Row
        if args.detection_id is not None:
            rows = connection.execute(
                """
                SELECT id, crop_path
                FROM person_detection
                WHERE id = ?
                """,
                (args.detection_id,),
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT id, crop_path
                FROM person_detection
                ORDER BY id
                LIMIT ?
                """,
                (args.limit,),
            ).fetchall()

    extractor = CLIPZeroShotAttributeExtractor(
        OpenCLIPEmbedder(device=args.device),
        confidence_threshold=args.confidence,
    )
    store = SQLiteStore(args.database)
    store.initialize()

    details = []
    saved_attributes = 0
    started = time.perf_counter()
    for row in rows:
        detection_id = int(row["id"])
        crop_path = Path(str(row["crop_path"]))
        try:
            attributes = extractor.extract(detection_id, crop_path)
            store.add_attributes(attributes)
            saved_attributes += len(attributes)
            details.append(
                {
                    "detection_id": detection_id,
                    "crop_path": str(crop_path),
                    "status": "SUCCESS",
                    "attributes": [
                        attribute.model_dump()
                        for attribute in attributes
                    ],
                }
            )
        except Exception as exc:
            details.append(
                {
                    "detection_id": detection_id,
                    "crop_path": str(crop_path),
                    "status": "FAILED",
                    "error": str(exc),
                }
            )

    elapsed = time.perf_counter() - started
    success_count = sum(detail["status"] == "SUCCESS" for detail in details)
    report = {
        "method": "clip_zero_shot",
        "device": args.device,
        "confidence_threshold": args.confidence,
        "processed": len(details),
        "success": success_count,
        "failed": len(details) - success_count,
        "saved_attributes": saved_attributes,
        "elapsed_seconds": round(elapsed, 3),
        "details": details,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"report={args.output}")


if __name__ == "__main__":
    main()
