"""Extract clothing attributes from stored person crops into person_attribute.

  PYTHONPATH=src python scripts/ingest_attributes.py --database artifacts/search.db --limit 10

Backends:
  vlm   (default) local Ollama VLM, c_p = self-consistency agreement
  clip  OpenCLIP zero-shot on upper/lower halves (baseline)

Detections that already have rows from the selected source are skipped, so a
re-run never duplicates rows (use --overwrite to replace them).  A failed crop
is recorded and the batch continues.
"""

import argparse
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from statistics import mean
from typing import Dict, List

from person_searcher.storage.sqlite import SQLiteStore


def build_extractor(args):
    if args.backend in ("vlm", "vlm-cues", "vlm-person"):
        from person_searcher.vision.vlm_attributes import (
            VLMAttributeExtractor,
            VLMCueExtractor,
            VLMPersonExtractor,
        )

        extractor_class = {"vlm-cues": VLMCueExtractor, "vlm-person": VLMPersonExtractor}.get(
            args.backend, VLMAttributeExtractor)
        extractor = extractor_class(
            model=args.model,
            samples=args.samples,
            confidence_threshold=args.confidence,
        )
        return extractor, extractor.source, extractor.extract_with_details
    from person_searcher.vision.clip_attributes import CLIPZeroShotAttributeExtractor
    from person_searcher.vision.multimodal import OpenCLIPEmbedder

    extractor = CLIPZeroShotAttributeExtractor(
        OpenCLIPEmbedder(device=args.device), confidence_threshold=args.confidence
    )

    def run(detection_id: int, crop_path: Path):
        started = time.perf_counter()
        attributes = extractor.extract(detection_id, crop_path)
        return type("Details", (), {
            "attributes": attributes, "samples": [], "agreement": {}, "llm_calls": 0,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        })()

    return extractor, "clip_zero_shot", run


def select_detections(connection, source: str, args) -> List[Dict[str, object]]:
    connection.row_factory = sqlite3.Row
    if args.detection_id is not None:
        rows = connection.execute(
            "SELECT id, crop_path FROM person_detection WHERE id = ?", (args.detection_id,)
        ).fetchall()
        if not rows:
            raise SystemExit(f"Detection {args.detection_id} does not exist.")
        return [dict(row) for row in rows]
    query = "SELECT id, crop_path FROM person_detection AS d"
    params: List[object] = []
    clauses: List[str] = []
    if not args.overwrite:
        clauses.append("NOT EXISTS (SELECT 1 FROM person_attribute AS a "
                       "WHERE a.detection_id = d.id AND a.source = ?)")
        params.append(source)
    if args.manifest:
        ids = [int(entry["detection_id"]) for entry in json.loads(args.manifest.read_text(encoding="utf-8"))]
        clauses.append(f"d.id IN ({', '.join('?' for _ in ids)})")
        params.extend(ids)
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY id"
    if args.limit:
        query += " LIMIT ?"
        params.append(args.limit)
    return [dict(row) for row in connection.execute(query, params).fetchall()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=Path("artifacts/search.db"))
    parser.add_argument("--backend", choices=["vlm", "vlm-cues", "vlm-person", "clip"], default="vlm")
    parser.add_argument("--model", default="qwen2.5vl:3b")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--confidence", type=float, default=0.0, help="minimum c_p to save")
    parser.add_argument("--limit", type=int, default=10, help="0 = all pending detections")
    parser.add_argument("--detection-id", type=int)
    parser.add_argument("--manifest", type=Path, help="JSON list with detection_id entries to process")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu", help="CLIP device (cpu/cuda); Ollama picks its own")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be >= 0")
    if not args.database.exists():
        parser.error(f"Database does not exist: {args.database}")

    store = SQLiteStore(args.database)
    store.initialize()
    _, source, extract = build_extractor(args)
    with closing(sqlite3.connect(args.database)) as connection:
        detections = select_detections(connection, source, args)

    details_log, failures, latencies = [], [], []
    extracted = saved = 0
    started = time.perf_counter()
    for index, detection in enumerate(detections, start=1):
        crop_path = Path(str(detection["crop_path"]))
        try:
            details = extract(int(detection["id"]), crop_path)
        except (FileNotFoundError, ValueError, OSError) as exc:
            failures.append({"detection_id": detection["id"], "crop_path": str(crop_path), "error": str(exc)})
            print(f"[{index}/{len(detections)}] #{detection['id']} FAILED: {exc}", flush=True)
            continue
        with closing(sqlite3.connect(args.database)) as connection:
            if args.overwrite:
                connection.execute(
                    "DELETE FROM person_attribute WHERE detection_id = ? AND source = ?",
                    (detection["id"], source),
                )
                connection.commit()
        store.add_attributes(details.attributes)
        with closing(sqlite3.connect(args.database)) as connection:
            saved_now = connection.execute(
                "SELECT COUNT(*) FROM person_attribute WHERE detection_id = ? AND source = ?",
                (detection["id"], source),
            ).fetchone()[0]
        extracted += len(details.attributes)
        saved += saved_now
        latencies.append(details.latency_ms)
        summary = ", ".join(
            f"{a.category}:{a.color or '?'}/{a.item_type or '?'}({a.confidence:.2f})"
            for a in details.attributes
        )
        print(
            f"[{index}/{len(detections)}] #{detection['id']} {details.llm_calls} calls "
            f"{details.latency_ms / 1000:.1f}s  {summary}",
            flush=True,
        )
        details_log.append(
            {
                "detection_id": detection["id"],
                "crop_path": str(crop_path),
                "attributes": [a.model_dump() for a in details.attributes],
                "agreement": details.agreement,
                "samples": details.samples,
                "llm_calls": details.llm_calls,
                "latency_ms": details.latency_ms,
            }
        )

    elapsed = time.perf_counter() - started
    processed = len(detections) - len(failures)
    report = {
        "backend": args.backend,
        "source": source,
        "samples": args.samples,
        "confidence_threshold": args.confidence,
        "processed": processed,
        "failed": len(failures),
        "extracted_attributes": extracted,
        "saved_attributes": saved,
        "latency_ms_mean": round(mean(latencies), 1) if latencies else None,
        "throughput_per_minute": round(processed / elapsed * 60, 2) if elapsed > 0 else None,
        "failures": failures,
        "details": details_log,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nProcessed {processed} detections")
    print(f"Extracted {extracted} clothing attributes")
    print(f"Saved {saved} attributes")
    print(f"Failed {len(failures)} detections")
    if latencies:
        print(f"Mean latency {report['latency_ms_mean'] / 1000:.1f}s per crop, "
              f"{report['throughput_per_minute']} crops/min")
    if args.output:
        print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
