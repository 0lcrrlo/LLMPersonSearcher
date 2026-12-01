import argparse
import json
import sqlite3
import time
from pathlib import Path

from person_searcher.query.translation import translate_fashion_query
from person_searcher.vision.multimodal import (
    EmbeddingCache,
    OpenCLIPEmbedder,
    rank_multimodal,
)
from person_searcher.vision.reid import ColorHistogramEmbedder, cosine_similarity


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run CLIP plus color-Re-ID hybrid ranking on CCTV crops."
    )
    parser.add_argument(
        "query",
        nargs="?",
        default="파란 상의에 검은 하의를 입은 사람",
    )
    parser.add_argument("--database", type=Path, default=Path("artifacts/search.db"))
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--clip-weight", type=float, default=0.35)
    parser.add_argument("--reid-weight", type=float, default=0.15)
    parser.add_argument("--sql-weight", type=float, default=0.50)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.limit <= 0:
        parser.error("--limit must be greater than zero.")
    if min(args.clip_weight, args.reid_weight, args.sql_weight) < 0:
        parser.error("weights must not be negative.")
    if sum((args.clip_weight, args.reid_weight, args.sql_weight)) <= 0:
        parser.error("at least one weight must be positive.")

    english_query = translate_fashion_query(args.query)
    started = time.perf_counter()
    embedder = OpenCLIPEmbedder(device="cpu")
    cache = EmbeddingCache(args.database)
    cache.initialize()
    with sqlite3.connect(args.database) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT id, split, event_class, video_id, frame_number,
                   category, crop_path
            FROM person_detection
            ORDER BY id
            LIMIT ?
            """,
            (args.limit,),
        ).fetchall()
    candidates = [dict(row) for row in rows]
    attribute_rows = {}
    with sqlite3.connect(args.database) as connection:
        for detection_id, category, color, item_type in connection.execute(
            """
            SELECT detection_id, category, color, item_type
            FROM person_attribute
            """
        ):
            attribute_rows.setdefault(detection_id, []).append(
                {
                    "category": category,
                    "color": color,
                    "item_type": item_type,
                }
            )
    exact_ids = {
        detection_id
        for detection_id, attributes in attribute_rows.items()
        if any(
            attribute["category"] == "upper_body"
            and attribute["color"] == "blue"
            for attribute in attributes
        )
        and any(
            attribute["category"] == "lower_body"
            and attribute["color"] == "black"
            for attribute in attributes
        )
    }

    ranked = rank_multimodal(
        english_query,
        candidates,
        embedder,
        cache,
        model_name="ViT-B-32-laion2b",
    )
    reid_embedder = ColorHistogramEmbedder()
    reid_reference = None
    if args.reference is not None and args.reference.is_file():
        reid_reference = reid_embedder.embed(args.reference)

    hybrid = []
    total_weight = args.clip_weight + args.reid_weight + args.sql_weight
    for candidate in ranked:
        reid_similarity = 0.0
        crop_path = Path(str(candidate["crop_path"]))
        if reid_reference is not None and crop_path.is_file():
            reid_similarity = cosine_similarity(
                reid_reference,
                reid_embedder.embed(crop_path),
            )
        multimodal_similarity = float(candidate["multimodal_similarity"])
        exact_match = candidate["id"] in exact_ids
        sql_score = 1.0 if exact_match else 0.0
        hybrid_similarity = (
            sql_score * args.sql_weight
            + multimodal_similarity * args.clip_weight
            + reid_similarity * args.reid_weight
        ) / total_weight
        hybrid.append({
            **candidate,
            "reid_similarity": round(reid_similarity, 6),
            "hybrid_similarity": round(hybrid_similarity, 6),
        })
    hybrid.sort(
        key=lambda result: float(result["hybrid_similarity"]),
        reverse=True,
    )
    elapsed = time.perf_counter() - started

    print("[1] Korean query")
    print(args.query)
    print("\n[2] English CLIP prompt")
    print(english_query)
    print("\n[3] Hybrid ranking")
    print(json.dumps(hybrid, ensure_ascii=False, indent=2))
    print(f"\nCandidates={len(hybrid)} elapsed={elapsed:.3f}s")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "korean_query": args.query,
            "english_clip_prompt": english_query,
            "weights": {
                "sql": args.sql_weight,
                "clip": args.clip_weight,
                "reid": args.reid_weight,
            },
            "elapsed_seconds": round(elapsed, 3),
            "ranked": hybrid,
        }
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"report={args.output}")


if __name__ == "__main__":
    main()
