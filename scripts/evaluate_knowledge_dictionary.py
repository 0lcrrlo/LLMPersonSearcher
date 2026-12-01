import argparse
import json
import sqlite3
import time
from pathlib import Path
from typing import Dict, Iterable

from person_searcher.query.knowledge_resolver import (
    OllamaFashionTermResolver,
)
from person_searcher.storage.knowledge_dictionary import KnowledgeDictionary


EVALUATION_TERMS = (
    {
        "term": "크롭톱",
        "canonical_name": "crop_top",
        "category": "upper_body",
        "kind": "outerwear-like",
    },
    {
        "term": "버뮤다 팬츠",
        "canonical_name": "bermuda_shorts",
        "category": "lower_body",
        "kind": "new compound",
    },
    {
        "term": "하이웨이스트 팬츠",
        "canonical_name": "high_waist_pants",
        "category": "lower_body",
        "kind": "new compound",
    },
    {
        "term": "오버핏 아우터",
        "canonical_name": "oversized_outerwear",
        "category": "outerwear",
        "kind": "style + garment",
    },
    {
        "term": "크로셰 가방",
        "canonical_name": "crochet_bag",
        "category": "bag",
        "kind": "material + garment",
    },
    {
        "term": "와이드 팬츠",
        "canonical_name": "wide_pants",
        "category": "lower_body",
        "kind": "style + garment",
    },
    {"term":"슬림핏 팬츠","canonical_name":"slim_fit_pants","category":"lower_body","kind":"style + garment"},
    {"term":"테크웨어 점퍼","canonical_name":"techwear_jacket","category":"outerwear","kind":"style + garment"},
    {"term":"후드 집업","canonical_name":"hooded_zip_up","category":"outerwear","kind":"compound"},
    {"term":"가죽 재킷","canonical_name":"leather_jacket","category":"outerwear","kind":"material + garment"},
    {"term":"카고 팬츠","canonical_name":"cargo_pants","category":"lower_body","kind":"compound"},
    {"term":"플레어 스커트","canonical_name":"flared_skirt","category":"lower_body","kind":"compound"},
    {"term":"미니 스커트","canonical_name":"mini_skirt","category":"lower_body","kind":"compound"},
    {"term":"롱 스커트","canonical_name":"long_skirt","category":"lower_body","kind":"compound"},
    {"term":"니트 스웨터","canonical_name":"knit_sweater","category":"upper_body","kind":"material + garment"},
    {"term":"후드 티셔츠","canonical_name":"hooded_t_shirt","category":"upper_body","kind":"compound"},
    {"term":"폴로 티셔츠","canonical_name":"polo_shirt","category":"upper_body","kind":"compound"},
    {"term":"보디수트","canonical_name":"bodysuit","category":"upper_body","kind":"new term"},
    {"term":"크롭 셔츠","canonical_name":"crop_shirt","category":"upper_body","kind":"style + garment"},
    {"term":"오버사이즈 셔츠","canonical_name":"oversized_shirt","category":"upper_body","kind":"style + garment"},
    {"term":"맨투맨","canonical_name":"sweatshirt","category":"upper_body","kind":"loanword"},
    {"term":"트렌치코트","canonical_name":"trench_coat","category":"outerwear","kind":"loanword"},
    {"term":"숏패딩","canonical_name":"short_puffer","category":"outerwear","kind":"compound"},
    {"term":"롱패딩","canonical_name":"long_puffer","category":"outerwear","kind":"compound"},
    {"term":"크로스백","canonical_name":"cross_body_bag","category":"bag","kind":"compound"},
    {"term":"메신저백","canonical_name":"messenger_bag","category":"bag","kind":"loanword"},
    {"term":"토트백","canonical_name":"tote_bag","category":"bag","kind":"loanword"},
    {"term":"숄더백","canonical_name":"shoulder_bag","category":"bag","kind":"loanword"},
    {"term":"슬립온","canonical_name":"slip_on_shoes","category":"shoes","kind":"loanword"},
    {"term":"하이탑 스니커즈","canonical_name":"high_top_sneakers","category":"shoes","kind":"compound"},
)


def mapping_metrics(
    expected: Iterable[Dict[str, str]],
    predicted: Iterable[Dict[str, object]],
) -> Dict[str, float | int]:
    expected_rows = list(expected)
    predicted_rows = list(predicted)
    true_positive = 0
    false_positive = 0
    false_negative = 0
    for ground_truth, result in zip(expected_rows, predicted_rows):
        if (
            result["learning_status"] == "verified"
            and result["canonical_name"] == ground_truth["canonical_name"]
            and result["category"] == ground_truth["category"]
        ):
            true_positive += 1
        elif result["learning_status"] == "verified":
            false_positive += 1
        else:
            false_negative += 1
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / len(expected_rows)
        if expected_rows
        else 0.0
    )
    wrong_learning = false_positive
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "wrong_learning": wrong_learning,
    }


def inspect_cctv_coverage(database: Path) -> Dict[str, object]:
    if not database.exists():
        return {"available": False}
    with sqlite3.connect(database) as connection:
        detection_count = connection.execute(
            "SELECT COUNT(*) FROM person_detection"
        ).fetchone()[0]
        attribute_count = connection.execute(
            "SELECT COUNT(*) FROM person_attribute"
        ).fetchone()[0]
        connected = connection.execute(
            """
            SELECT COUNT(DISTINCT pa.detection_id)
            FROM person_attribute AS pa
            JOIN person_detection AS pd ON pd.id = pa.detection_id
            """
        ).fetchone()[0]
        sample = connection.execute(
            """
            SELECT pd.id, pd.category, pd.video_id, pd.frame_number,
                   pd.crop_path
            FROM person_detection AS pd
            ORDER BY pd.id
            LIMIT 5
            """
        ).fetchall()
        crop_paths = [str(row[4]) for row in sample]
        existing_crop_count = sum(
            Path(path).exists()
            for path in crop_paths
        )
    return {
        "available": True,
        "detection_count": detection_count,
        "attribute_count": attribute_count,
        "connected_detection_count": connected,
        "sample_crop_count": len(crop_paths),
        "existing_sample_crop_count": existing_crop_count,
        "sample_detection_ids": [int(row[0]) for row in sample],
        "note": "person_attribute values are manual demo labels, not image-model ground truth.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cross-validate knowledge dictionary thresholds."
    )
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("artifacts/search.db"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/knowledge_dictionary_evaluation.json"),
    )
    args = parser.parse_args()
    if args.runs <= 0:
        parser.error("--runs must be greater than zero.")

    thresholds = (0.7, 0.8, 0.9, 0.95)
    threshold_results = []
    for threshold in thresholds:
        run_results = []
        for run in range(1, args.runs + 1):
            run_database = Path(
                f"artifacts/knowledge-eval-{threshold:.2f}-run-{run}.db"
            )
            dictionary = KnowledgeDictionary(run_database)
            dictionary.initialize()
            resolver = OllamaFashionTermResolver(
                dictionary,
                model=args.model,
                threshold=threshold,
            )
            predictions = []
            llm_calls = 0
            cache_hits = 0
            elapsed_values = []
            for ground_truth in EVALUATION_TERMS:
                started = time.perf_counter()
                first = resolver.resolve(ground_truth["term"])
                elapsed_values.append(time.perf_counter() - started)
                if not first["cache_hit"]:
                    llm_calls += 1

                started = time.perf_counter()
                second = resolver.resolve(ground_truth["term"])
                elapsed_values.append(time.perf_counter() - started)
                if second["cache_hit"]:
                    cache_hits += 1
                predictions.append(second)
            metrics = mapping_metrics(EVALUATION_TERMS, predictions)
            metrics.update(
                {
                    "run": run,
                    "llm_calls": llm_calls,
                    "cache_hits": cache_hits,
                    "mean_latency_ms": round(
                        sum(elapsed_values) / len(elapsed_values) * 1000,
                        2,
                    ),
                }
            )
            run_results.append(metrics)

        aggregate = {
            "threshold": threshold,
            "runs": args.runs,
            "precision_mean": round(
                sum(row["precision"] for row in run_results) / args.runs,
                4,
            ),
            "recall_mean": round(
                sum(row["recall"] for row in run_results) / args.runs,
                4,
            ),
            "wrong_learning_mean": round(
                sum(row["wrong_learning"] for row in run_results) / args.runs,
                2,
            ),
            "llm_calls_mean": round(
                sum(row["llm_calls"] for row in run_results) / args.runs,
                2,
            ),
            "cache_hits_mean": round(
                sum(row["cache_hits"] for row in run_results) / args.runs,
                2,
            ),
            "latency_ms_mean": round(
                sum(row["mean_latency_ms"] for row in run_results) / args.runs,
                2,
            ),
            "run_details": run_results,
        }
        threshold_results.append(aggregate)

    baseline_predictions = [
        {
            "canonical_name": "",
            "category": "",
            "learning_status": "rejected",
        }
        for _ in EVALUATION_TERMS
    ]
    baseline_metrics = mapping_metrics(
        EVALUATION_TERMS,
        baseline_predictions,
    )
    report = {
        "model": args.model,
        "evaluation_terms": EVALUATION_TERMS,
        "baseline_fixed_schema": baseline_metrics,
        "threshold_results": threshold_results,
        "cctv": inspect_cctv_coverage(args.database),
        "interpretation": {
            "precision": "Among verified mappings, how many were correct.",
            "recall": "How many expected terms were correctly verified.",
            "wrong_learning": "Verified mappings that did not match the ground truth.",
            "cache_hit": "Second lookup after the same term was resolved.",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nreport={args.output}")


if __name__ == "__main__":
    main()
