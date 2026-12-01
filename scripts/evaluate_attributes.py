"""Score an attribute extractor against hand labels (eval/attribute_labels.json).

  PYTHONPATH=src python scripts/evaluate_attributes.py --database artifacts/eval.db \
      --source vlm:qwen2.5vl:7b --source clip_zero_shot

Per source it reports upper/lower color and type accuracy, bag presence
precision/recall, per-crop exact match, and how well the stored confidence
(c_p) separates right from wrong predictions (accuracy by c_p bin, AUROC).
A missing prediction counts as wrong.  Crops marked "unusable" are skipped.
"""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from person_searcher.domain.fashion_graph import FashionConceptGraph

GRAPH = FashionConceptGraph()
OUTER = {"jacket", "coat", "padded_coat", "anorak"}
BINS = ((0.0, 0.5), (0.5, 0.75), (0.75, 1.01))


def predictions(database: Path, source: str) -> Dict[str, Dict[str, dict]]:
    with closing(sqlite3.connect(database)) as connection:
        rows = connection.execute(
            "SELECT d.crop_path, a.category, a.color, a.item_type, a.confidence "
            "FROM person_attribute a JOIN person_detection d ON d.id = a.detection_id "
            "WHERE a.source = ?",
            (source,),
        ).fetchall()
    by_crop: Dict[str, Dict[str, dict]] = {}
    for crop_path, category, color, item_type, confidence in rows:
        slot = "upper" if category in {"upper_body", "outerwear"} else "lower" if category == "lower_body" else category
        entry = {"color": color or "", "item_type": item_type or "", "confidence": confidence}
        current = by_crop.setdefault(Path(crop_path).as_posix(), {}).get(slot)
        if current is None or (confidence or 0) > (current["confidence"] or 0):
            by_crop[Path(crop_path).as_posix()][slot] = entry
    return by_crop


def type_match(gold: str, predicted: str) -> Tuple[bool, bool]:
    """(strict, lenient): lenient accepts an is-a neighbour (coat~padded_coat)."""

    if gold == predicted:
        return True, True
    if not gold or not predicted:
        return False, False
    return False, GRAPH.type_similarity(gold, predicted) > 0


def auroc(pairs: List[Tuple[float, bool]]) -> Optional[float]:
    positives = [score for score, ok in pairs if ok]
    negatives = [score for score, ok in pairs if not ok]
    if not positives or not negatives:
        return None
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in positives for n in negatives)
    return round(wins / (len(positives) * len(negatives)), 4)


def rate(values: List[bool]) -> Optional[float]:
    return round(sum(values) / len(values), 4) if values else None


def evaluate(labels: Dict[str, dict], predicted: Dict[str, Dict[str, dict]]) -> Dict[str, object]:
    fields: Dict[str, List[bool]] = {key: [] for key in (
        "upper_color", "upper_type", "upper_type_lenient", "lower_color", "lower_type",
        "lower_type_lenient", "bag_type", "upper_color_answered", "lower_color_answered",
        "upper_color_coverage", "lower_color_coverage")}
    exact: List[bool] = []
    calibration: List[Tuple[float, bool]] = []
    bag_tp = bag_fp = bag_fn = 0
    used = 0
    for key, gold in labels.items():
        if gold.get("unusable"):
            continue
        used += 1
        pred = predicted.get(key, {})
        crop_ok = True
        for slot in ("upper", "lower"):
            gold_color, gold_type = gold.get(f"{slot}_color", ""), gold.get(f"{slot}_type", "")
            entry = pred.get(slot)
            slot_ok = True
            if gold_color:
                ok = bool(entry) and entry["color"] == gold_color
                fields[f"{slot}_color"].append(ok)
                answered = bool(entry) and bool(entry["color"]) and entry["color"] != "unknown"
                fields[f"{slot}_color_coverage"].append(answered)
                if answered:
                    fields[f"{slot}_color_answered"].append(ok)
                slot_ok &= ok
            if gold_type:
                strict, lenient = type_match(gold_type, entry["item_type"]) if entry else (False, False)
                fields[f"{slot}_type"].append(strict)
                fields[f"{slot}_type_lenient"].append(lenient)
                slot_ok &= strict
            if entry is not None and (gold_color or gold_type):
                calibration.append((float(entry["confidence"] or 0.0), slot_ok))
            crop_ok &= slot_ok
        gold_bag = gold.get("bag", "none") or "none"
        pred_bag = pred.get("bag")
        if gold_bag != "none" and pred_bag:
            bag_tp += 1
            fields["bag_type"].append(pred_bag["item_type"] == gold_bag)
        elif gold_bag != "none":
            bag_fn += 1
            crop_ok = False
        elif pred_bag:
            bag_fp += 1
            crop_ok = False
        exact.append(crop_ok)

    by_bin = {}
    for low, high in BINS:
        subset = [ok for score, ok in calibration if low <= score < high]
        by_bin[f"{low:.2f}-{min(high, 1.0):.2f}"] = {"n": len(subset), "accuracy": rate(subset)}
    return {
        "labeled_crops": used,
        **{key: rate(values) for key, values in fields.items()},
        "bag_precision": round(bag_tp / (bag_tp + bag_fp), 4) if bag_tp + bag_fp else None,
        "bag_recall": round(bag_tp / (bag_tp + bag_fn), 4) if bag_tp + bag_fn else None,
        "crop_exact_match": rate(exact),
        "confidence_bins": by_bin,
        "confidence_auroc": auroc(calibration),
    }


def majority_baseline(labels: Dict[str, dict]) -> Dict[str, Optional[float]]:
    """Accuracy of always answering the most frequent label (e.g. 'black')."""

    usable = [gold for gold in labels.values() if not gold.get("unusable")]
    result: Dict[str, Optional[float]] = {}
    for field in ("upper_color", "upper_type", "lower_color", "lower_type"):
        values = [gold.get(field, "") for gold in usable if gold.get(field, "")]
        if values:
            top = max(set(values), key=values.count)
            result[field] = round(values.count(top) / len(values), 4)
            result[f"{field}_majority"] = top
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=Path("artifacts/eval.db"))
    parser.add_argument("--labels", type=Path, default=Path("eval/attribute_labels_final.json"))
    parser.add_argument("--source", action="append", required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/attribute_evaluation.json"))
    args = parser.parse_args()

    labels = json.loads(args.labels.read_text(encoding="utf-8"))["labels"]
    labels = {Path(key).as_posix(): value for key, value in labels.items()}
    report = {source: evaluate(labels, predictions(args.database, source)) for source in args.source}
    report["majority_baseline"] = majority_baseline(labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    keys = ["upper_color", "upper_color_answered", "upper_color_coverage", "upper_type",
            "upper_type_lenient", "lower_color", "lower_color_answered", "lower_color_coverage", "lower_type",
            "bag_precision", "bag_recall", "crop_exact_match", "confidence_auroc"]
    print(f"{'source':<24}" + "".join(f"{key[:14]:>15}" for key in keys))
    for source in args.source:
        values = report[source]
        print(f"{source:<24}" + "".join(f"{str(values[key]):>15}" for key in keys))
    print(f"majority baseline: {report['majority_baseline']}")
    for source in args.source:
        print(f"{source} accuracy by c_p: {report[source]['confidence_bins']}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
