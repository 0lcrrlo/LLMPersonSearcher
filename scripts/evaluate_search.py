"""Search evaluation over several labeled sets, with per-field c_p calibration.

  PYTHONPATH=src python scripts/evaluate_search.py                       # development (dev + old test)
  PYTHONPATH=src python scripts/evaluate_search.py --targets test2 ...   # new held-out set

Gallery = union of the given manifests.  Targets = usable crops of the
``--targets`` label sets; queries are generated from their labels (clean +
witness, seed 13).  Calibration of c_p is fitted on labeled crops that are
*not* the query's target: 2-fold cross-fitting when the targets are also the
calibration data, otherwise all of ``--calibrate-on``.
"""

import argparse
import json
import random
import sqlite3
import sys
import zlib
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_real_search import build_gallery, expected_rank, generate  # noqa: E402
from evaluate_test_set import metrics, paired  # noqa: E402

from person_searcher.retrieval import ExecutorConfig, GraphSearchExecutor  # noqa: E402
from person_searcher.retrieval.calibration import PerceptionCalibration, field_key  # noqa: E402

SOURCES = ("vlm:qwen2.5vl:7b", "vlm-cues:qwen2.5vl:7b")
NO_FILTER = 9.0
SETS = {
    "dev": ("artifacts/labeling/manifest.json", ["eval/attribute_labels_final.json", "eval/attribute_labels_extra.json"]),
    "test": ("artifacts/labeling_test/manifest.json", ["eval/attribute_labels_test.json"]),
    "test2": ("artifacts/labeling_test2/manifest.json", ["eval/attribute_labels_test2.json"]),
}


def load_set(name):
    manifest, label_files = SETS[name]
    labels = {}
    for path in label_files:
        for key, value in json.loads(Path(path).read_text(encoding="utf-8"))["labels"].items():
            labels.setdefault(Path(key).as_posix(), {}).update(value)
    return Path(manifest), labels


def observations(executor, labels, key_to_id):
    """(field key, raw c_p, hit) for every extracted value that has a label."""

    ids = [key_to_id[k] for k, v in labels.items() if k in key_to_id and not v.get("unusable")]
    rows_by_id = executor._attributes_for(ids)
    out = []
    for key, gold in labels.items():
        if gold.get("unusable") or key not in key_to_id:
            continue
        for row in rows_by_id.get(key_to_id[key], []):
            category, raw = str(row["category"]), float(row["confidence"] if row["confidence"] is not None else 1.0)
            region = field_key(category, "x").split(".")[0]
            truth = {
                ("upper", "color"): gold.get("upper_color"), ("upper", "item_type"): gold.get("upper_type"),
                ("lower", "color"): gold.get("lower_color"), ("lower", "item_type"): gold.get("lower_type"),
                ("shoes", "color"): gold.get("shoes_color"), ("upper_pattern", "item_type"): gold.get("upper_pattern"),
            }
            for attribute in ("color", "item_type"):
                label = truth.get((region, attribute))
                if label and row[attribute]:
                    out.append((field_key(category, attribute), raw, row[attribute] == label, key))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=Path("artifacts/eval.db"))
    parser.add_argument("--gallery-sets", nargs="+", default=["dev", "test"])
    parser.add_argument("--targets", nargs="+", default=["dev", "test"])
    parser.add_argument("--calibrate-on", nargs="+", default=["dev", "test"])
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--output", type=Path, default=Path("artifacts/search_dev_v2.json"))
    args = parser.parse_args()

    manifests, labels = [], {}
    for name in sorted(set(args.gallery_sets) | set(args.targets) | set(args.calibrate_on)):
        manifest, set_labels = load_set(name)
        manifests.append(manifest)
        labels[name] = set_labels
    union = Path("artifacts/search_gallery_manifest.json")
    entries = {}
    for name in args.gallery_sets:
        for entry in json.loads(SETS[name][0] and Path(SETS[name][0]).read_text(encoding="utf-8")):
            entries[int(entry["detection_id"])] = entry
    union.write_text(json.dumps(list(entries.values())), encoding="utf-8")
    gallery = Path("artifacts/search_gallery.db")
    size = len(build_gallery(args.database, union, gallery))
    with closing(sqlite3.connect(gallery)) as connection:
        key_to_id = {Path(p).as_posix(): i for i, p in connection.execute("SELECT id, crop_path FROM person_detection")}

    probe = GraphSearchExecutor(gallery, config=ExecutorConfig(attribute_source=SOURCES))
    calib_labels = {k: v for name in args.calibrate_on for k, v in labels[name].items()}
    obs = observations(probe, calib_labels, key_to_id)
    target_keys = {k for name in args.targets for k, v in labels[name].items() if not v.get("unusable") and k in key_to_id}
    cross_fit = bool(target_keys & set(calib_labels))
    fold = lambda key: zlib.crc32(key.encode("utf-8")) % 2
    if cross_fit:
        calibrations = {f: PerceptionCalibration.fit((k, r, h) for k, r, h, key in obs if fold(key) != f) for f in (0, 1)}
    else:
        whole = PerceptionCalibration.fit((k, r, h) for k, r, h, _ in obs)
        calibrations = {0: whole, 1: whole}
    report = {"gallery": size, "targets": args.targets, "cross_fit": cross_fit,
              "calibration": {f: c.to_dict() for f, c in calibrations.items()}, "results": {}, "paired": {},
              "per_query_ranks": {}}
    print(f"gallery {size}; targets {len(target_keys)}; cross-fit {cross_fit}")
    print("calibration (fold 0):", json.dumps(calibrations[0].to_dict()))

    rng = random.Random(args.seed)
    queries = []
    all_targets = {k: v for name in args.targets for k, v in labels[name].items()}
    for key, gold in sorted(all_targets.items(), key=lambda kv: kv[1]["detection_id"]):
        if key not in target_keys:
            continue
        for variant in ("clean", "witness"):
            queries.append({"key": key, "target": key_to_id[key], "variant": variant,
                            "graph": generate(gold, rng, witness=variant == "witness")[1]})

    soft = dict(hard_threshold=NO_FILTER, unknown_as_prior=True, attribute_source=SOURCES)
    configs = {
        "all-score, no confidence": dict(soft, use_speaker=False, use_perception=False),
        "all-score + c_s + c_p (raw)": dict(soft),
        "all-score + c_s + c_p (calibrated)": dict(soft, calibrated=True),
        "all-score + c_p (calibrated)": dict(soft, use_speaker=False, calibrated=True),
    }
    for name, config in configs.items():
        calibrated = config.pop("calibrated", False)
        executors = {f: GraphSearchExecutor(gallery, config=ExecutorConfig(
            **config, perception_calibration=calibrations[f] if calibrated else None)) for f in (0, 1)}
        ranks = [expected_rank(executors[fold(q["key"])].search(q["graph"], limit=size).results, q["target"])
                 for q in queries]
        report["results"][name] = metrics(ranks, size)
        report["per_query_ranks"][name] = ranks
    base = report["per_query_ranks"]["all-score + c_s + c_p (raw)"]
    for name in configs:
        if name != "all-score + c_s + c_p (raw)":
            report["paired"][name] = paired(base, report["per_query_ranks"][name], size)

    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    keys = ["R@1", "R@5", "R@5_ci95", "R@10", "MRR", "inspection_mean", "inspection_median"]
    print(f"\n{len(queries)} queries")
    print(f"{'setting':<38}" + "".join(f"{k:>18}" for k in keys))
    for name, values in report["results"].items():
        print(f"{name:<38}" + "".join(f"{str(values[k]):>18}" for k in keys))
    print("paired vs raw c_p:")
    for name, values in report["paired"].items():
        print(f"  {name:<36} {json.dumps(values)}")


if __name__ == "__main__":
    main()
