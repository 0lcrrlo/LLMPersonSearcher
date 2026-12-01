"""Where do the retrieval failures come from?

  PYTHONPATH=src python scripts/diagnose_failures.py

Runs the same 212 queries (seed 13) on two galleries built from the same 150
crops: extracted VLM attributes (the real system) and human labels (perfect
extraction).  Each query is put in one bucket:

  hit            - target in top 5 with VLM attributes
  witness_error  - the query itself contradicts the label (generated memory error)
  extraction     - top 5 with labels, not with VLM attributes  (extractor's fault)
      .excluded  - removed by a hard filter
      .ranked    - kept but outscored
  ambiguous      - not top 5 even with labels: too many people match the query
                   (the description is not discriminative)

It also reports, per bucket, the size of the tie group at the target's score
and which extracted field disagreed with the label.
"""

import argparse
import json
import random
import shutil
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_clarification import write_gt_attributes  # noqa: E402
from evaluate_real_search import build_gallery, expected_rank, generate  # noqa: E402

from person_searcher.retrieval import ExecutorConfig, GraphSearchExecutor  # noqa: E402

OUTER = {"jacket", "coat", "padded_coat", "anorak"}


def witness_error(graph, gold) -> list:
    errors = []
    for item in graph.items:
        if item.category in ("outerwear", "upper_body"):
            slot = "upper"
        elif item.category == "lower_body":
            slot = "lower"
        elif item.category == "bag":
            has_bag = (gold.get("bag") or "none") != "none"
            if item.polarity == "negative" and has_bag:
                errors.append("bag_negated")
            continue
        else:
            continue
        truth = gold.get(f"{slot}_color")
        if item.polarity == "positive" and item.colors and truth and truth not in item.colors:
            errors.append(f"{slot}_color")
    return errors


def extracted_errors(rows, gold) -> list:
    """Fields where the extracted attribute disagrees with the human label."""

    errors = []
    by_cat = defaultdict(list)
    for row in rows:
        by_cat[row["category"]].append(row)
    upper = by_cat["outerwear"] + by_cat["upper_body"]
    if gold.get("upper_color") and not any(r["color"] == gold["upper_color"] for r in upper):
        errors.append("upper_color")
    if gold.get("lower_color") and not any(r["color"] == gold["lower_color"] for r in by_cat["lower_body"]):
        errors.append("lower_color")
    has_bag = (gold.get("bag") or "none") != "none"
    if has_bag != bool(by_cat["bag"]):
        errors.append("bag_missed" if has_bag else "bag_hallucinated")
    return errors


def ranking(executor, graph, target, size):
    outcome = executor.search(graph, limit=size)
    rank = expected_rank(outcome.results, target)
    tie = None
    if rank is not None:
        score = next(r["score"] for r in outcome.results if int(r["id"]) == target)
        tie = sum(1 for r in outcome.results if r["score"] == score)
    return rank, tie, len(outcome.results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=Path("artifacts/eval.db"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/labeling/manifest.json"))
    parser.add_argument("--labels", type=Path, default=Path("eval/attribute_labels_final.json"))
    parser.add_argument("--extra-labels", type=Path, default=Path("eval/attribute_labels_extra.json"))
    parser.add_argument("--sources", nargs="+", default=["vlm:qwen2.5vl:7b", "vlm-cues:qwen2.5vl:7b"])
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--unknown-as-prior", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("artifacts/failure_diagnosis.json"))
    args = parser.parse_args()

    vlm_db, gt_db = Path("artifacts/diag_vlm.db"), Path("artifacts/diag_gt.db")
    ids = build_gallery(args.database, args.manifest, vlm_db)
    shutil.copyfile(vlm_db, gt_db)
    write_gt_attributes(gt_db, args.labels, args.extra_labels)
    vlm = GraphSearchExecutor(vlm_db, config=ExecutorConfig(attribute_source=tuple(args.sources),
                                                                 unknown_as_prior=args.unknown_as_prior))
    gt = GraphSearchExecutor(gt_db, config=ExecutorConfig(attribute_source=("gt",)))

    labels = {Path(k).as_posix(): v for k, v in json.loads(args.labels.read_text(encoding="utf-8"))["labels"].items()}
    rng = random.Random(args.seed)
    buckets = Counter()
    detail = defaultdict(list)
    field_errors = Counter()
    rows = []
    for key, gold in sorted(labels.items(), key=lambda kv: kv[1]["detection_id"]):
        if gold.get("unusable"):
            continue
        target = int(gold["detection_id"])
        for variant in ("clean", "witness"):
            text, graph = generate(gold, rng, witness=variant == "witness")
            r_vlm, tie_vlm, n_vlm = ranking(vlm, graph, target, len(ids))
            r_gt, tie_gt, n_gt = ranking(gt, graph, target, len(ids))
            w_err = witness_error(graph, gold)
            x_err = extracted_errors(vlm._attributes_for([target]).get(target, []), gold)
            if r_vlm is not None and r_vlm <= args.k:
                bucket = "hit"
            elif w_err:
                bucket = "witness_error"
            elif r_gt is not None and r_gt <= args.k:
                bucket = "extraction.excluded" if r_vlm is None else "extraction.ranked"
                field_errors.update(x_err or ["(none: others outscored)"])
            else:
                bucket = "ambiguous"
            buckets[bucket] += 1
            detail[bucket].append({"tie_vlm": tie_vlm, "tie_gt": tie_gt, "n_vlm": n_vlm, "n_gt": n_gt})
            rows.append({"key": key, "variant": variant, "text": text, "rank_vlm": r_vlm, "rank_gt": r_gt,
                         "tie_vlm": tie_vlm, "tie_gt": tie_gt, "witness_errors": w_err,
                         "extraction_errors": x_err, "bucket": bucket})

    n = len(rows)
    print(f"{n} queries, gallery {len(ids)}, k = {args.k}\n")
    print(f"{'bucket':<22}{'count':>6}{'share':>8}{'tie@target VLM':>16}{'tie@target GT':>15}{'results VLM':>13}")
    for bucket in ("hit", "witness_error", "extraction.excluded", "extraction.ranked", "ambiguous"):
        d = detail[bucket]
        med = lambda key: median([x[key] for x in d if x[key] is not None]) if any(x[key] is not None for x in d) else "-"
        print(f"{bucket:<22}{buckets[bucket]:>6}{buckets[bucket] / n:>8.2f}{str(med('tie_vlm')):>16}"
              f"{str(med('tie_gt')):>15}{str(med('n_vlm')):>13}")
    print(f"\nextracted fields wrong in extraction-bucket queries: {dict(field_errors)}")
    for variant in ("clean", "witness"):
        sub = [r for r in rows if r["variant"] == variant]
        hit = lambda key: sum(1 for r in sub if r[key] is not None and r[key] <= args.k) / len(sub)
        print(f"{variant:<8} R@{args.k} VLM {hit('rank_vlm'):.2f}  labels {hit('rank_gt'):.2f}")
    all_hit = lambda key: sum(1 for r in rows if r[key] is not None and r[key] <= args.k) / n
    print(f"all      R@{args.k} VLM {all_hit('rank_vlm'):.2f}  labels {all_hit('rank_gt'):.2f}")
    args.output.write_text(json.dumps({"buckets": buckets, "field_errors": field_errors, "rows": rows},
                                      ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
