"""E4: do clarifying questions help, and does reliability-aware selection help more?

  PYTHONPATH=src python scripts/evaluate_clarification.py --turns 2

Same gallery and label-generated queries as E3-real (oracle graphs).  After
the first search the system may ask up to ``--turns`` questions.  A simulated
witness answers from the adjudicated human labels: "don't know" with
probability 0.15, correct with probability r_f (the field's witness
reliability), otherwise a random wrong value; wrong answers are hedged more
often.  Answer noise is seeded per (query, field, turn), so every policy sees
the same witness behaviour for the same question.

Policies: none | random | perfect (plain information gain) | reliable (ours).
Metrics per turn: R@5, R@10, MRR, inspection cost (expected rank of the
target = photos the operator must look at), identity-level R@5 (any crop of
the same global_id counts).
"""

import argparse
import json
import random
import sqlite3
import sys
import zlib
from contextlib import closing
from pathlib import Path
from statistics import mean, median
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_real_search import build_gallery, expected_rank, generate  # noqa: E402

from person_searcher.retrieval import ExecutorConfig, GraphSearchExecutor  # noqa: E402
from person_searcher.retrieval.clarify import DEFAULT_FIELDS, ClarificationPlanner, ClarifyField  # noqa: E402

CUE_FIELDS = {"hat", "shoes_color", "upper_pattern"}


def gold_value(field: ClarifyField, base: dict, extra: Optional[dict]) -> Optional[str]:
    if field.name == "bag":
        return "yes" if (base.get("bag") or "none") != "none" else "no"
    if field.name in CUE_FIELDS:
        if extra is None:
            return None
        if field.name == "hat":
            return "yes" if (extra.get("hat") or "none") != "none" else "no"
        return extra.get(field.name) or None
    key = {"lower_type": "lower_type", "upper_kind": "upper_type",
           "upper_color": "upper_color", "lower_color": "lower_color"}[field.name]
    return base.get(key) or None


def simulate_answer(field: ClarifyField, truth: Optional[str], rng: random.Random, reliability: float):
    """Returns (answer or None, speaker certainty)."""

    if truth is None or rng.random() < 0.15:
        return None, 0.9
    if rng.random() < reliability:
        return truth, (0.6 if rng.random() < 0.2 else 0.9)
    wrong = [value for value in field.domain if value != truth]
    return rng.choice(wrong), (0.6 if rng.random() < 0.5 else 0.9)


OUTER_TYPES = {"jacket", "coat", "padded_coat", "anorak"}


def write_gt_attributes(gallery: Path, labels_path: Path, extra_path: Path) -> None:
    """Human labels as attribute rows (source 'gt', confidence 1.0)."""

    def load(path):
        if not path.exists():
            return {}
        return {Path(k).as_posix(): v for k, v in json.loads(path.read_text(encoding="utf-8"))["labels"].items()}

    base, extra = load(labels_path), load(extra_path)
    with closing(sqlite3.connect(gallery)) as connection:
        ids = dict((Path(path).as_posix(), i) for i, path in connection.execute("SELECT id, crop_path FROM person_detection"))
        rows = []
        for key, gold in base.items():
            if gold.get("unusable") or key not in ids:
                continue
            i = ids[key]
            upper_type = gold.get("upper_type") or None
            if gold.get("upper_color") or upper_type:
                category = "outerwear" if upper_type in OUTER_TYPES else "upper_body"
                rows.append((i, "clothing", category, gold.get("upper_color") or None, upper_type))
            if gold.get("lower_color") or gold.get("lower_type"):
                rows.append((i, "clothing", "lower_body", gold.get("lower_color") or None, gold.get("lower_type") or None))
            if (gold.get("bag") or "none") != "none":
                rows.append((i, "accessories", "bag", gold.get("bag_color") or None, gold.get("bag")))
            cue = extra.get(key)
            if cue:
                if cue.get("upper_pattern"):
                    rows.append((i, "clothing", "upper_pattern", None, cue["upper_pattern"]))
                if cue.get("shoes_color"):
                    rows.append((i, "accessories", "shoes", cue["shoes_color"], "shoes"))
                if (cue.get("hat") or "none") != "none":
                    rows.append((i, "accessories", "hat", cue.get("hat_color") or None, cue["hat"]))
        connection.executemany(
            "INSERT INTO person_attribute (detection_id, attribute_group, category, color, item_type, confidence, source) "
            "VALUES (?, ?, ?, ?, ?, 1.0, 'gt')",
            rows,
        )
        connection.commit()


def calibrate(planner_fields, executor, labels, extra, keys, key_to_id) -> Dict[str, float]:
    """Extractor accuracy per field on the given labeled crops (calibration fold)."""

    probe = ClarificationPlanner(executor, fields=planner_fields)
    rows = executor._attributes_for([key_to_id[k] for k in keys if k in key_to_id])
    reliability = {}
    for field in planner_fields:
        hits = []
        for key in keys:
            if key not in key_to_id:
                continue
            truth = gold_value(field, labels[key], extra.get(key))
            if truth is None:
                continue
            value, _ = probe.candidate_value(field, rows.get(key_to_id[key], []))
            if value is None:
                continue
            hits.append(value == truth)
        reliability[field.name] = round(sum(hits) / len(hits), 4) if len(hits) >= 5 else 1.0
    return reliability


def stable_rng(*parts) -> random.Random:
    return random.Random(zlib.crc32("|".join(map(str, parts)).encode("utf-8")))


def best_rank(results, targets: set) -> Optional[float]:
    ranks = [r for r in (expected_rank(results, t) for t in targets) if r is not None]
    return min(ranks) if ranks else None


def summarize(ranks: List[Optional[float]], identity: List[Optional[float]], asked: int) -> Dict[str, float]:
    n = len(ranks)
    hit = lambda values, k: sum(1 for r in values if r is not None and r <= k) / n
    found = [r for r in ranks if r is not None]
    return {
        "n": n,
        "R@5": round(hit(ranks, 5), 4),
        "R@10": round(hit(ranks, 10), 4),
        "MRR": round(sum(1 / r for r in found) / n, 4),
        "inspection_mean": round(mean(found), 2) if found else None,
        "inspection_median": round(median(found), 2) if found else None,
        "target_excluded": round(sum(r is None for r in ranks) / n, 4),
        "identity_R@5": round(hit(identity, 5), 4),
        "questions_per_query": round(asked / n, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=Path("artifacts/eval.db"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/labeling/manifest.json"))
    parser.add_argument("--labels", type=Path, default=Path("eval/attribute_labels_final.json"))
    parser.add_argument("--extra-labels", type=Path, default=Path("eval/attribute_labels_extra.json"))
    parser.add_argument("--sources", nargs="+", default=["vlm:qwen2.5vl:7b", "vlm-cues:qwen2.5vl:7b"])
    parser.add_argument("--turns", type=int, default=2)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--sim-reliability", type=float,
                        help="simulate every witness answer with this reliability (robustness check)")
    parser.add_argument("--reliability-weighted-answers", action="store_true",
                        help="weight an answer edge by c_s x r_f, so answers about fields witnesses "
                             "recall poorly become soft scores instead of hard filters")
    parser.add_argument("--gt-gallery", action="store_true",
                        help="replace extracted attributes with the human labels (c_p = 1): "
                             "isolates the question strategy from extraction errors")
    parser.add_argument("--all-score", action="store_true",
                        help="soft execution: no condition is a filter; unreadable values score the base rate")
    parser.add_argument("--clip-tiebreak", action="store_true",
                        help="final system: order equal attribute scores by CLIP similarity")
    parser.add_argument("--output", type=Path, default=Path("artifacts/clarification_evaluation.json"))
    args = parser.parse_args()

    gallery = Path("artifacts/clarify_gallery.db")
    gallery_ids = build_gallery(args.database, args.manifest, gallery)
    if args.gt_gallery:
        write_gt_attributes(gallery, args.labels, args.extra_labels)
        args.sources = ["gt"]
    with closing(sqlite3.connect(gallery)) as connection:
        identity = dict(connection.execute("SELECT id, global_id FROM person_detection").fetchall())
        available = {
            row[0] for row in connection.execute(
                f"SELECT DISTINCT source FROM person_attribute WHERE source IN ({','.join('?' * len(args.sources))})",
                args.sources,
            )
        }
    labels = {Path(k).as_posix(): v for k, v in json.loads(args.labels.read_text(encoding="utf-8"))["labels"].items()}
    extra = {}
    if args.extra_labels.exists():
        extra = {Path(k).as_posix(): v for k, v in
                 json.loads(args.extra_labels.read_text(encoding="utf-8"))["labels"].items()}
    use_cues = bool(extra) and (args.gt_gallery or any(source.startswith("vlm-cues") for source in available))
    fields = [f for f in DEFAULT_FIELDS if use_cues or f.name not in CUE_FIELDS]
    print(f"gallery {len(gallery_ids)}; sources {sorted(available)}; "
          f"fields {[f.name for f in fields]}{'' if use_cues else ' (cue fields off: labels or extraction missing)'}")

    rng = random.Random(args.seed)
    queries = []
    for key, gold in sorted(labels.items(), key=lambda kv: kv[1]["detection_id"]):
        if gold.get("unusable"):
            continue
        target = int(gold["detection_id"])
        for variant in ("clean", "witness"):
            text, graph = generate(gold, rng, witness=variant == "witness")
            same_person = {i for i, g in identity.items() if g and g == identity.get(target)} | {target}
            queries.append({"key": key, "target": target, "identity": same_person,
                            "variant": variant, "text": text, "graph": graph})

    soft = dict(hard_threshold=9.0, unknown_as_prior=True) if args.all_score else {}
    if args.clip_tiebreak:
        from person_searcher.vision.multimodal import EmbeddingCache, OpenCLIPEmbedder

        cache = EmbeddingCache(gallery)
        cache.initialize()
        executor = GraphSearchExecutor(
            gallery,
            config=ExecutorConfig(attribute_source=tuple(available), clip_mode="tiebreak", **soft),
            embedder=OpenCLIPEmbedder(device="cpu"),
            embedding_cache=cache,
        )
    else:
        executor = GraphSearchExecutor(gallery, config=ExecutorConfig(attribute_source=tuple(available), **soft))
    policies = ["none", "random", "perfect", "reliable", "reliable_calibrated"]

    # 2-fold calibration: field accuracy measured on the other half of the crops.
    with closing(sqlite3.connect(gallery)) as connection:
        key_to_id = {Path(path).as_posix(): i for i, path in connection.execute("SELECT id, crop_path FROM person_detection")}
    usable_keys = sorted(k for k, v in labels.items() if not v.get("unusable"))
    fold_of = {k: zlib.crc32(k.encode("utf-8")) % 2 for k in usable_keys}
    calibration = {
        fold: calibrate(fields, executor, labels, extra, [k for k in usable_keys if fold_of[k] != fold], key_to_id)
        for fold in (0, 1)
    }
    print(f"camera reliability per fold: {json.dumps(calibration)}")
    report: Dict[str, object] = {
        "turns": args.turns, "fields": [f.name for f in fields], "sim_reliability": args.sim_reliability,
        "reliability_weighted_answers": args.reliability_weighted_answers,
        "clip_tiebreak": args.clip_tiebreak, "all_score": args.all_score,
        "results": {}, "asked_fields": {}, "camera_reliability_folds": calibration,
    }
    traces = {policy: {turn: ([], []) for turn in range(args.turns + 1)} for policy in policies}
    asked_count = {policy: 0 for policy in policies}
    asked_fields = {policy: {} for policy in policies}
    for qi, query in enumerate(queries):
        for policy in policies:
            graph = query["graph"]
            outcome = executor.search(graph, limit=len(gallery_ids))
            traces[policy][0][0].append(best_rank(outcome.results, {query["target"]}))
            traces[policy][0][1].append(best_rank(outcome.results, query["identity"]))
            planner = None if policy == "none" else ClarificationPlanner(
                executor, fields=fields,
                policy="reliable" if policy == "reliable_calibrated" else policy,
                camera_reliability=calibration[fold_of[query["key"]]] if policy == "reliable_calibrated" else None,
                seed=zlib.crc32(f"{qi}".encode()))
            for turn in range(1, args.turns + 1):
                choice = planner.choose(graph, outcome) if planner else None
                if choice is not None:
                    truth = gold_value(choice.field, labels[query["key"]], extra.get(query["key"]))
                    reliability = args.sim_reliability or choice.field.witness_reliability
                    answer, certainty = simulate_answer(
                        choice.field, truth, stable_rng(args.seed, qi, choice.field.name, turn), reliability)
                    if args.reliability_weighted_answers:
                        # answer edge weight = c_s x r_f (witness reliability plays the role of c_k)
                        certainty = round(certainty * choice.field.witness_reliability, 4)
                    graph = ClarificationPlanner.apply_answer(graph, choice.field, answer, speaker_certainty=certainty)
                    outcome = executor.search(graph, limit=len(gallery_ids))
                    asked_count[policy] += 1
                    asked_fields[policy][choice.field.name] = asked_fields[policy].get(choice.field.name, 0) + 1
                traces[policy][turn][0].append(best_rank(outcome.results, {query["target"]}))
                traces[policy][turn][1].append(best_rank(outcome.results, query["identity"]))
        if (qi + 1) % 40 == 0:
            print(f"{qi + 1}/{len(queries)} queries", flush=True)

    for policy in policies:
        report["results"][policy] = {
            f"turn{turn}": summarize(*traces[policy][turn], asked_count[policy] if turn == args.turns else 0)
            for turn in range(args.turns + 1)
        }
    report["asked_fields"] = asked_fields
    # Per-query best rank (None = not retrieved) for paired significance tests.
    report["per_query_ranks"] = {
        policy: {f"turn{turn}": traces[policy][turn][0] for turn in range(args.turns + 1)} for policy in policies
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    keys = ["R@5", "R@10", "MRR", "inspection_mean", "inspection_median", "identity_R@5"]
    print(f"\n{'policy':<10}{'turn':>6}" + "".join(f"{key:>18}" for key in keys))
    for policy in policies:
        for turn in range(args.turns + 1):
            values = report["results"][policy][f"turn{turn}"]
            print(f"{policy:<10}{turn:>6}" + "".join(f"{str(values[key]):>18}" for key in keys))
    print(f"asked fields: {json.dumps(asked_fields, ensure_ascii=False)}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
