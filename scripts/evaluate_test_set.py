"""Final, one-shot evaluation on the held-out test set (frozen design, 2026-11-21).

  PYTHONPATH=src python scripts/evaluate_test_set.py

Frozen before this script was first run:
* gallery   = development crops (150) + test crops (100) = 250, VLM attributes
              (vlm + vlm-cues, qwen2.5vl:7b); targets = usable test crops only;
* queries   = label-generated (clean + witness, seed 13) for every usable test
              target, plus the 40 human-written queries parsed by the
              constraint-graph parser (graphs from artifacts/human_parser_evaluation.json);
* system    = all-score execution with c_s and c_p, unknown values score the
              base rate, CLIP tiebreak; clarification policy reliable +
              camera reliability calibrated on all development labels; 1 question
              is the main result, 2 reported as well;
* baselines = CLIP only, flat SQL, flat SQL + relaxation, confidence routing,
              all-score with/without confidences;
* stats     = bootstrap 95% CI, paired McNemar / bootstrap against the system
              without questions.
Inspection cost counts a target that was filtered out as the full gallery size.
"""

import argparse
import json
import random
import sqlite3
import sys
import zlib
from contextlib import closing
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_clarification import calibrate, gold_value, simulate_answer, stable_rng  # noqa: E402
from evaluate_real_search import build_gallery, clip_prompt, expected_rank, generate  # noqa: E402
from significance import bootstrap, mcnemar  # noqa: E402

from person_searcher.domain.constraint_graph import ConstraintGraph  # noqa: E402
from person_searcher.retrieval import ExecutorConfig, GraphSearchExecutor  # noqa: E402
from person_searcher.retrieval.clarify import DEFAULT_FIELDS, ClarificationPlanner  # noqa: E402

NO_FILTER = 9.0
SOURCES = ("vlm:qwen2.5vl:7b", "vlm-cues:qwen2.5vl:7b")
GRID = {
    "all-filter (flat SQL)": dict(legacy_all_hard=True, use_perception=False, use_relaxation=False),
    "all-filter + relaxation": dict(legacy_all_hard=True, use_perception=False),
    "routing c_s + c_p (previous design)": dict(unknown_as_prior=True),
    "all-score, no confidence": dict(hard_threshold=NO_FILTER, use_speaker=False, use_perception=False,
                                     unknown_as_prior=True),
    "all-score + c_s": dict(hard_threshold=NO_FILTER, use_perception=False, unknown_as_prior=True),
    "all-score + c_p": dict(hard_threshold=NO_FILTER, use_speaker=False, unknown_as_prior=True),
    "all-score + c_s + c_p": dict(hard_threshold=NO_FILTER, unknown_as_prior=True),
}
FINAL = dict(hard_threshold=NO_FILTER, unknown_as_prior=True, clip_mode="tiebreak")
POLICIES = ["none", "random", "perfect", "reliable", "reliable_calibrated"]


def load_labels(path: Path) -> dict:
    return {Path(k).as_posix(): v for k, v in json.loads(path.read_text(encoding="utf-8"))["labels"].items()}


def metrics(ranks, size):
    n = len(ranks)
    hit5 = [1 if r is not None and r <= 5 else 0 for r in ranks]
    rng = random.Random(0)
    means = sorted(sum(hit5[rng.randrange(n)] for _ in range(n)) / n for _ in range(2000))
    cost = [r if r is not None else float(size) for r in ranks]
    return {
        "n": n,
        "R@1": round(sum(1 for r in ranks if r is not None and r <= 1) / n, 4),
        "R@5": round(sum(hit5) / n, 4), "R@5_ci95": [round(means[50], 4), round(means[1949], 4)],
        "R@10": round(sum(1 for r in ranks if r is not None and r <= 10) / n, 4),
        "MRR": round(sum(1 / r for r in ranks if r) / n, 4),
        "inspection_mean": round(sum(cost) / n, 2), "inspection_median": round(median(cost), 2),
        "excluded": round(sum(r is None for r in ranks) / n, 4),
    }


def paired(base, other, size):
    hit = lambda rs, k: [r is not None and r <= k for r in rs]
    out = {}
    for k in (5, 10):
        gained, lost, p = mcnemar(hit(base, k), hit(other, k))
        out[f"R@{k}"] = {"gained": gained, "lost": lost, "p": round(p, 4)}
    cost = lambda r: r if r is not None else float(size)
    diff, low, high, p = bootstrap([cost(b) - cost(a) for a, b in zip(base, other)])
    out["inspection"] = {"diff": round(diff, 2), "ci95": [round(low, 2), round(high, 2)], "p": round(p, 4)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=Path("artifacts/eval.db"))
    parser.add_argument("--dev-manifest", type=Path, default=Path("artifacts/labeling/manifest.json"))
    parser.add_argument("--test-manifest", type=Path, default=Path("artifacts/labeling_test/manifest.json"))
    parser.add_argument("--dev-labels", type=Path, default=Path("eval/attribute_labels_final.json"))
    parser.add_argument("--dev-extra", type=Path, default=Path("eval/attribute_labels_extra.json"))
    parser.add_argument("--test-labels", type=Path, default=Path("eval/attribute_labels_test.json"))
    parser.add_argument("--human-queries", type=Path, default=Path("eval/human_graph_queries.json"))
    parser.add_argument("--human-parses", type=Path, default=Path("artifacts/human_parser_evaluation.json"))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--turns", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("artifacts/test_set_evaluation.json"))
    args = parser.parse_args()

    manifest = Path("artifacts/test_gallery_manifest.json")
    manifest.write_text(json.dumps(
        json.loads(args.dev_manifest.read_text(encoding="utf-8"))
        + json.loads(args.test_manifest.read_text(encoding="utf-8"))), encoding="utf-8")
    gallery = Path("artifacts/test_gallery.db")
    gallery_ids = build_gallery(args.database, manifest, gallery)
    size = len(gallery_ids)
    with closing(sqlite3.connect(gallery)) as connection:
        key_to_id = {Path(p).as_posix(): i for i, p in connection.execute("SELECT id, crop_path FROM person_detection")}

    dev_labels, dev_extra, test_labels = load_labels(args.dev_labels), load_labels(args.dev_extra), load_labels(args.test_labels)

    # ---------------------------------------------------------------- queries
    rng = random.Random(args.seed)
    synthetic = []
    for key, gold in sorted(test_labels.items(), key=lambda kv: kv[1]["detection_id"]):
        if gold.get("unusable"):
            continue
        for variant in ("clean", "witness"):
            synthetic.append({"key": key, "target": int(gold["detection_id"]), "variant": variant,
                              "graph": generate(gold, rng, witness=variant == "witness")[1]})
    parses = {r["id"]: r for r in json.loads(args.human_parses.read_text(encoding="utf-8"))["records"]}
    human = []
    for query in json.loads(args.human_queries.read_text(encoding="utf-8"))["queries"]:
        record = parses.get(query["id"], {})
        if "graph" in record:
            human.append({"key": Path(query["crop_path"]).as_posix(), "target": int(query["detection_id"]),
                          "variant": query["type"], "graph": ConstraintGraph.model_validate(record["graph"])})
    print(f"gallery {size}; synthetic queries {len(synthetic)} ({len(synthetic) // 2} targets); human queries {len(human)}")
    sets = {"synthetic": synthetic, "human": human}
    report = {"gallery": size, "frozen": __doc__, "grid": {}, "clip_only": {}, "final": {}, "paired": {},
              "per_query_ranks": {}}

    # ------------------------------------------------------------- baselines
    for name, overrides in GRID.items():
        executor = GraphSearchExecutor(gallery, config=ExecutorConfig(attribute_source=SOURCES, **overrides))
        for set_name, queries in sets.items():
            ranks = [expected_rank(executor.search(q["graph"], limit=size).results, q["target"]) for q in queries]
            report["grid"].setdefault(set_name, {})[name] = metrics(ranks, size)
            report["per_query_ranks"].setdefault(set_name, {})[name] = ranks
        print(f"grid {name}: synthetic R@5 {report['grid']['synthetic'][name]['R@5']}", flush=True)

    from person_searcher.vision.multimodal import EmbeddingCache, OpenCLIPEmbedder
    from person_searcher.vision.reid import cosine_similarity

    embedder = OpenCLIPEmbedder(device="cpu")
    cache = EmbeddingCache(gallery)
    cache.initialize()
    with closing(sqlite3.connect(gallery)) as connection:
        crops = connection.execute("SELECT id, crop_path FROM person_detection").fetchall()
    images = {}
    for detection_id, crop_path in crops:
        vector = cache.get(Path(crop_path), "openclip")
        if vector is None:
            vector = embedder.embed_image(Path(crop_path))
            cache.put(Path(crop_path), vector, "openclip")
        images[int(detection_id)] = vector
    for set_name, queries in sets.items():
        ranks = []
        for q in queries:
            text = embedder.embed_text(clip_prompt(q["graph"]))
            scored = sorted(({"id": i, "score": round(cosine_similarity(text, v), 6)} for i, v in images.items()),
                            key=lambda row: (-row["score"], row["id"]))
            ranks.append(expected_rank(scored, q["target"]))
        report["clip_only"][set_name] = metrics(ranks, size)
        report["per_query_ranks"][set_name]["clip_only"] = ranks
    print(f"clip only: synthetic R@5 {report['clip_only']['synthetic']['R@5']}", flush=True)

    # -------------------------------------------- final system + clarification
    executor = GraphSearchExecutor(gallery, config=ExecutorConfig(attribute_source=SOURCES, **FINAL),
                                   embedder=embedder, embedding_cache=cache)
    fields = list(DEFAULT_FIELDS)
    dev_keys = sorted(k for k, v in dev_labels.items() if not v.get("unusable"))
    camera = calibrate(fields, executor, dev_labels, dev_extra, dev_keys, key_to_id)
    report["camera_reliability"] = camera
    print(f"camera reliability (development labels): {json.dumps(camera)}", flush=True)

    asked = {}
    for set_name, queries in sets.items():
        traces = {p: {t: [] for t in range(args.turns + 1)} for p in POLICIES}
        for qi, query in enumerate(queries):
            gold = test_labels[query["key"]]
            for policy in POLICIES:
                graph = query["graph"]
                outcome = executor.search(graph, limit=size)
                traces[policy][0].append(expected_rank(outcome.results, query["target"]))
                planner = None if policy == "none" else ClarificationPlanner(
                    executor, fields=fields, policy="reliable" if policy == "reliable_calibrated" else policy,
                    camera_reliability=camera if policy == "reliable_calibrated" else None,
                    seed=zlib.crc32(f"{set_name}{qi}".encode()))
                for turn in range(1, args.turns + 1):
                    choice = planner.choose(graph, outcome) if planner else None
                    if choice is not None:
                        truth = gold_value(choice.field, gold, gold)
                        answer, certainty = simulate_answer(
                            choice.field, truth, stable_rng(args.seed, set_name, qi, choice.field.name, turn),
                            choice.field.witness_reliability)
                        graph = ClarificationPlanner.apply_answer(graph, choice.field, answer, speaker_certainty=certainty)
                        outcome = executor.search(graph, limit=size)
                        counts = asked.setdefault(set_name, {}).setdefault(policy, {})
                        counts[choice.field.name] = counts.get(choice.field.name, 0) + 1
                    traces[policy][turn].append(expected_rank(outcome.results, query["target"]))
            if (qi + 1) % 40 == 0:
                print(f"{set_name} {qi + 1}/{len(queries)}", flush=True)
        base = traces["none"][0]
        for policy in POLICIES:
            for turn in range(args.turns + 1):
                if policy != "none" and turn == 0:
                    continue
                name = f"{policy} q{turn}"
                report["final"].setdefault(set_name, {})[name] = metrics(traces[policy][turn], size)
                report["per_query_ranks"][set_name][f"final {name}"] = traces[policy][turn]
                if turn > 0 and policy != "none":
                    report["paired"].setdefault(set_name, {})[name] = paired(base, traces[policy][turn], size)
    report["asked_fields"] = asked

    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    keys = ["R@1", "R@5", "R@5_ci95", "R@10", "MRR", "inspection_mean", "inspection_median", "excluded"]
    for set_name in sets:
        print(f"\n=== {set_name} (n={len(sets[set_name])}, gallery {size}) ===")
        print(f"{'setting':<38}" + "".join(f"{k:>18}" for k in keys))
        rows = {**report["grid"][set_name], "clip only": report["clip_only"][set_name],
                **{f"FINAL {k}": v for k, v in report["final"][set_name].items()}}
        for name, values in rows.items():
            print(f"{name:<38}" + "".join(f"{str(values[k]):>18}" for k in keys))
        print("paired vs FINAL none q0:")
        for name, values in report["paired"][set_name].items():
            print(f"  {name:<24} {json.dumps(values)}")
    print(f"asked fields: {json.dumps(asked)}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
