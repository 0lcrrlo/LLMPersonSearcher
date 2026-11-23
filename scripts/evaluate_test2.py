"""Second held-out evaluation (test2, Validation split) - frozen design, 2026-11-23.

  PYTHONPATH=src python scripts/evaluate_test2.py

Frozen before this script was first run (decisions in eval/RESULTS.md, development only):
* gallery   = dev (150) + old test (100) + test2 (100) = 350 crops; targets = usable test2 crops (87);
              attributes from qwen2.5vl:7b (vlm, vlm-cues, vlm-person);
* synthetic = label-generated clean + witness queries (seed 13) with the person phrase (seed 29);
              the same clothing text without it for the person ablation;
* human     = the 40 witness queries written on test2 crops (eval/human_graph_queries_test2.json),
              parsed by the constraint-graph parser (artifacts/parser_test2_human_asymmetric.json);
              the previous system uses the previous parser (symmetric fusion, no person nodes,
              artifacts/parser_test2_human_symmetric.json);
* NEW       = all-score, unknown -> base rate, c_s + c_p, person cues, IRRA (CUHK-PEDES) blended
              with the attribute score, a = 0.5;
* PREVIOUS  = the frozen system of the first test: all-score + c_s + c_p, ViT-B/32 tiebreak, no person cues;
* baselines = flat SQL (all-filter), ViT-B/32 only, FashionSigLIP only, IRRA only;
* ablations = NEW without person cues; NEW with IRRA as tiebreak; NEW attributes only;
* stats     = bootstrap 95% CI; paired McNemar on R@5 / bootstrap on inspection, NEW vs each.
Inspection cost counts a target that was filtered out as the full gallery size.
"""

import argparse
import json
import random
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_person_cues import CLOTHING_SOURCES, PERSON_SOURCE, SETS, load_labels  # noqa: E402
from evaluate_real_search import add_person, build_gallery, clip_prompt, expected_rank, generate  # noqa: E402
from evaluate_test_set import metrics, paired  # noqa: E402

from person_searcher.domain.constraint_graph import ConstraintGraph  # noqa: E402
from person_searcher.domain.vocabulary import PERSON_CATEGORIES  # noqa: E402
from person_searcher.retrieval import ExecutorConfig, GraphSearchExecutor  # noqa: E402
from person_searcher.vision.irra import make_embedder  # noqa: E402
from person_searcher.vision.multimodal import EmbeddingCache  # noqa: E402
from person_searcher.vision.reid import cosine_similarity  # noqa: E402

NO_FILTER = 9.0
ALL_SOURCES = CLOTHING_SOURCES + (PERSON_SOURCE,)
SCORE = dict(hard_threshold=NO_FILTER, unknown_as_prior=True)
MODELS = {"ViT-B/32": ("ViT-B-32", "laion2b_s34b_b79k"), "FashionSigLIP": ("hf-hub:Marqo/marqo-fashionSigLIP", None),
          "IRRA": ("irra", None)}


def without_person(graph: ConstraintGraph) -> ConstraintGraph:
    return ConstraintGraph(query=graph.query, relations=list(graph.relations),
                           items=[i for i in graph.items if i.category not in PERSON_CATEGORIES])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=Path("artifacts/eval.db"))
    parser.add_argument("--human-queries", type=Path, default=Path("eval/human_graph_queries_test2.json"))
    parser.add_argument("--new-parses", type=Path, default=Path("artifacts/parser_test2_human_asymmetric.json"))
    parser.add_argument("--old-parses", type=Path, default=Path("artifacts/parser_test2_human_symmetric.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/test2_evaluation.json"))
    args = parser.parse_args()

    entries, labels = {}, {}
    for name in ("dev", "test", "test2"):
        manifest, files = SETS[name]
        for entry in json.loads(Path(manifest).read_text(encoding="utf-8")):
            entries[int(entry["detection_id"])] = entry
        load_labels(files, labels)
    test2_keys = set(load_labels(SETS["test2"][1]))
    union = Path("artifacts/test2_gallery_manifest.json")
    union.write_text(json.dumps(list(entries.values())), encoding="utf-8")
    gallery = Path("artifacts/test2_gallery.db")
    size = len(build_gallery(args.database, union, gallery))
    with closing(sqlite3.connect(gallery)) as connection:
        crops = connection.execute("SELECT id, crop_path FROM person_detection").fetchall()
    key_to_id = {Path(p).as_posix(): i for i, p in crops}

    # ---------------------------------------------------------------- queries
    targets = sorted((labels[k]["detection_id"], k) for k in test2_keys
                     if not labels[k].get("unusable") and k in key_to_id)
    rng, person_rng = random.Random(13), random.Random(29)
    synthetic = []
    for _, key in targets:
        for variant in ("clean", "witness"):
            text, graph = generate(labels[key], rng, witness=variant == "witness")
            _, with_person = add_person(labels[key], text, graph, person_rng, variant == "witness")
            synthetic.append({"target": key_to_id[key], "new": with_person, "old": graph})
    new_parses = {r["id"]: r for r in json.loads(args.new_parses.read_text(encoding="utf-8"))["records"]}
    old_parses = {r["id"]: r for r in json.loads(args.old_parses.read_text(encoding="utf-8"))["records"]}
    human = []
    for query in json.loads(args.human_queries.read_text(encoding="utf-8"))["queries"]:
        new, old = new_parses.get(query["id"], {}), old_parses.get(query["id"], {})
        if "graph" in new and "graph" in old:
            human.append({"target": key_to_id[Path(query["crop_path"]).as_posix()],
                          "new": ConstraintGraph.model_validate(new["graph"]),
                          "old": without_person(ConstraintGraph.model_validate(old["graph"]))})
    for q in synthetic:
        q["new_no_person"] = q["old"]  # same clothing text without the person phrase
    for q in human:
        q["new_no_person"] = without_person(q["new"])
    sets = {"synthetic": synthetic, "human": human}
    print(f"gallery {size}; targets {len(targets)}; synthetic {len(synthetic)}; human {len(human)}", flush=True)

    report = {"frozen": __doc__, "gallery": size, "targets": len(targets),
              "queries": {k: len(v) for k, v in sets.items()}, "results": {}, "paired": {}, "ranks": {}}

    def record(set_name, name, ranks):
        report["results"].setdefault(set_name, {})[name] = metrics(ranks, size)
        report["ranks"].setdefault(set_name, {})[name] = ranks

    def run(set_name, name, config, graph_key, embedder=None, cache=None):
        executor = GraphSearchExecutor(gallery, config=ExecutorConfig(**config), embedder=embedder,
                                       embedding_cache=cache)
        record(set_name, name, [expected_rank(executor.search(q[graph_key], limit=size).results, q["target"])
                                for q in sets[set_name]])

    cache = EmbeddingCache(gallery)
    cache.initialize()
    embedders = {}
    for label, (spec, pretrained) in MODELS.items():
        embedder = make_embedder(spec, device="cpu", pretrained=pretrained)
        embedders[label] = embedder
        images = {}
        for detection_id, crop_path in crops:
            vector = cache.get(Path(crop_path), embedder.cache_key)
            if vector is None:
                vector = embedder.embed_image(Path(crop_path))
                cache.put(Path(crop_path), vector, embedder.cache_key)
            images[int(detection_id)] = vector
        for set_name, queries in sets.items():
            ranks = []
            for q in queries:
                text = embedder.embed_text(clip_prompt(q["new"]))
                scored = sorted(({"id": i, "score": cosine_similarity(text, v)} for i, v in images.items()),
                                key=lambda row: (-row["score"], row["id"]))
                ranks.append(expected_rank(scored, q["target"]))
            record(set_name, f"{label} only", ranks)
        print(f"embedded + ranked: {label}", flush=True)

    irra, b32 = embedders["IRRA"], embedders["ViT-B/32"]
    for set_name in sets:
        run(set_name, "flat SQL (all-filter)", dict(legacy_all_hard=True, use_perception=False, use_relaxation=False,
                                                     attribute_source=CLOTHING_SOURCES), "old")
        run(set_name, "PREVIOUS (attributes + ViT-B/32 tiebreak)",
            dict(SCORE, clip_mode="tiebreak", attribute_source=CLOTHING_SOURCES), "old", b32, cache)
        run(set_name, "NEW (attributes + person + IRRA blend 0.5)",
            dict(SCORE, clip_mode="blend", clip_weight=0.5, attribute_source=ALL_SOURCES), "new", irra, cache)
        run(set_name, "NEW without person cues",
            dict(SCORE, clip_mode="blend", clip_weight=0.5, attribute_source=ALL_SOURCES), "new_no_person",
            irra, cache)
        run(set_name, "NEW with IRRA as tiebreak",
            dict(SCORE, clip_mode="tiebreak", attribute_source=ALL_SOURCES), "new", irra, cache)
        run(set_name, "NEW attributes only", dict(SCORE, attribute_source=ALL_SOURCES), "new")
        print(f"systems done: {set_name}", flush=True)

    main_name = "NEW (attributes + person + IRRA blend 0.5)"
    for set_name in sets:
        base = report["ranks"][set_name][main_name]
        for name, ranks in report["ranks"][set_name].items():
            if name != main_name:
                report["paired"].setdefault(set_name, {})[f"NEW vs {name}"] = paired(ranks, base, size)

    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    keys = ["R@1", "R@5", "R@5_ci95", "R@10", "MRR", "inspection_median"]
    for set_name in sets:
        print(f"\n=== {set_name} ({len(sets[set_name])} queries, gallery {size}) ===")
        for name, values in report["results"][set_name].items():
            print(f"{name:<48}" + "".join(f"{str(values[k]):>16}" for k in keys))
        for name, values in report["paired"][set_name].items():
            print(f"  {name}: R@5 {json.dumps(values['R@5'])}, inspection {json.dumps(values['inspection'])}")


if __name__ == "__main__":
    main()
