"""Which image-text model should break ties?  Development set only.

  PYTHONPATH=src python scripts/compare_clip_models.py --model ViT-B-32:laion2b_s34b_b79k \
      --model "hf-hub:Marqo/marqo-fashionSigLIP:"

Same gallery and queries as evaluate_person_cues.py (dev + old test, 250 crops,
seed 13 clothing queries with the person phrase).  For each model: CLIP alone,
and the final system (all-score + c_s + c_p, VLM person rows) with that model as
the tiebreak.  Paired against the first model given (the current one).
"""

import argparse
import json
import random
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_person_cues import CLOTHING_SOURCES, NO_FILTER, PERSON_SOURCE, SETS, load_labels  # noqa: E402
from evaluate_real_search import add_person, build_gallery, clip_prompt, expected_rank, generate  # noqa: E402
from evaluate_test_set import metrics, paired  # noqa: E402

from person_searcher.retrieval import ExecutorConfig, GraphSearchExecutor  # noqa: E402
from person_searcher.vision.irra import make_embedder  # noqa: E402
from person_searcher.vision.multimodal import EmbeddingCache  # noqa: E402
from person_searcher.vision.reid import cosine_similarity  # noqa: E402


def parse_model(spec):
    name, _, pretrained = spec.rpartition(":") if not spec.startswith("hf-hub:") else (spec.rstrip(":"), "", "")
    return name, (pretrained or None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=Path("artifacts/eval.db"))
    parser.add_argument("--model", action="append", required=True, help="open_clip name:pretrained, hf-hub:org/name:, or irra")
    parser.add_argument("--blend", type=float, action="append", default=[],
                        help="also run (1-a)*attribute + a*clip (min-max normalised) with this a")
    parser.add_argument("--output", type=Path, default=Path("artifacts/clip_models_dev.json"))
    args = parser.parse_args()

    entries, labels = {}, {}
    for name in ("dev", "test"):
        manifest, files = SETS[name]
        for entry in json.loads(Path(manifest).read_text(encoding="utf-8")):
            entries[int(entry["detection_id"])] = entry
        load_labels(files, labels)
    union = Path("artifacts/person_gallery_manifest.json")
    union.write_text(json.dumps(list(entries.values())), encoding="utf-8")
    gallery = Path("artifacts/clip_gallery.db")
    size = len(build_gallery(args.database, union, gallery))
    with closing(sqlite3.connect(gallery)) as connection:
        crops = connection.execute("SELECT id, crop_path FROM person_detection").fetchall()
    key_to_id = {Path(p).as_posix(): i for i, p in crops}
    targets = sorted((v["detection_id"], k) for k, v in labels.items() if not v.get("unusable") and k in key_to_id)
    rng, person_rng = random.Random(13), random.Random(29)
    queries = []
    for _, key in targets:
        for variant in ("clean", "witness"):
            text, graph = generate(labels[key], rng, witness=variant == "witness")
            queries.append({"target": key_to_id[key], "graph": add_person(labels[key], text, graph, person_rng,
                                                                          variant == "witness")[1]})

    report = {"gallery": size, "queries": len(queries), "results": {}, "paired": {}, "ranks": {}}
    cache = EmbeddingCache(gallery)
    cache.initialize()
    for spec in args.model:
        model_name, pretrained = parse_model(spec) if spec != "irra" else ("irra", None)
        embedder = make_embedder(model_name, device="cpu", pretrained=pretrained)
        images = {}
        for detection_id, crop_path in crops:
            vector = cache.get(Path(crop_path), embedder.cache_key)
            if vector is None:
                vector = embedder.embed_image(Path(crop_path))
                cache.put(Path(crop_path), vector, embedder.cache_key)
            images[int(detection_id)] = vector
        clip_ranks = []
        for q in queries:
            text = embedder.embed_text(clip_prompt(q["graph"]))
            scored = sorted(({"id": i, "score": cosine_similarity(text, v)} for i, v in images.items()),
                            key=lambda row: (-row["score"], row["id"]))
            clip_ranks.append(expected_rank(scored, q["target"]))
        runs = [("CLIP only", clip_ranks)]
        for mode, alpha in [("tiebreak", 0.2)] + [("blend", a) for a in args.blend]:
            executor = GraphSearchExecutor(gallery, config=ExecutorConfig(
                attribute_source=CLOTHING_SOURCES + (PERSON_SOURCE,), hard_threshold=NO_FILTER,
                unknown_as_prior=True, clip_mode=mode, clip_weight=alpha), embedder=embedder, embedding_cache=cache)
            ranks = [expected_rank(executor.search(q["graph"], limit=size).results, q["target"]) for q in queries]
            runs.append(("final tiebreak" if mode == "tiebreak" else f"final blend a={alpha}", ranks))
        for setting, ranks in runs:
            name = f"{setting} | {spec}"
            report["results"][name] = metrics(ranks, size)
            report["ranks"][name] = ranks
            base = f"{setting} | {args.model[0]}"
            if spec != args.model[0]:
                report["paired"][name] = paired(report["ranks"][base], ranks, size)
            if setting.startswith("final blend"):
                report["paired"][f"{name} vs CLIP only same model"] = paired(
                    report["ranks"][f"CLIP only | {spec}"], ranks, size)
        print(f"{spec}: CLIP only R@5 {report['results'][f'CLIP only | {spec}']['R@5']}, "
              f"final R@5 {report['results'][f'final tiebreak | {spec}']['R@5']}", flush=True)

    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    keys = ["R@1", "R@5", "R@5_ci95", "R@10", "MRR", "inspection_median"]
    for name, values in report["results"].items():
        print(f"{name:<70}" + "".join(f"{str(values[k]):>16}" for k in keys))
    for name, values in report["paired"].items():
        print(f"  {name}: R@5 {json.dumps(values['R@5'])}")


if __name__ == "__main__":
    main()
