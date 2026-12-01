"""Do apparent gender / age-group cues help retrieval?

  PYTHONPATH=src python scripts/evaluate_person_cues.py                  # development (dev + old test)
  PYTHONPATH=src python scripts/evaluate_person_cues.py --sets test2     # held-out, run once

Every target gets the same synthetic clothing query twice (seed 13): once as
before, once prefixed by the witness's impression of the person
("40대쯤 남자였고, ...", own RNG, see add_person).  Each system setting runs
on both, so the difference is paired and due to the person cue alone.

Person rows come from the VLM (source vlm-person:...).  ``--oracle-person``
adds a second gallery whose person rows are the human labels (c_p = 1) - the
ceiling if apparent gender / age were read perfectly.  The extractor's
accuracy against the labels is reported as well.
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
from evaluate_real_search import add_person, build_gallery, clip_prompt, expected_rank, generate  # noqa: E402
from evaluate_test_set import metrics, paired  # noqa: E402

from person_searcher.domain.vocabulary import AGE_GROUPS, GENDERS  # noqa: E402
from person_searcher.retrieval import ExecutorConfig, GraphSearchExecutor  # noqa: E402
from person_searcher.retrieval.calibration import ConfusionCalibration  # noqa: E402

MODEL = "qwen2.5vl:7b"
CLOTHING_SOURCES = (f"vlm:{MODEL}", f"vlm-cues:{MODEL}")
PERSON_SOURCE = f"vlm-person:{MODEL}"
ORACLE_SOURCE = "gold-person"
NO_FILTER = 9.0
DEMOGRAPHIC = "eval/attribute_labels_demographic.json"
SETS = {
    "dev": ("artifacts/labeling/manifest.json",
            ["eval/attribute_labels_final.json", "eval/attribute_labels_extra.json", DEMOGRAPHIC]),
    "test": ("artifacts/labeling_test/manifest.json", ["eval/attribute_labels_test.json", DEMOGRAPHIC]),
    "test2": ("artifacts/labeling_test2/manifest.json", ["eval/attribute_labels_test2.json"]),
}
FIELDS = (("gender", "apparent_gender"), ("age_group", "age_group"))


def load_labels(files, labels=None):
    """Merge label files per crop (a crop's fields may come from several files)."""

    labels = {} if labels is None else labels
    for path in files:
        for key, value in json.loads(Path(path).read_text(encoding="utf-8"))["labels"].items():
            if path == DEMOGRAPHIC:  # adds gender / age only; target set stays the clothing one
                value = {k: v for k, v in value.items() if k in ("apparent_gender", "age_group")}
            labels.setdefault(Path(key).as_posix(), {}).update(value)
    return labels


def extraction_accuracy(gallery, labels, key_to_id):
    """Coverage and accuracy of the VLM person rows on labeled usable crops."""

    with closing(sqlite3.connect(gallery)) as connection:
        rows = connection.execute(
            "SELECT detection_id, category, item_type, confidence FROM person_attribute WHERE source = ?",
            (PERSON_SOURCE,)).fetchall()
    read = {(int(d), c): (v, conf) for d, c, v, conf in rows}
    out = {}
    for category, label_field in FIELDS:
        n = covered = hit = adjacent = 0
        for key, gold in labels.items():
            if gold.get("unusable") or not gold.get(label_field) or key not in key_to_id:
                continue
            n += 1
            value = read.get((key_to_id[key], category))
            if value is None:
                continue
            covered += 1
            hit += value[0] == gold[label_field]
            if category == "age_group":
                from person_searcher.domain.vocabulary import AGE_GROUPS
                if value[0] in AGE_GROUPS and gold[label_field] in AGE_GROUPS:
                    adjacent += abs(AGE_GROUPS.index(value[0]) - AGE_GROUPS.index(gold[label_field])) <= 1
        out[category] = {"labeled": n, "coverage": round(covered / n, 4) if n else None,
                         "accuracy": round(hit / covered, 4) if covered else None}
        if category == "age_group":
            out[category]["within_one_group"] = round(adjacent / covered, 4) if covered else None
    return out


def add_oracle_rows(gallery, labels, key_to_id):
    with closing(sqlite3.connect(gallery)) as connection:
        for key, gold in labels.items():
            if gold.get("unusable") or key not in key_to_id:
                continue
            for category, label_field in FIELDS:
                if gold.get(label_field):
                    connection.execute(
                        "INSERT INTO person_attribute (detection_id, attribute_group, category, color, item_type, "
                        "confidence, source) VALUES (?, 'person', ?, NULL, ?, 1.0, ?)",
                        (key_to_id[key], category, gold[label_field], ORACLE_SOURCE))
        connection.commit()


def fold(key):
    return zlib.crc32(key.encode("utf-8")) % 2


def confusion_observations(database, labels):
    """(field, VLM reading, raw c_p, human label, crop key) for labeled usable crops."""

    with closing(sqlite3.connect(database)) as connection:
        key_of = {i: Path(p).as_posix() for i, p in connection.execute("SELECT id, crop_path FROM person_detection")}
        rows = connection.execute(
            "SELECT detection_id, category, item_type, confidence FROM person_attribute WHERE source = ?",
            (PERSON_SOURCE,)).fetchall()
    label_field = dict(FIELDS)
    out = []
    for detection_id, category, value, raw in rows:
        key = key_of.get(int(detection_id))
        gold = labels.get(key)
        if gold is None or gold.get("unusable") or not gold.get(label_field[category]):
            continue
        out.append((category, value, raw, gold[label_field[category]], key))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=Path("artifacts/eval.db"))
    parser.add_argument("--sets", nargs="+", default=["dev", "test"], help="gallery = targets = these sets")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--person-seed", type=int, default=29)
    parser.add_argument("--oracle-person", action="store_true")
    parser.add_argument("--clip", action="store_true", help="also run CLIP only and the CLIP tiebreak")
    parser.add_argument("--calibrate-on", nargs="+", help="label sets for the confusion table (default: --sets, "
                        "2-fold cross-fitted)")
    parser.add_argument("--output", type=Path, default=Path("artifacts/person_cues_dev.json"))
    args = parser.parse_args()

    entries, labels = {}, {}
    for name in args.sets:
        manifest, files = SETS[name]
        for entry in json.loads(Path(manifest).read_text(encoding="utf-8")):
            entries[int(entry["detection_id"])] = entry
        load_labels(files, labels)
    union = Path("artifacts/person_gallery_manifest.json")
    union.write_text(json.dumps(list(entries.values())), encoding="utf-8")
    gallery = Path("artifacts/person_gallery.db")
    size = len(build_gallery(args.database, union, gallery))
    with closing(sqlite3.connect(gallery)) as connection:
        key_to_id = {Path(p).as_posix(): i for i, p in connection.execute("SELECT id, crop_path FROM person_detection")}
    if args.oracle_person:
        add_oracle_rows(gallery, labels, key_to_id)

    targets = sorted((v["detection_id"], k) for k, v in labels.items() if not v.get("unusable") and k in key_to_id)
    rng, person_rng = random.Random(args.seed), random.Random(args.person_seed)
    queries = {"clothing": [], "clothing+person": []}
    for _, key in targets:
        for variant in ("clean", "witness"):
            witness = variant == "witness"
            text, graph = generate(labels[key], rng, witness=witness)
            with_person = add_person(labels[key], text, graph, person_rng, witness)
            for name, (t, g) in (("clothing", (text, graph)), ("clothing+person", with_person)):
                queries[name].append({"key": key, "target": key_to_id[key], "variant": variant, "text": t, "graph": g})
    with_cue = sum(len(q["graph"].items) > len(c["graph"].items)
                   for q, c in zip(queries["clothing+person"], queries["clothing"]))
    report = {"gallery": size, "sets": args.sets, "queries": len(queries["clothing"]),
              "queries_with_person_cue": with_cue,
              "extraction": extraction_accuracy(gallery, labels, key_to_id),
              "examples": [q["text"] for q in queries["clothing+person"][:6]],
              "results": {}, "paired": {}, "per_query_ranks": {}}
    print(f"gallery {size}; {len(queries['clothing'])} queries ({with_cue} with a person cue)")
    print("person extraction vs labels:", json.dumps(report["extraction"]))

    soft = dict(hard_threshold=NO_FILTER, unknown_as_prior=True)
    settings = {
        "all-score, no confidence": dict(soft, use_speaker=False, use_perception=False),
        "all-score + c_s + c_p": dict(soft),
    }
    sources = {"vlm person rows": CLOTHING_SOURCES + (PERSON_SOURCE,)}
    if args.oracle_person:
        sources["gold person rows"] = CLOTHING_SOURCES + (ORACLE_SOURCE,)

    embedder = cache = None
    if args.clip:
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
        for query_set, items in queries.items():
            ranks = []
            for q in items:
                text = embedder.embed_text(clip_prompt(q["graph"]))
                scored = sorted(({"id": i, "score": cosine_similarity(text, v)} for i, v in images.items()),
                                key=lambda row: (-row["score"], row["id"]))
                ranks.append(expected_rank(scored, q["target"]))
            report["results"][f"CLIP only | {query_set}"] = metrics(ranks, size)
            report["per_query_ranks"][f"CLIP only | {query_set}"] = ranks
        settings["final: all-score + c_s + c_p + CLIP tiebreak"] = dict(soft, clip_mode="tiebreak")

    # ---- confusion-calibrated person scoring (P(true | VLM reading)), cross-fitted when needed
    calibrate_on = args.calibrate_on or args.sets
    calib_labels = {}
    for name in calibrate_on:
        load_labels(SETS[name][1], calib_labels)
    observations = confusion_observations(args.database, calib_labels)
    cross_fit = bool(set(calibrate_on) & set(args.sets))
    values = {"gender": GENDERS, "age_group": AGE_GROUPS}
    if cross_fit:
        confusions = {f: ConfusionCalibration.fit([o[:4] for o in observations if fold(o[4]) != f], values)
                      for f in (0, 1)}
    else:
        whole = ConfusionCalibration.fit([o[:4] for o in observations], values)
        confusions = {0: whole, 1: whole}
    report["confusion"] = {"calibrate_on": calibrate_on, "cross_fit": cross_fit, "observations": len(observations),
                           "table_fold0": confusions[0].to_dict()}
    print(f"confusion table from {len(observations)} labeled readings ({calibrate_on}), cross-fit {cross_fit}")
    for setting, config in settings.items():
        if setting == "all-score, no confidence":
            continue
        uses_clip = config.get("clip_mode") == "tiebreak"
        executors = {f: GraphSearchExecutor(
            gallery, config=ExecutorConfig(attribute_source=sources["vlm person rows"],
                                           perception_confusion=confusions[f], **config),
            embedder=embedder if uses_clip else None, embedding_cache=cache if uses_clip else None) for f in (0, 1)}
        name = f"{setting} | clothing+person | vlm person rows + confusion"
        ranks = [expected_rank(executors[fold(q["key"])].search(q["graph"], limit=size).results, q["target"])
                 for q in queries["clothing+person"]]
        report["results"][name] = metrics(ranks, size)
        report["per_query_ranks"][name] = ranks
        print(f"done: confusion / {setting}", flush=True)

    for source_name, source in sources.items():
        for setting, config in settings.items():
            uses_clip = config.get("clip_mode") == "tiebreak"
            executor = GraphSearchExecutor(gallery, config=ExecutorConfig(attribute_source=source, **config),
                                           embedder=embedder if uses_clip else None,
                                           embedding_cache=cache if uses_clip else None)
            for query_set, items in queries.items():
                if query_set == "clothing" and source_name != "vlm person rows":
                    continue  # no person node -> identical to the vlm run
                name = f"{setting} | {query_set}" + ("" if query_set == "clothing" else f" | {source_name}")
                ranks = [expected_rank(executor.search(q["graph"], limit=size).results, q["target"]) for q in items]
                report["results"][name] = metrics(ranks, size)
                report["per_query_ranks"][name] = ranks
            print(f"done: {source_name} / {setting}", flush=True)

    for name in list(report["results"]):
        if "| clothing+person" in name:
            base = name.split(" | ")[0] + " | clothing"
            report["paired"][f"{name}  vs  clothing"] = paired(
                report["per_query_ranks"][base], report["per_query_ranks"][name], size)
        if name.endswith("+ confusion"):
            base = name[: -len(" + confusion")]
            report["paired"][f"{name}  vs  without confusion"] = paired(
                report["per_query_ranks"][base], report["per_query_ranks"][name], size)

    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    keys = ["R@1", "R@5", "R@5_ci95", "R@10", "MRR", "inspection_median"]
    print(f"{'setting':<92}" + "".join(f"{k:>16}" for k in keys))
    for name, values in report["results"].items():
        print(f"{name:<92}" + "".join(f"{str(values[k]):>16}" for k in keys))
    print("paired (person cue vs same query without it):")
    for name, values in report["paired"].items():
        print(f"  {name}: {json.dumps(values)}")


if __name__ == "__main__":
    main()
