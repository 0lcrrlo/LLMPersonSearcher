"""Post-hoc analyses of the frozen test2 run (2026-11-26, after mentor review).

  PYTHONPATH=src python scripts/posthoc_test2.py

Nothing here changes the frozen design or its reported numbers; every result is
labelled post hoc.

1. Person-level reanalysis.  The 174 synthetic queries are two per target person
   (clean + witness), so they are not independent.  Resample persons (cluster
   bootstrap, 10000) for the R@5 CI and the paired differences, and use an exact
   sign test over persons whose mean hit differs.
2. Confidence ablation on test2: NEW without c_s, without c_p, without both.
3. Misreading check: among synthetic queries where NEW and IRRA-only disagree on
   R@5, how often did the VLM misread a queried attribute of the target?
"""

import json
import math
import random
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_person_cues import SETS, load_labels  # noqa: E402
from evaluate_real_search import add_person, expected_rank, generate  # noqa: E402
from evaluate_test2 import ALL_SOURCES, SCORE, without_person  # noqa: E402

from person_searcher.domain.constraint_graph import ConstraintGraph  # noqa: E402
from person_searcher.retrieval import ExecutorConfig, GraphSearchExecutor  # noqa: E402
from person_searcher.vision.irra import make_embedder  # noqa: E402
from person_searcher.vision.multimodal import EmbeddingCache  # noqa: E402

GALLERY = Path("artifacts/test2_gallery.db")
REPORT = Path("artifacts/test2_evaluation.json")
NEW = "NEW (attributes + person + IRRA blend 0.5)"
COMPARE = ["IRRA only", "NEW attributes only", "NEW without person cues", "flat SQL (all-filter)",
           "FashionSigLIP only"]


def hits(ranks, k=5):
    return [1.0 if r is not None and r <= k else 0.0 for r in ranks]


def cost(ranks, size):
    return [r if r is not None else float(size) for r in ranks]


def by_person(values, persons):
    groups = defaultdict(list)
    for value, person in zip(values, persons):
        groups[person].append(value)
    return {p: sum(v) / len(v) for p, v in groups.items()}


def cluster_bootstrap(per_person, resamples=10000, seed=0):
    rng = random.Random(seed)
    keys = list(per_person)
    n = len(keys)
    observed = sum(per_person.values()) / n
    means = sorted(sum(per_person[keys[rng.randrange(n)]] for _ in range(n)) / n for _ in range(resamples))
    low, high = means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]
    tail = sum(1 for m in means if (m <= 0 if observed > 0 else m >= 0)) / resamples
    return observed, low, high, min(1.0, 2 * tail)


def sign_test(diffs):
    positive = sum(1 for d in diffs if d > 0)
    negative = sum(1 for d in diffs if d < 0)
    n = positive + negative
    if n == 0:
        return positive, negative, 1.0
    k = min(positive, negative)
    return positive, negative, min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def person_level(ranks, persons, size):
    out = {}
    base = ranks[NEW]
    hit_new = by_person(hits(base), persons)
    observed, low, high, _ = cluster_bootstrap(hit_new)
    out["NEW R@5"] = {"value": round(observed, 4), "ci95": [round(low, 4), round(high, 4)], "persons": len(hit_new)}
    for name in COMPARE:
        if name not in ranks:
            continue
        other = by_person(hits(ranks[name]), persons)
        diffs = {p: hit_new[p] - other[p] for p in hit_new}
        d, low, high, p_boot = cluster_bootstrap(diffs)
        better, worse, p_sign = sign_test(list(diffs.values()))
        insp = by_person([b - a for a, b in zip(cost(base, size), cost(ranks[name], size))], persons)
        di, il, ih, ip = cluster_bootstrap(insp)
        out[f"NEW vs {name}"] = {
            "R@5 diff": round(d, 4), "ci95": [round(low, 4), round(high, 4)], "p_cluster_bootstrap": round(p_boot, 4),
            "persons better/worse": [better, worse], "p_sign": round(p_sign, 4),
            "inspection saved (other - NEW)": round(di, 2), "inspection ci95": [round(il, 2), round(ih, 2)],
            "inspection p": round(ip, 4)}
    return out


def main() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    size = report["gallery"]
    labels, entries = {}, {}
    for name in ("dev", "test", "test2"):
        load_labels(SETS[name][1], labels)
    test2_keys = set(load_labels(SETS["test2"][1]))
    with closing(sqlite3.connect(GALLERY)) as connection:
        crops = connection.execute("SELECT id, crop_path FROM person_detection").fetchall()
    key_to_id = {Path(p).as_posix(): i for i, p in crops}

    # rebuild the frozen queries exactly as evaluate_test2.py does
    targets = sorted((labels[k]["detection_id"], k) for k in test2_keys
                     if not labels[k].get("unusable") and k in key_to_id)
    rng, person_rng = random.Random(13), random.Random(29)
    synthetic = []
    for _, key in targets:
        for variant in ("clean", "witness"):
            text, graph = generate(labels[key], rng, witness=variant == "witness")
            _, with_person = add_person(labels[key], text, graph, person_rng, variant == "witness")
            synthetic.append({"target": key_to_id[key], "key": key, "new": with_person})
    parses = {r["id"]: r for r in json.loads(
        Path("artifacts/parser_test2_human_asymmetric.json").read_text(encoding="utf-8"))["records"]}
    human = []
    for query in json.loads(Path("eval/human_graph_queries_test2.json").read_text(encoding="utf-8"))["queries"]:
        if "graph" in parses.get(query["id"], {}):
            key = Path(query["crop_path"]).as_posix()
            human.append({"target": key_to_id[key], "key": key,
                          "new": ConstraintGraph.model_validate(parses[query["id"]]["graph"])})
    sets = {"synthetic": synthetic, "human": human}
    for set_name, queries in sets.items():
        assert len(queries) == len(report["ranks"][set_name][NEW]), set_name

    out = {"note": "post hoc; frozen design unchanged", "person_level": {}, "confidence_ablation": {},
           "misreading": {}}

    # 1. person-level reanalysis
    for set_name, queries in sets.items():
        persons = [q["target"] for q in queries]
        out["person_level"][set_name] = person_level(report["ranks"][set_name], persons, size)

    # 2. confidence ablation
    irra = make_embedder("irra")
    cache = EmbeddingCache(GALLERY)
    cache.initialize()
    blend = dict(SCORE, clip_mode="blend", clip_weight=0.5, attribute_source=ALL_SOURCES)
    variants = {"NEW (c_s + c_p)": blend, "NEW without c_s": dict(blend, use_speaker=False),
                "NEW without c_p": dict(blend, use_perception=False),
                "NEW without c_s and c_p": dict(blend, use_speaker=False, use_perception=False)}
    for set_name, queries in sets.items():
        persons = [q["target"] for q in queries]
        ranks = {}
        for name, config in variants.items():
            executor = GraphSearchExecutor(GALLERY, config=ExecutorConfig(**config), embedder=irra,
                                           embedding_cache=cache)
            ranks[name] = [expected_rank(executor.search(q["new"], limit=size).results, q["target"]) for q in queries]
        base = ranks["NEW (c_s + c_p)"]
        assert base == report["ranks"][set_name][NEW], "re-run does not reproduce the frozen NEW ranks"
        rows = {}
        for name, r in ranks.items():
            h = hits(r)
            row = {"R@5": round(sum(h) / len(h), 4), "inspection_mean": round(sum(cost(r, size)) / len(r), 2)}
            if name != "NEW (c_s + c_p)":
                hb = by_person(hits(base), persons)
                ho = by_person(h, persons)
                d, low, high, p = cluster_bootstrap({k: hb[k] - ho[k] for k in hb})
                better, worse, p_sign = sign_test([hb[k] - ho[k] for k in hb])
                row.update({"full minus this": round(d, 4), "ci95": [round(low, 4), round(high, 4)],
                            "p_cluster_bootstrap": round(p, 4), "persons better/worse": [better, worse],
                            "p_sign": round(p_sign, 4)})
            rows[name] = row
        out["confidence_ablation"][set_name] = rows
        print(set_name, json.dumps(rows, ensure_ascii=False), flush=True)

    # 3. misreading among synthetic queries where NEW and IRRA disagree on R@5
    fields = {"upper_color": ("outerwear", "upper_body"), "lower_color": ("lower_body",),
              "apparent_gender": ("gender",), "age_group": ("age_group",)}
    with closing(sqlite3.connect(GALLERY)) as connection:
        marks = ",".join("?" * len(ALL_SOURCES))
        reads = defaultdict(dict)
        for detection_id, category, color, item_type in connection.execute(
                f"SELECT detection_id, category, color, item_type FROM person_attribute WHERE source IN ({marks})",
                ALL_SOURCES):
            reads[int(detection_id)][category] = item_type if category in ("gender", "age_group") else color

    def misread(query):
        gold = labels[query["key"]]
        queried = {item.category for item in query["new"].items if item.polarity == "positive"}
        wrong = []
        for field, categories in fields.items():
            if not gold.get(field) or not queried & set(categories):
                continue
            read = [reads[query["target"]].get(c) for c in categories if reads[query["target"]].get(c)]
            if read and gold[field] not in read:
                wrong.append(field)
        return wrong

    new_hit, irra_hit = hits(report["ranks"]["synthetic"][NEW]), hits(report["ranks"]["synthetic"]["IRRA only"])
    groups = {"NEW only in top 5 (gained)": [], "IRRA only in top 5 (lost)": [], "both or neither": []}
    for q, a, b in zip(synthetic, new_hit, irra_hit):
        group = "NEW only in top 5 (gained)" if a > b else "IRRA only in top 5 (lost)" if b > a else "both or neither"
        groups[group].append(misread(q))
    for group, wrongs in groups.items():
        counts = defaultdict(int)
        for w in wrongs:
            for field in w:
                counts[field] += 1
        out["misreading"][group] = {"queries": len(wrongs), "with any misread": sum(1 for w in wrongs if w),
                                    "share": round(sum(1 for w in wrongs if w) / max(1, len(wrongs)), 3),
                                    "by field": dict(counts)}
    Path("artifacts/test2_posthoc.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "confidence_ablation"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
