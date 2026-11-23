"""Candidate worked examples for Figure 1 (development data only, never test2 targets).

  PYTHONPATH=src python scripts/figure_example.py

Builds witness-style queries with a hedge, a negation and a "don't remember" from
the labels of development people (dev + old test), parses them with the real
graph parser, and ranks them with the frozen NEW system on the 350-crop gallery
(artifacts/test2_gallery.db, built by evaluate_test2.py).  For each candidate it
stores the parsed graph, the IRRA prompt, the target rank under several systems,
and the VLM readings + scores of the top results, so the figure can draw them
as schematic icons instead of CCTV photos.
"""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_person_cues import CLOTHING_SOURCES, PERSON_SOURCE, SETS, load_labels  # noqa: E402
from evaluate_real_search import KO_COLOR, KO_LOWER, KO_UPPER, OUTER, clip_prompt, copula_past, expected_rank  # noqa: E402
from evaluate_test2 import without_person  # noqa: E402

from person_searcher.query.graph_parser import OllamaGraphParser  # noqa: E402
from person_searcher.query.term_decomposer import TermDecomposer  # noqa: E402
from person_searcher.retrieval import ExecutorConfig, GraphSearchExecutor  # noqa: E402
from person_searcher.storage.term_store import TermDecompositionStore  # noqa: E402
from person_searcher.vision.irra import make_embedder  # noqa: E402
from person_searcher.vision.multimodal import EmbeddingCache  # noqa: E402
from person_searcher.vision.reid import cosine_similarity  # noqa: E402

ALL_SOURCES = CLOTHING_SOURCES + (PERSON_SOURCE,)
SCORE = dict(hard_threshold=9.0, unknown_as_prior=True)
KO_GENDER = {"female": "여자", "male": "남자"}
KO_AGE = {"teen": "10대", "young_adult": "30대", "middle_aged": "40대", "older": "60대"}


def make_query(gold: dict) -> str:
    upper = f"{KO_COLOR[gold['upper_color']]} {KO_UPPER[gold['upper_type']]}"
    lower = f"{KO_COLOR[gold['lower_color']]} {KO_LOWER.get(gold.get('lower_type') or '', '바지')}"
    return (f"{KO_AGE[gold['age_group']]}쯤 {KO_GENDER[gold['apparent_gender']]} 같았고, 아마 {copula_past(upper)} 것 같아요. "
            f"{lower} 입었고, 가방은 안 멨어요. 신발은 기억 안 나요.")


def readings(connection, detection_id: int) -> list:
    marks = ",".join("?" * len(ALL_SOURCES))
    rows = connection.execute(
        f"SELECT category, color, item_type, confidence FROM person_attribute "
        f"WHERE detection_id = ? AND source IN ({marks}) ORDER BY category", (detection_id, *ALL_SOURCES)).fetchall()
    return [dict(zip(("category", "color", "item_type", "c_p"), row)) for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gallery", type=Path, default=Path("artifacts/test2_gallery.db"))
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("artifacts/figure_example.json"))
    args = parser.parse_args()

    labels = {}
    for name in ("dev", "test"):
        load_labels(SETS[name][1], labels)
    with closing(sqlite3.connect(args.gallery)) as connection:
        crops = connection.execute("SELECT id, crop_path FROM person_detection").fetchall()
    key_to_id = {Path(p).as_posix(): i for i, p in crops}
    size = len(crops)

    pool = sorted((v["detection_id"], k) for k, v in labels.items()
                  if not v.get("unusable") and k in key_to_id and v.get("upper_type") in OUTER
                  and v.get("upper_color") in KO_COLOR and v.get("lower_color") in KO_COLOR
                  and v.get("apparent_gender") in KO_GENDER and v.get("age_group") in KO_AGE and not v.get("bag"))
    step = max(1, len(pool) // args.limit)
    chosen = pool[::step][:args.limit]
    print(f"pool {len(pool)}; candidates {len(chosen)}", flush=True)

    term_db = Path("artifacts/figure-terms.db")
    graph_parser = OllamaGraphParser(decomposer=TermDecomposer(TermDecompositionStore(term_db)))
    irra = make_embedder("irra")
    cache = EmbeddingCache(args.gallery)
    cache.initialize()
    images = {int(i): cache.get(Path(p), irra.cache_key) for i, p in crops}
    if any(v is None for v in images.values()):
        raise SystemExit("IRRA vectors missing; run evaluate_test2.py first")

    systems = {
        "NEW": (dict(SCORE, clip_mode="blend", clip_weight=0.5, attribute_source=ALL_SOURCES), irra),
        "NEW without person": (dict(SCORE, clip_mode="blend", clip_weight=0.5, attribute_source=ALL_SOURCES), irra),
        "attributes only": (dict(SCORE, attribute_source=ALL_SOURCES), None),
        "flat SQL": (dict(legacy_all_hard=True, use_perception=False, use_relaxation=False,
                          attribute_source=CLOTHING_SOURCES), None),
    }
    executors = {name: GraphSearchExecutor(args.gallery, config=ExecutorConfig(**config), embedder=embedder,
                                           embedding_cache=cache if embedder else None)
                 for name, (config, embedder) in systems.items()}

    records = []
    with closing(sqlite3.connect(args.gallery)) as connection:
        for _, key in chosen:
            gold, target = labels[key], key_to_id[key]
            query = make_query(gold)
            graph = graph_parser.parse(query)
            prompt = clip_prompt(graph)
            text = irra.embed_text(prompt)
            scored = sorted(({"id": i, "score": cosine_similarity(text, v)} for i, v in images.items()),
                            key=lambda row: (-row["score"], row["id"]))
            ranks = {"IRRA only": expected_rank(scored, target)}
            new_results = None
            for name, executor in executors.items():
                g = without_person(graph) if name in ("NEW without person", "flat SQL") else graph
                results = executor.search(g, limit=size).results
                ranks[name] = expected_rank(results, target)
                if name == "NEW":
                    new_results = results
            top = []
            for position, row in enumerate(new_results[:3], start=1):
                top.append({"rank": position, "id": int(row["id"]), "is_target": int(row["id"]) == target,
                            "score": row["score"], "attribute_score": row.get("attribute_score"),
                            "irra_similarity": row.get("clip_similarity"),
                            "readings": readings(connection, int(row["id"]))})
            target_row = next(r for r in new_results if int(r["id"]) == target)
            records.append({
                "target": target, "label": gold, "query": query, "irra_prompt": prompt, "ranks": ranks,
                "graph": [{"category": i.category, "item_type": i.item_type, "colors": i.colors,
                           "polarity": i.polarity, "c_s": i.speaker_certainty} for i in graph.items],
                "relations": [r.model_dump() for r in graph.relations],
                "top3": top,
                "target_scores": {"score": target_row["score"], "attribute_score": target_row.get("attribute_score"),
                                  "irra_similarity": target_row.get("clip_similarity")},
                "target_readings": readings(connection, target),
            })
            print(f"{target}: NEW {ranks['NEW']}, IRRA {ranks['IRRA only']}, no person {ranks['NEW without person']}, "
                  f"flat {ranks['flat SQL']} | {query}", flush=True)
    args.output.write_text(json.dumps({"gallery": size, "records": records}, ensure_ascii=False, indent=2),
                           encoding="utf-8")


if __name__ == "__main__":
    main()
