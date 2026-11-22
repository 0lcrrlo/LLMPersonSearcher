"""E3-real: natural-language retrieval over real CCTV crops with real VLM attributes.

  PYTHONPATH=src python scripts/evaluate_real_search.py --mode oracle
  PYTHONPATH=src python scripts/evaluate_real_search.py --mode llm --with-clip

Gallery: the labeled crops (artifacts/labeling/manifest.json) copied into a
separate DB with their extracted attributes, so unlabeled crops cannot enter
the ranking.  Ground truth: the target crop.

Queries are generated from the adjudicated human labels
(eval/attribute_labels_final.json), two per target:
  clean    - every attribute stated correctly and plainly
  witness  - witness-style: hedges, "A인지 B인지", colour memory errors
             (P(err|hedged)=0.40, P(err|plain)=0.08, as in E3-sim), omitted
             garment types, "가방은 안 멨어요" / "기억이 안 나요"
Mode ``oracle`` uses the graph known at generation time (isolates retrieval);
mode ``llm`` parses the Korean text with the real parser (end to end) and
caches the parsed graphs.  Collected witness-simulation queries can replace
the generated ones later via --witness-files.
"""

import argparse
import json
import random
import shutil
import sqlite3
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional, Sequence, Tuple

from person_searcher.domain.constraint_graph import ConstraintGraph, ItemNode
from person_searcher.domain.vocabulary import AGE_GROUPS, PERSON_CATEGORIES
from person_searcher.retrieval import ExecutorConfig, GraphSearchExecutor

KO_COLOR = {
    "black": "검은색", "navy": "남색", "gray": "회색", "white": "흰색", "blue": "파란색",
    "brown": "갈색", "beige": "베이지색", "green": "초록색", "red": "빨간색", "yellow": "노란색",
    "purple": "보라색", "pink": "분홍색", "orange": "주황색",
}
KO_UPPER = {
    "t_shirt": "티셔츠", "shirt": "셔츠", "hoodie": "후드티", "sweater": "스웨터", "dress": "원피스",
    "jacket": "재킷", "coat": "코트", "padded_coat": "패딩", "anorak": "아노락",
}
KO_LOWER = {"pants": "바지", "jeans": "청바지", "leggings": "레깅스", "shorts": "반바지", "skirt": "치마"}
KO_BAG = {"backpack": "백팩", "cross_body_bag": "크로스백", "tote_bag": "토트백", "bag": "가방"}
OUTER = {"jacket", "coat", "padded_coat", "anorak"}
CONFUSABLE = {
    "black": ["navy", "gray"], "navy": ["black", "blue"], "gray": ["white", "black"],
    "white": ["gray", "beige"], "blue": ["navy"], "beige": ["white", "brown"],
    "brown": ["beige", "black"], "red": ["orange", "pink"], "green": ["gray"],
    "yellow": ["beige", "orange"], "pink": ["red", "purple"], "purple": ["navy", "pink"],
    "orange": ["red", "yellow"],
}


# ------------------------------------------------------------------ Korean
def has_final(word: str) -> bool:
    last = word[-1]
    return "가" <= last <= "힣" and (ord(last) - 0xAC00) % 28 != 0


def topic(word: str) -> str:
    return word + ("은" if has_final(word) else "는")


def obj(word: str) -> str:
    return word + ("을" if has_final(word) else "를")


def copula_past(word: str) -> str:
    return word + ("이었던" if has_final(word) else "였던")


# --------------------------------------------------------------- generation
def slot_item(node_id, slot, color, item_type, polarity="positive", c_s=0.9, colors=None):
    category = (
        "outerwear" if item_type in OUTER else "upper_body" if slot == "upper"
        else "lower_body" if slot == "lower" else "bag"
    )
    return ItemNode(
        node_id=node_id,
        group="accessories" if slot == "bag" else "clothing",
        category=category,
        item_type=item_type,
        colors=colors if colors is not None else ([color] if color else []),
        polarity=polarity,
        speaker_certainty=c_s,
    )


def generate(gold: dict, rng: random.Random, witness: bool) -> Tuple[str, ConstraintGraph]:
    sentences: List[str] = []
    items: List[ItemNode] = []
    for slot, names, generic in (("upper", KO_UPPER, "상의"), ("lower", KO_LOWER, "하의")):
        color, item_type = gold.get(f"{slot}_color", ""), gold.get(f"{slot}_type", "")
        if not color and not item_type:
            continue
        noun = names.get(item_type, generic)
        if not witness:
            phrase = f"{KO_COLOR[color]} {noun}" if color else noun
            sentences.append(f"{obj(phrase)} 입었어요")
            items.append(slot_item(f"i{len(items)}", slot, color, item_type))
            continue
        if item_type and rng.random() < 0.3:
            noun, item_type = generic, ""  # witness forgets the garment type
        hedged = rng.random() < 0.35
        wrong = bool(color) and rng.random() < (0.40 if hedged else 0.08)
        reported = rng.choice(CONFUSABLE.get(color, [color])) if wrong else color
        colors = [reported] if reported else []
        if color and hedged and rng.random() < 0.5:
            alternative = rng.choice(CONFUSABLE.get(color, [color])) if not wrong else color
            if not wrong or rng.random() < 0.5:
                colors = [reported, alternative]
        if not colors:
            sentences.append(f"{obj(noun)} 입었어요")
            items.append(slot_item(f"i{len(items)}", slot, "", item_type, c_s=0.9))
        elif len(colors) == 2:
            sentences.append(f"{topic(noun)} {KO_COLOR[colors[0]]}인지 {KO_COLOR[colors[1]]}인지 헷갈려요")
            items.append(slot_item(f"i{len(items)}", slot, "", item_type, c_s=0.4, colors=colors))
        elif hedged:
            sentences.append(f"{topic(noun)} 아마 {copula_past(KO_COLOR[colors[0]])} 것 같아요")
            items.append(slot_item(f"i{len(items)}", slot, colors[0], item_type, c_s=0.6))
        else:
            sentences.append(f"{KO_COLOR[colors[0]]} {obj(noun)} 입었어요")
            items.append(slot_item(f"i{len(items)}", slot, colors[0], item_type))

    bag = gold.get("bag", "") or "none"
    bag_color = gold.get("bag_color", "")
    if bag != "none":
        if witness and rng.random() < 0.2:
            sentences.append("가방은 기억이 안 나요")
            items.append(slot_item(f"i{len(items)}", "bag", "", "bag", polarity="unknown"))
        else:
            noun = KO_BAG[bag]
            phrase = f"{KO_COLOR[bag_color]} {noun}" if bag_color else noun
            sentences.append(f"{obj(phrase)} 멨어요")
            items.append(slot_item(f"i{len(items)}", "bag", bag_color, bag))
    elif witness and rng.random() < 0.3:
        sentences.append("가방은 안 멨어요")
        items.append(slot_item(f"i{len(items)}", "bag", "", "bag", polarity="negative"))
    text = ", ".join(sentences) + "."
    return text, ConstraintGraph(query=text, items=items)


KO_GENDER = {"female": "여자", "male": "남자"}
KO_AGE = {"child": ["어린이"], "teen": ["10대"], "young_adult": ["20대", "30대"],
          "middle_aged": ["40대", "50대"], "older": ["60대"]}


def add_person(gold: dict, text: str, graph: ConstraintGraph, rng: random.Random,
               witness: bool) -> Tuple[str, ConstraintGraph]:
    """Prefix the witness's impression of the person ("40대쯤 남자였고, ...").

    Kept separate from generate() and driven by its own RNG so the clothing part
    of every query stays identical with and without person cues (paired tests).
    Witness noise: gender sometimes omitted (15%) or wrong (5%); age omitted
    (25%), and otherwise hedged with "쯤" and off by one group 30% of the time.
    """

    gender, age = gold.get("apparent_gender", ""), gold.get("age_group", "")
    nodes: List[ItemNode] = []
    words: List[str] = []
    hedged = False
    if age and not (witness and rng.random() < 0.25):
        reported, c_s = age, 0.9
        if witness:
            hedged = rng.random() < 0.5
            c_s = 0.6 if hedged else 0.9
            if hedged and rng.random() < 0.3:
                index = AGE_GROUPS.index(age) + rng.choice([-1, 1])
                reported = AGE_GROUPS[min(max(index, 0), len(AGE_GROUPS) - 1)]
        words.append(rng.choice(KO_AGE[reported]) + ("쯤" if hedged else ""))
        nodes.append(ItemNode(node_id="p_age_group", group="person", category="age_group",
                              item_type=reported, speaker_certainty=c_s))
    if gender and not (witness and rng.random() < 0.15):
        reported = gender
        if witness and rng.random() < 0.05:
            reported = "male" if gender == "female" else "female"
        words.append(KO_GENDER[reported])
        nodes.append(ItemNode(node_id="p_gender", group="person", category="gender",
                              item_type=reported, speaker_certainty=0.6 if hedged else 0.9))
    if not nodes:
        return text, graph
    if words[-1] in KO_GENDER.values():
        prefix = " ".join(words) + ("였던 것 같고, " if hedged else "였고, ")
    else:
        prefix = " ".join(words) + (" 정도로 보였고, " if hedged else "로 보였고, ")
    text = prefix + text
    return text, ConstraintGraph(query=text, items=list(graph.items) + nodes, relations=list(graph.relations))


# ------------------------------------------------------------------ gallery
def build_gallery(source_db: Path, manifest: Path, target_db: Path) -> List[int]:
    ids = [int(entry["detection_id"]) for entry in json.loads(manifest.read_text(encoding="utf-8"))]
    if target_db.exists():
        target_db.unlink()
    shutil.copyfile(source_db, target_db)
    marks = ", ".join("?" for _ in ids)
    with closing(sqlite3.connect(target_db)) as connection:
        connection.execute(f"DELETE FROM person_attribute WHERE detection_id NOT IN ({marks})", ids)
        connection.execute(f"DELETE FROM person_detection WHERE id NOT IN ({marks})", ids)
        connection.commit()
        connection.execute("VACUUM")
    return ids


def expected_rank(results: Sequence[Dict[str, object]], target: int) -> Optional[float]:
    for row in results:
        if int(row["id"]) == target:
            score = row["score"]
            first = next(i for i, other in enumerate(results) if other["score"] == score)
            tied = sum(1 for other in results if other["score"] == score)
            return first + (tied + 1) / 2
    return None


def summarize(ranks: List[Optional[float]], zero: int, latency: List[float]) -> Dict[str, float]:
    n = len(ranks)
    hit = lambda k: sum(1 for r in ranks if r is not None and r <= k) / n
    return {
        "n": n,
        "R@1": round(hit(1), 4), "R@5": round(hit(5), 4), "R@10": round(hit(10), 4),
        "MRR": round(sum(1 / r for r in ranks if r) / n, 4),
        "target_excluded": round(sum(r is None for r in ranks) / n, 4),
        "zero_result": round(zero / n, 4),
        "latency_ms": round(mean(latency), 2) if latency else 0.0,
    }


def clip_prompt(graph: ConstraintGraph) -> str:
    from person_searcher.retrieval.graph_executor import person_subject

    person = [item for item in graph.items if item.category in PERSON_CATEGORIES]
    subject = person_subject(person)
    phrases = []
    for item in graph.items:
        if item.polarity != "positive" or item.category in PERSON_CATEGORIES:
            continue
        noun = (item.item_type or {"upper_body": "top", "outerwear": "jacket", "lower_body": "pants",
                                   "bag": "bag"}.get(item.category, item.category)).replace("_", " ")
        phrases.append(f"{' or '.join(item.colors)} {noun}".strip())
    return f"a {subject} wearing " + " and ".join(phrases) if phrases else f"a {subject}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=Path("artifacts/eval.db"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/labeling/manifest.json"))
    parser.add_argument("--labels", type=Path, default=Path("eval/attribute_labels_final.json"))
    parser.add_argument("--source", default="vlm:qwen2.5vl:7b")
    parser.add_argument("--mode", choices=["oracle", "llm"], default="oracle")
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--with-clip", action="store_true")
    parser.add_argument("--parse-cache", type=Path, default=Path("artifacts/real_queries_parsed.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    gallery = Path("artifacts/real_gallery.db")
    gallery_ids = build_gallery(args.database, args.manifest, gallery)
    with closing(sqlite3.connect(gallery)) as connection:
        with_attributes = {
            row[0] for row in connection.execute(
                "SELECT DISTINCT detection_id FROM person_attribute WHERE source = ?", (args.source,)
            )
        }
    labels = {Path(k).as_posix(): v for k, v in
              json.loads(args.labels.read_text(encoding="utf-8"))["labels"].items()}
    targets = [
        (int(v["detection_id"]), v) for v in labels.values()
        if not v.get("unusable") and int(v["detection_id"]) in with_attributes
    ]
    skipped = sum(1 for v in labels.values() if not v.get("unusable")) - len(targets)
    print(f"gallery {len(gallery_ids)} crops ({len(with_attributes)} with {args.source}); "
          f"targets {len(targets)} (skipped {skipped} without attributes)")

    rng = random.Random(args.seed)
    queries = []
    for target, gold in sorted(targets, key=lambda pair: pair[0]):
        for variant in ("clean", "witness"):
            text, oracle = generate(gold, rng, witness=variant == "witness")
            queries.append({"target": target, "variant": variant, "text": text, "oracle": oracle})

    if args.mode == "llm":
        from person_searcher.query.graph_parser import OllamaGraphParser
        from person_searcher.query.term_decomposer import TermDecomposer
        from person_searcher.storage.term_store import TermDecompositionStore

        cache = json.loads(args.parse_cache.read_text(encoding="utf-8")) if args.parse_cache.exists() else {}
        graph_parser = OllamaGraphParser(
            model=args.model,
            decomposer=TermDecomposer(TermDecompositionStore(Path("artifacts/real-eval-terms.db")),
                                      model=args.model),
        )
        for index, query in enumerate(queries, start=1):
            if query["text"] not in cache:
                started = time.perf_counter()
                try:
                    cache[query["text"]] = {
                        "graph": graph_parser.parse(query["text"]).model_dump(),
                        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                    }
                except ValueError as exc:
                    cache[query["text"]] = {"error": str(exc)}
                args.parse_cache.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"parsed {index}/{len(queries)} {cache[query['text']].get('latency_ms')}ms", flush=True)
            entry = cache[query["text"]]
            query["graph"] = ConstraintGraph.model_validate(entry["graph"]) if "graph" in entry else None
    else:
        for query in queries:
            query["graph"] = query["oracle"]

    base = ExecutorConfig(attribute_source=args.source)
    configs = {
        "flat_sql": replace(base, legacy_all_hard=True, use_relaxation=False),
        "flat_sql+relax": replace(base, legacy_all_hard=True),
        "proposed": base,
        "proposed+type_filter": replace(base, type_in_filter=True),
        "w/o_c_s": replace(base, use_speaker=False),
        "w/o_c_p": replace(base, use_perception=False),
    }
    embedder = embedding_cache = None
    if args.with_clip:
        from person_searcher.vision.multimodal import EmbeddingCache, OpenCLIPEmbedder

        embedder = OpenCLIPEmbedder(device="cpu")
        embedding_cache = EmbeddingCache(gallery)
        embedding_cache.initialize()
        configs["proposed+clip_tiebreak"] = replace(base, clip_mode="tiebreak")
        configs["proposed+clip_blend0.2"] = replace(base, clip_mode="blend", clip_weight=0.2)
    sensitivity = {f"blend{w}": replace(base, clip_mode="blend", clip_weight=w) for w in (0.1, 0.3, 0.5)}

    def run(config: ExecutorConfig, subset) -> Dict[str, float]:
        uses_clip = config.clip_mode != "modifiers"
        executor = GraphSearchExecutor(
            gallery, config=config,
            embedder=embedder if uses_clip else None,
            embedding_cache=embedding_cache if uses_clip else None,
        )
        ranks, zero, latency = [], 0, []
        for query in subset:
            outcome = executor.search(query["graph"], limit=len(gallery_ids))
            latency.append(outcome.latency_ms)
            zero += not outcome.results
            ranks.append(expected_rank(outcome.results, query["target"]))
        return summarize(ranks, zero, latency)

    report: Dict[str, object] = {
        "mode": args.mode, "source": args.source, "seed": args.seed,
        "gallery": len(gallery_ids), "targets": len(targets), "results": {},
        "queries": [{k: v for k, v in q.items() if k not in {"oracle", "graph"}} for q in queries],
    }
    usable_queries = [q for q in queries if q["graph"] is not None]
    for variant in ("clean", "witness", "all"):
        subset = [q for q in usable_queries if variant == "all" or q["variant"] == variant]
        report["results"][variant] = {name: run(config, subset) for name, config in configs.items()}
        if args.with_clip:
            report.setdefault("clip_weight_sensitivity", {})[variant] = {
                name: run(config, subset) for name, config in sensitivity.items()
            }

    if args.with_clip:
        from person_searcher.vision.reid import cosine_similarity

        cache = embedding_cache
        with closing(sqlite3.connect(gallery)) as connection:
            crops = connection.execute("SELECT id, crop_path FROM person_detection").fetchall()
        image_embeddings = {}
        for detection_id, crop_path in crops:
            path = Path(crop_path)
            vector = cache.get(path, "openclip")
            if vector is None:
                vector = embedder.embed_image(path)
                cache.put(path, vector, "openclip")
            image_embeddings[int(detection_id)] = vector
        for variant in ("clean", "witness", "all"):
            subset = [q for q in usable_queries if variant == "all" or q["variant"] == variant]
            ranks, latency = [], []
            for query in subset:
                started = time.perf_counter()
                text = embedder.embed_text(clip_prompt(query["graph"]))
                scored = sorted(
                    ({"id": i, "score": round(cosine_similarity(text, v), 6)} for i, v in image_embeddings.items()),
                    key=lambda row: (-row["score"], row["id"]),
                )
                latency.append((time.perf_counter() - started) * 1000)
                ranks.append(expected_rank(scored, query["target"]))
            report["results"][variant]["clip_only"] = summarize(ranks, 0, latency)

    output = args.output or Path(f"artifacts/real_search_{args.mode}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    keys = ["R@1", "R@5", "R@10", "MRR", "target_excluded", "zero_result", "latency_ms"]
    for variant, table in report["results"].items():
        print(f"\n=== {variant} ({args.mode}, n={next(iter(table.values()))['n']}) ===")
        print(f"{'config':<22}" + "".join(f"{key:>16}" for key in keys))
        for name, values in table.items():
            print(f"{name:<22}" + "".join(f"{values[key]:>16}" for key in keys))
    print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
