"""E3-sim: controlled simulation of speaker / knowledge / perception errors.

Real attribute ground truth is not available yet, so this script builds a
synthetic gallery whose true attributes are known, corrupts it the way a
vision extractor would (perception noise with confidence c_p), generates
witness queries the way a witness would (memory errors, hedges, negations,
learned OOD terms with knowledge certainty c_k), and runs the *real*
GraphSearchExecutor under each ablation.

It isolates the retrieval mechanism from the parser.  All error rates are
explicit parameters and the report records them; present results as a
simulation, not as CCTV accuracy.

Two scenarios are always run:
  correlated     - hedged details are more often wrong (P(err|hedge) > P(err|plain))
  uninformative  - hedging carries no information (equal error rates)
The second is a sanity check: using c_s must not hurt when hedges are noise.

Usage:
  PYTHONPATH=src python scripts/simulate_uncertainty.py --people 500 --queries 300 --seeds 3
"""

import argparse
import json
import random
import sqlite3
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, List, Optional, Sequence, Tuple

from person_searcher.domain.constraint_graph import ConstraintGraph, ItemNode
from person_searcher.retrieval import ExecutorConfig, GraphSearchExecutor

COLOR_WEIGHTS = {
    "black": 0.24, "gray": 0.12, "white": 0.12, "navy": 0.10, "blue": 0.08,
    "beige": 0.06, "brown": 0.06, "red": 0.05, "green": 0.05, "yellow": 0.03,
    "pink": 0.03, "purple": 0.03, "orange": 0.03,
}
CONFUSABLE = {
    "black": ["navy", "gray"], "navy": ["black", "blue"], "gray": ["white", "black"],
    "white": ["gray", "beige"], "blue": ["navy"], "beige": ["white", "brown"],
    "brown": ["beige", "black"], "red": ["orange", "pink"], "green": ["gray"],
    "yellow": ["beige", "orange"], "pink": ["red", "purple"], "purple": ["navy", "pink"],
    "orange": ["red", "yellow"],
}
UPPER = [("upper_body", "t_shirt"), ("upper_body", "shirt"), ("upper_body", "hoodie"),
         ("upper_body", "sweater"), ("outerwear", "jacket"), ("outerwear", "coat"),
         ("outerwear", "padded_coat"), ("outerwear", "anorak")]
LOWER = [("lower_body", "pants"), ("lower_body", "jeans"), ("lower_body", "skirt"),
         ("lower_body", "shorts"), ("lower_body", "leggings")]
BAGS = ["backpack", "cross_body_bag", "tote_bag"]
SIBLING = {
    "t_shirt": "shirt", "shirt": "t_shirt", "hoodie": "sweater", "sweater": "hoodie",
    "jacket": "coat", "coat": "jacket", "padded_coat": "coat", "anorak": "jacket",
    "pants": "jeans", "jeans": "pants", "skirt": "shorts", "shorts": "skirt",
    "leggings": "pants", "backpack": "cross_body_bag", "cross_body_bag": "tote_bag",
    "tote_bag": "cross_body_bag", "hat": "hat",
}


@dataclass
class SimParams:
    people: int = 500
    queries: int = 300
    # perception (vision extractor)
    p_miss: float = 0.05
    p_color_error: float = 0.15
    p_type_error: float = 0.10
    p_false_accessory: float = 0.03
    # witness
    p_hedge: float = 0.35
    p_error_hedged: float = 0.40
    p_error_plain: float = 0.08
    p_alternative_color: float = 0.5
    p_mention_absent_accessory: float = 0.3
    # knowledge (self-learned OOD term instead of a lexicon term)
    p_ood_term: float = 0.3
    p_wrong_mapping: float = 0.2


def pick_color(rng: random.Random) -> str:
    return rng.choices(list(COLOR_WEIGHTS), weights=list(COLOR_WEIGHTS.values()))[0]


def confuse(color: str, rng: random.Random) -> str:
    return rng.choice(CONFUSABLE.get(color, [pick_color(rng)]))


def build_gallery(path: Path, params: SimParams, rng: random.Random) -> Dict[int, Dict[str, Tuple[str, str, str]]]:
    if path.exists():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    truth: Dict[int, Dict[str, Tuple[str, str, str]]] = {}
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE person_detection (id INTEGER PRIMARY KEY, video_id TEXT,
            frame_number INTEGER, category TEXT, crop_path TEXT);
        CREATE TABLE person_attribute (id INTEGER PRIMARY KEY, detection_id INTEGER,
            attribute_group TEXT, category TEXT, color TEXT, item_type TEXT,
            confidence REAL, source TEXT);
        CREATE INDEX idx_sim_attr ON person_attribute(detection_id, category, color, item_type);
        """
    )
    for person in range(1, params.people + 1):
        upper = rng.choice(UPPER)
        lower = rng.choice(LOWER)
        items = {
            "upper": (upper[0], upper[1], pick_color(rng)),
            "lower": (lower[0], lower[1], pick_color(rng)),
        }
        if rng.random() < 0.5:
            items["bag"] = ("bag", rng.choice(BAGS), pick_color(rng))
        if rng.random() < 0.25:
            items["hat"] = ("hat", "hat", pick_color(rng))
        truth[person] = items
        connection.execute(
            "INSERT INTO person_detection VALUES (?, 'sim', ?, 'person', '')", (person, person)
        )
        rows = []
        for category, item_type, color in items.values():
            if rng.random() < params.p_miss:
                continue
            correct = True
            observed_color, observed_type = color, item_type
            if rng.random() < params.p_color_error:
                observed_color, correct = confuse(color, rng), False
            if rng.random() < params.p_type_error:
                observed_type, correct = SIBLING.get(item_type, item_type), False
            confidence = rng.uniform(0.65, 0.95) if correct else rng.uniform(0.35, 0.70)
            rows.append((category, observed_color, observed_type, confidence))
        for category, item_type in (("bag", rng.choice(BAGS)), ("hat", "hat")):
            if category not in {row[0] for row in rows} and rng.random() < params.p_false_accessory:
                rows.append((category, pick_color(rng), item_type, rng.uniform(0.3, 0.6)))
        for category, color, item_type, confidence in rows:
            group = "accessories" if category in {"bag", "hat"} else "clothing"
            connection.execute(
                "INSERT INTO person_attribute (detection_id, attribute_group, category, color, "
                "item_type, confidence, source) VALUES (?, ?, ?, ?, ?, ?, 'sim')",
                (person, group, category, color, item_type, round(confidence, 3)),
            )
    connection.commit()
    connection.close()
    return truth


def knowledge_sampler(path: Optional[Path]):
    """Empirical c_k distributions from E1 if available, else fixed ranges."""

    correct_scores: List[float] = []
    wrong_scores: List[float] = []
    if path and path.exists():
        report = json.loads(path.read_text(encoding="utf-8"))
        for row in report["runs"][0]["rows"]:
            if row.get("proposed_score") is None:
                continue
            # A wrong mapping in the simulation is a *harmful* one (sibling type).
            harmful = row.get("proposed_judgement") == "harmful"
            (wrong_scores if harmful else correct_scores).append(float(row["proposed_score"]))

    def sample(correct: bool, rng: random.Random) -> float:
        pool = correct_scores if correct else wrong_scores
        if len(pool) >= 3:
            return rng.choice(pool)
        return rng.uniform(0.8, 1.0) if correct else rng.uniform(0.2, 0.7)

    source = "e1_empirical" if len(correct_scores) >= 3 and len(wrong_scores) >= 3 else "default_ranges"
    return sample, source


def make_query(
    target: int,
    truth: Dict[int, Dict[str, Tuple[str, str, str]]],
    params: SimParams,
    rng: random.Random,
    knowledge,
) -> ConstraintGraph:
    items: List[ItemNode] = []
    person = truth[target]
    for slot in ("upper", "lower", "bag", "hat"):
        if slot in person:
            if slot in ("bag", "hat") and rng.random() < 0.5:
                continue
            category, item_type, color = person[slot]
            hedged = rng.random() < params.p_hedge
            wrong = rng.random() < (params.p_error_hedged if hedged else params.p_error_plain)
            colors = [confuse(color, rng) if wrong else color]
            if hedged and rng.random() < params.p_alternative_color:
                # "남색인지 검정인지": a hesitant witness names a second color.
                # A correct witness adds a confusable distractor; a wrong one
                # names the true color as the alternative half of the time.
                if not wrong:
                    colors.append(confuse(color, rng))
                elif rng.random() < 0.5:
                    colors.append(color)
            speaker = rng.choice([0.6, 0.4]) if hedged else 0.9
            knowledge_certainty = 1.0
            query_type = item_type
            if rng.random() < params.p_ood_term:
                mapping_wrong = rng.random() < params.p_wrong_mapping
                if mapping_wrong:
                    query_type = SIBLING.get(item_type, item_type)
                knowledge_certainty = knowledge(not mapping_wrong, rng)
            items.append(
                ItemNode(
                    node_id=f"i{len(items)}",
                    group="accessories" if category in {"bag", "hat"} else "clothing",
                    category=category,
                    item_type=query_type,
                    colors=sorted(set(colors), key=colors.index),
                    speaker_certainty=speaker,
                    knowledge_certainty=knowledge_certainty,
                )
            )
        elif slot in ("bag", "hat") and rng.random() < params.p_mention_absent_accessory:
            items.append(
                ItemNode(
                    node_id=f"i{len(items)}",
                    group="accessories",
                    category=slot,
                    item_type="" if slot == "bag" else "hat",
                    polarity="negative",
                    speaker_certainty=0.9,
                )
            )
    return ConstraintGraph(query=f"sim-target-{target}", items=items)


CONFIGS = {
    "legacy_flat": ExecutorConfig(legacy_all_hard=True, use_relaxation=False),
    "legacy_flat+relax": ExecutorConfig(legacy_all_hard=True, use_relaxation=True),
    "proposed_full": ExecutorConfig(),
    "w/o_speaker(c_s)": ExecutorConfig(use_speaker=False),
    "w/o_knowledge(c_k)": ExecutorConfig(use_knowledge=False),
    "w/o_perception(c_p)": ExecutorConfig(use_perception=False),
    "w/o_relaxation": ExecutorConfig(use_relaxation=False),
}


def expected_rank(results: Sequence[Dict[str, object]], target: int) -> Optional[float]:
    for index, row in enumerate(results):
        if int(row["id"]) == target:
            score = row["score"]
            tied = [other for other in results if other["score"] == score]
            first = next(i for i, other in enumerate(results) if other["score"] == score)
            return first + (len(tied) + 1) / 2
    return None


def run_scenario(params: SimParams, seed: int, gallery: Path, knowledge) -> Dict[str, Dict[str, float]]:
    rng = random.Random(seed)
    truth = build_gallery(gallery, params, rng)
    targets = [rng.randint(1, params.people) for _ in range(params.queries)]
    graphs = [make_query(target, truth, params, rng, knowledge) for target in targets]
    results: Dict[str, Dict[str, float]] = {}
    for name, config in CONFIGS.items():
        executor = GraphSearchExecutor(gallery, config=replace(config))
        ranks, zero, latency = [], 0, []
        for target, graph in zip(targets, graphs):
            outcome = executor.search(graph, limit=params.people)
            latency.append(outcome.latency_ms)
            if not outcome.results:
                zero += 1
            ranks.append(expected_rank(outcome.results, target))
        hits = lambda k: sum(1 for rank in ranks if rank is not None and rank <= k) / len(ranks)
        results[name] = {
            "R@1": hits(1),
            "R@5": hits(5),
            "R@10": hits(10),
            "MRR": sum(1 / rank for rank in ranks if rank) / len(ranks),
            "target_excluded": sum(rank is None for rank in ranks) / len(ranks),
            "zero_result": zero / len(ranks),
            "latency_ms": mean(latency),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--people", type=int, default=500)
    parser.add_argument("--queries", type=int, default=300)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--e1-report", type=Path, default=Path("artifacts/term_eval_ood_terms_holdout.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/uncertainty_simulation.json"))
    args = parser.parse_args()

    knowledge, knowledge_source = knowledge_sampler(args.e1_report)
    scenarios = {
        "correlated": SimParams(people=args.people, queries=args.queries),
        "uninformative": SimParams(
            people=args.people, queries=args.queries, p_error_hedged=0.15, p_error_plain=0.15
        ),
    }
    gallery_dir = Path("artifacts/sim")
    report = {"knowledge_source": knowledge_source, "scenarios": {}}
    for scenario, params in scenarios.items():
        per_seed = [
            run_scenario(params, seed, gallery_dir / f"{scenario}-{seed}.db", knowledge)
            for seed in range(args.seeds)
        ]
        table = {}
        for config in CONFIGS:
            table[config] = {
                metric: {
                    "mean": round(mean(run[config][metric] for run in per_seed), 4),
                    "std": round(pstdev(run[config][metric] for run in per_seed), 4),
                }
                for metric in per_seed[0][config]
            }
        report["scenarios"][scenario] = {"params": asdict(params), "results": table}

        print(f"\n=== scenario: {scenario} (seeds={args.seeds}, c_k from {knowledge_source}) ===")
        metrics = ["R@1", "R@5", "R@10", "MRR", "target_excluded", "zero_result", "latency_ms"]
        print(f"{'config':<22}" + "".join(f"{metric:>16}" for metric in metrics))
        for config, values in table.items():
            print(
                f"{config:<22}"
                + "".join(f"{values[m]['mean']:>9.3f}±{values[m]['std']:<6.3f}" for m in metrics)
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
