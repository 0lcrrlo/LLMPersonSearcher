"""Mentor's ablation grid on the development gallery (oracle query graphs).

  PYTHONPATH=src python scripts/ablation_routing.py

  all-filter : every condition is a SQL filter (flat schema)
  all-score  : every condition only scores (no filter), with/without confidences
  routing    : confidence decides filter vs score (proposed), with/without each confidence
Note: oracle graphs carry c_k = 1, so c_k is only ablated in --mode llm runs.
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_real_search import expected_rank, generate  # noqa: E402

from person_searcher.retrieval import ExecutorConfig, GraphSearchExecutor  # noqa: E402

NO_FILTER = 9.0


def configs(prior: bool):
    base = dict(unknown_as_prior=prior)
    return {
        "all-filter (flat SQL)": dict(legacy_all_hard=True, use_perception=False, use_relaxation=False),
        "all-filter + relaxation": dict(legacy_all_hard=True, use_perception=False),
        "all-score, no confidence": dict(hard_threshold=NO_FILTER, use_speaker=False, use_perception=False, **base),
        "all-score + c_s": dict(hard_threshold=NO_FILTER, use_perception=False, **base),
        "all-score + c_p": dict(hard_threshold=NO_FILTER, use_speaker=False, **base),
        "all-score + c_s + c_p": dict(hard_threshold=NO_FILTER, **base),
        "routing, c_s only": dict(use_perception=False, **base),
        "routing, c_s + c_p (full)": dict(**base),
    }


def bootstrap_ci(hits, resamples=2000, seed=0):
    rng = random.Random(seed)
    n = len(hits)
    means = sorted(sum(hits[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gallery", type=Path, default=Path("artifacts/diag_vlm.db"))
    parser.add_argument("--labels", type=Path, default=Path("eval/attribute_labels_final.json"))
    parser.add_argument("--sources", nargs="+", default=["vlm:qwen2.5vl:7b", "vlm-cues:qwen2.5vl:7b"])
    parser.add_argument("--unknown-as-prior", action="store_true")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    labels = {Path(k).as_posix(): v for k, v in json.loads(args.labels.read_text(encoding="utf-8"))["labels"].items()}
    rng = random.Random(args.seed)
    queries = []
    for _, gold in sorted(labels.items(), key=lambda kv: kv[1]["detection_id"]):
        if gold.get("unusable"):
            continue
        for variant in ("clean", "witness"):
            queries.append((int(gold["detection_id"]), variant, generate(gold, rng, witness=variant == "witness")[1]))

    report = {}
    print(f"{len(queries)} queries\n{'setting':<30}{'R@5':>6}{'95% CI':>16}{'R@10':>7}{'MRR':>7}{'excluded':>10}{'R@5 witness':>13}")
    for name, overrides in configs(args.unknown_as_prior).items():
        executor = GraphSearchExecutor(args.gallery, config=ExecutorConfig(attribute_source=tuple(args.sources), **overrides))
        ranks = [expected_rank(executor.search(graph, limit=1000).results, target) for target, _, graph in queries]
        hit5 = [1 if r is not None and r <= 5 else 0 for r in ranks]
        low, high = bootstrap_ci(hit5)
        n = len(ranks)
        row = {
            "R@5": sum(hit5) / n, "ci95": [low, high],
            "R@10": sum(1 for r in ranks if r is not None and r <= 10) / n,
            "MRR": sum(1 / r for r in ranks if r) / n,
            "excluded": sum(r is None for r in ranks) / n,
            "R@5_witness": sum(h for h, (_, v, _) in zip(hit5, queries) if v == "witness") / (n / 2),
            "ranks": ranks,
        }
        report[name] = row
        print(f"{name:<30}{row['R@5']:>6.2f}{f'[{low:.2f}, {high:.2f}]':>16}{row['R@10']:>7.2f}{row['MRR']:>7.2f}"
              f"{row['excluded']:>10.2f}{row['R@5_witness']:>13.2f}")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
