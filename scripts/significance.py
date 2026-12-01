"""Paired significance tests between clarification policies / turns.

  PYTHONPATH=src python scripts/significance.py artifacts/clarification_vlm_cues_clip.json

For R@k: exact two-sided McNemar test on discordant queries.
For MRR and inspection cost: paired bootstrap (10,000 resamples) 95% CI of the
difference and a two-sided p-value.  A query not retrieved counts as
reciprocal rank 0 and inspection cost = gallery size (worst case).
"""

import argparse
import json
import math
import random
from pathlib import Path


def mcnemar(a, b):
    """a, b: lists of bools. Returns (b_only, a_only, exact two-sided p)."""
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    n = only_a + only_b
    if n == 0:
        return only_b, only_a, 1.0
    k = min(only_a, only_b)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return only_b, only_a, min(1.0, 2 * p)


def bootstrap(diffs, resamples=10000, seed=0):
    rng = random.Random(seed)
    n = len(diffs)
    observed = sum(diffs) / n
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    low, high = means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]
    # two-sided p: share of resampled means on the other side of zero, doubled
    tail = sum(1 for m in means if (m <= 0 if observed > 0 else m >= 0)) / resamples
    return observed, low, high, min(1.0, 2 * tail)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--baseline", default="none:turn0")
    parser.add_argument("--gallery-size", type=int, default=150)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    ranks = report["per_query_ranks"]
    base_policy, base_turn = args.baseline.split(":")
    base = ranks[base_policy][base_turn]

    def rr(r):
        return 1.0 / r if r is not None else 0.0

    def cost(r):
        return r if r is not None else float(args.gallery_size)

    rows = []
    for policy, turns in ranks.items():
        for turn, values in turns.items():
            if (policy, turn) == (base_policy, base_turn) or policy == "none":
                continue
            row = {"policy": policy, "turn": turn}
            for k in (5, 10):
                hit_base = [r is not None and r <= k for r in base]
                hit = [r is not None and r <= k for r in values]
                gained, lost, p = mcnemar(hit_base, hit)
                row[f"R@{k}"] = {"gained": gained, "lost": lost, "p": round(p, 4)}
            for name, fn in (("MRR", rr), ("inspection", cost)):
                diff = [fn(b) - fn(a) for a, b in zip(base, values)]
                mean, low, high, p = bootstrap(diff)
                row[name] = {"diff": round(mean, 4), "ci95": [round(low, 4), round(high, 4)], "p": round(p, 4)}
            rows.append(row)

    print(f"baseline {args.baseline}, n = {len(base)}")
    print(f"{'policy':<20}{'turn':<7}{'R@5 +/- (p)':<18}{'R@10 +/- (p)':<18}{'dMRR [CI] p':<30}{'dInspect [CI] p'}")
    for row in rows:
        r5, r10, mrr, ins = row["R@5"], row["R@10"], row["MRR"], row["inspection"]
        print(f"{row['policy']:<20}{row['turn']:<7}"
              f"{'+%d/-%d (%.3f)' % (r5['gained'], r5['lost'], r5['p']):<18}"
              f"{'+%d/-%d (%.3f)' % (r10['gained'], r10['lost'], r10['p']):<18}"
              f"{'%+.3f [%+.3f,%+.3f] %.3f' % (mrr['diff'], *mrr['ci95'], mrr['p']):<30}"
              f"{'%+.2f [%+.2f,%+.2f] %.3f' % (ins['diff'], *ins['ci95'], ins['p'])}")
    if args.output:
        args.output.write_text(json.dumps({"baseline": args.baseline, "rows": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
