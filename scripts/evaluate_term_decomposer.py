"""E1: Can the self-learning dictionary tell right mappings from wrong ones?

Acceptance signals compared (all from the same LLM samples):

  fixed_lexicon       exact lookup only (conventional fixed schema)
  head_noun_rule      category/type of the Korean head noun, no LLM
  llm_verbalized      one deterministic call, accept if self-reported conf >= t
  self_consistency    k sampled calls, accept if majority agreement >= t
  verify_only         agreement x head-noun check x schema validity >= t
  proposed            head-anchored decomposition (head fixes skeleton, LLM refines)
  proposed_adaptive   same, but stop sampling when the first two votes agree

Each answer is judged on closed fields, at the retrieval level:
  exact    category (upper/outer treated as one visible group) and base_type match
  safe     right category, base_type is "" or an ancestor of the gold type
           (a generalization: lowers precision, never deletes the true person)
  harmful  anything else (would filter on a wrong attribute)
"wrong learning" = accepted harmful answers.

Usage:
  PYTHONPATH=src python scripts/evaluate_term_decomposer.py --terms eval/ood_terms_holdout.json
"""

import argparse
import json
import time
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional, Sequence

from person_searcher.domain.fashion_graph import FashionConceptGraph
from person_searcher.query.term_decomposer import TermDecomposer
from person_searcher.storage.term_store import TermDecompositionStore

METHODS = [
    "fixed_lexicon",
    "head_noun_rule",
    "llm_verbalized",
    "self_consistency",
    "verify_only",
    "proposed",
    "proposed_adaptive",
]
THRESHOLDS = [round(step * 0.05, 2) for step in range(0, 21)]
DEFAULT_THRESHOLDS = {
    "fixed_lexicon": 1.0,
    "head_noun_rule": 1.0,
    "llm_verbalized": 0.9,
    "self_consistency": 0.8,
    "verify_only": 0.8,
    "proposed": 0.8,
    "proposed_adaptive": 0.8,
}


def judge(graph: FashionConceptGraph, gold: Dict[str, object], category: str, base_type: str) -> str:
    category_ok = any(graph.category_matches(str(gold_category), category) for gold_category in gold["category"])
    if not category_ok:
        return "harmful"
    if base_type in gold["base_type"]:
        return "exact"
    gold_types = [str(gold_type) for gold_type in gold["base_type"] if gold_type]
    if not base_type or any(base_type in graph.ancestors(gold_type) for gold_type in gold_types):
        return "safe"
    return "harmful"


def summarize(rows: Sequence[Dict[str, object]], method: str, threshold: float) -> Dict[str, object]:
    accepted = [
        row for row in rows
        if row[f"{method}_score"] is not None and row[f"{method}_score"] >= threshold
    ]
    exact = sum(row[f"{method}_judgement"] == "exact" for row in accepted)
    safe = sum(row[f"{method}_judgement"] == "safe" for row in accepted)
    harmful = len(accepted) - exact - safe
    total = len(rows)
    return {
        "threshold": threshold,
        "accepted": len(accepted),
        "exact": exact,
        "safe": safe,
        "wrong_learning": harmful,
        "strict_precision": round(exact / len(accepted), 4) if accepted else 0.0,
        "safe_precision": round((exact + safe) / len(accepted), 4) if accepted else 0.0,
        "coverage": round(exact / total, 4) if total else 0.0,
    }


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> Optional[float]:
    positives = [score for score, label in zip(scores, labels) if label]
    negatives = [score for score, label in zip(scores, labels) if not label]
    if not positives or not negatives:
        return None
    wins = sum(
        1.0 if positive > negative else 0.5 if positive == negative else 0.0
        for positive in positives
        for negative in negatives
    )
    return round(wins / (len(positives) * len(negatives)), 4)


def modifier_f1(gold: Sequence[str], predicted: Sequence[str]) -> float:
    gold_set, predicted_set = set(gold), set(predicted)
    if not gold_set and not predicted_set:
        return 1.0
    overlap = len(gold_set & predicted_set)
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(predicted_set), overlap / len(gold_set)
    return 2 * precision * recall / (precision + recall)


def set_method(row, graph, gold, method, answer, score) -> None:
    row[f"{method}_answer"] = list(answer) if answer else None
    row[f"{method}_score"] = score
    row[f"{method}_judgement"] = judge(graph, gold, *answer) if answer else "none"


def evaluate_term(decomposer, graph, gold, samples, seed_base) -> Dict[str, object]:
    term = str(gold["term"])
    row: Dict[str, object] = {"term": term, "split": gold["split"]}
    head = graph.head_noun(term)
    row["head_noun"] = head.surface if head else None

    lexical = graph.lookup(term)
    set_method(row, graph, gold, "fixed_lexicon", lexical[:2] if lexical else None, 1.0 if lexical else None)
    set_method(row, graph, gold, "head_noun_rule",
               (head.category, head.item_type) if head else None, 1.0 if head else None)

    started = time.perf_counter()
    deterministic = decomposer.sample(term, seed=seed_base, temperature=0.0)
    row["deterministic_latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
    set_method(row, graph, gold, "llm_verbalized",
               (deterministic["category"], deterministic["base_type"]) if deterministic else None,
               float(deterministic["confidence"]) if deterministic else None)

    votes, latencies = [], []
    for index in range(samples):
        started = time.perf_counter()
        vote = decomposer.sample(term, seed=seed_base + 1 + index, temperature=decomposer.temperature)
        latencies.append((time.perf_counter() - started) * 1000)
        if vote is not None:
            votes.append(vote)
    row["sampling_latency_ms"] = round(sum(latencies), 1)
    if not votes:
        for method in ("self_consistency", "verify_only", "proposed", "proposed_adaptive"):
            set_method(row, graph, gold, method, None, None)
        return row

    verify = decomposer.aggregate(term, votes, anchor_head=False)
    anchored = decomposer.aggregate(term, votes, anchor_head=True)
    adaptive_votes = votes[:2] if len(votes) >= 2 and (
        (votes[0]["category"], votes[0]["base_type"]) == (votes[1]["category"], votes[1]["base_type"])
    ) else votes
    adaptive = decomposer.aggregate(term, adaptive_votes, anchor_head=True)

    set_method(row, graph, gold, "self_consistency", (verify["category"], verify["base_type"]), verify["agreement"])
    set_method(row, graph, gold, "verify_only", (verify["category"], verify["base_type"]), verify["knowledge_certainty"])
    set_method(row, graph, gold, "proposed", (anchored["category"], anchored["base_type"]), anchored["knowledge_certainty"])
    set_method(row, graph, gold, "proposed_adaptive",
               (adaptive["category"], adaptive["base_type"]), adaptive["knowledge_certainty"])
    row.update(
        {
            "votes": [[vote["category"], vote["base_type"]] for vote in votes],
            "agreement": verify["agreement"],
            "head_check_verify": verify["head_check"],
            "head_check_anchored": anchored["head_check"],
            "modifiers": anchored["modifiers"],
            "modifier_f1": round(modifier_f1(gold["modifiers"], anchored["modifiers"]), 4),
            "adaptive_calls": len(adaptive_votes),
            "adaptive_latency_ms": round(sum(latencies[: len(adaptive_votes)]), 1),
        }
    )
    decomposer.store.put(anchored)
    started = time.perf_counter()
    decomposer.store.get(term)
    row["cache_lookup_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return row


def report_for(rows: List[Dict[str, object]]) -> Dict[str, object]:
    report: Dict[str, object] = {"n": len(rows)}
    if not rows:
        return report
    for method in METHODS:
        scored = [row for row in rows if row[f"{method}_score"] is not None]
        report[method] = {
            "at_default_threshold": summarize(rows, method, DEFAULT_THRESHOLDS[method]),
            "answer_exact_rate": round(
                sum(row[f"{method}_judgement"] == "exact" for row in rows) / len(rows), 4
            ),
            "answer_harmful_rate": round(
                sum(row[f"{method}_judgement"] == "harmful" for row in rows) / len(rows), 4
            ),
            "sweep": [summarize(rows, method, threshold) for threshold in THRESHOLDS],
            "auroc_exact": auroc(
                [float(row[f"{method}_score"]) for row in scored],
                [row[f"{method}_judgement"] == "exact" for row in scored],
            ),
            "auroc_not_harmful": auroc(
                [float(row[f"{method}_score"]) for row in scored],
                [row[f"{method}_judgement"] != "harmful" for row in scored],
            ),
            "distinct_score_values": sorted({round(float(row[f"{method}_score"]), 2) for row in scored}),
        }
    for name, subset in (
        ("with_head", [row for row in rows if row["head_noun"]]),
        ("without_head", [row for row in rows if not row["head_noun"]]),
    ):
        report[name] = {
            "n": len(subset),
            **{method: summarize(subset, method, DEFAULT_THRESHOLDS[method]) for method in METHODS},
        }
    with_votes = [row for row in rows if "adaptive_calls" in row]
    if with_votes:
        report["latency"] = {
            "single_call_ms": round(mean(row["deterministic_latency_ms"] for row in with_votes), 1),
            "full_k_ms": round(mean(row["sampling_latency_ms"] for row in with_votes), 1),
            "adaptive_ms": round(mean(row["adaptive_latency_ms"] for row in with_votes), 1),
            "adaptive_calls_mean": round(mean(row["adaptive_calls"] for row in with_votes), 2),
            "cache_hit_ms": round(mean(row["cache_lookup_ms"] for row in with_votes), 3),
        }
        report["modifier_f1"] = round(mean(row["modifier_f1"] for row in with_votes), 4)
    return report


def print_table(title: str, report: Dict[str, object]) -> None:
    print(f"\n=== {title} (n={report['n']}) ===")
    print(f"{'method':<19}{'exact':>7}{'harm':>6}{'accept':>8}{'wrong':>7}"
          f"{'P_strict':>9}{'P_safe':>8}{'cover':>7}{'AUROC':>7}{'AUROC_h':>8}")
    for method in METHODS:
        entry = report[method]
        summary = entry["at_default_threshold"]
        print(
            f"{method:<19}{entry['answer_exact_rate']:>7.2f}{entry['answer_harmful_rate']:>6.2f}"
            f"{summary['accepted']:>8}{summary['wrong_learning']:>7}{summary['strict_precision']:>9.2f}"
            f"{summary['safe_precision']:>8.2f}{summary['coverage']:>7.2f}"
            f"{str(entry['auroc_exact']):>7}{str(entry['auroc_not_harmful']):>8}"
        )
    if "latency" in report:
        print(f"latency: {report['latency']}  modifier F1: {report.get('modifier_f1')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--terms", type=Path, default=Path("eval/ood_terms_holdout.json"))
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    terms = json.loads(args.terms.read_text(encoding="utf-8"))["terms"]
    if args.limit:
        terms = terms[: args.limit]
    output = args.output or Path(f"artifacts/term_eval_{args.terms.stem}.json")
    graph = FashionConceptGraph()

    runs = []
    for run in range(1, args.runs + 1):
        store_path = Path(f"artifacts/term-eval-{args.terms.stem}-run-{run}.db")
        if store_path.exists():
            store_path.unlink()
        decomposer = TermDecomposer(
            TermDecompositionStore(store_path), graph=graph, model=args.model,
            samples=args.samples, temperature=args.temperature,
        )
        rows = []
        for index, gold in enumerate(terms, start=1):
            row = evaluate_term(decomposer, graph, gold, args.samples, seed_base=run * 1000)
            rows.append(row)
            print(
                f"[run {run}] {index:>2}/{len(terms)} {gold['term']:<12} votes={row.get('votes')} "
                f"verify={row.get('verify_only_answer')}:{row.get('verify_only_judgement')} "
                f"anchored={row.get('proposed_answer')}:{row.get('proposed_judgement')} "
                f"c_k={row.get('proposed_score')} {row.get('head_check_anchored')}",
                flush=True,
            )
        splits = sorted({str(row["split"]) for row in rows})
        runs.append(
            {
                "run": run,
                "rows": rows,
                "all": report_for(rows),
                **{split: report_for([row for row in rows if row["split"] == split]) for split in splits},
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {"terms_file": str(args.terms), "model": args.model, "samples": args.samples,
             "temperature": args.temperature, "default_thresholds": DEFAULT_THRESHOLDS, "runs": runs},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    for run in runs:
        for key in sorted(k for k in run if k not in {"run", "rows"}):
            print_table(f"run {run['run']} / {key}", run[key])
    print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
