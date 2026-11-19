"""E1: Can the self-learning dictionary tell right mappings from wrong ones?

Compares the acceptance signal used to decide whether a learned term is
trusted (verified) or not:

  fixed_lexicon   exact lookup only (conventional fixed schema)
  head_noun_rule  category/type of the Korean head noun, no LLM
  llm_verbalized  one deterministic LLM call, accept if self-reported conf >= t
  self_consistency  k sampled calls, accept if majority agreement >= t
  proposed        agreement x head-noun consistency x schema validity >= t

Correctness is judged on closed fields (category and base_type) so synonym
spellings (flare_skirt vs flared_skirt) no longer count as errors.

Usage:
  PYTHONPATH=src python scripts/evaluate_term_decomposer.py --samples 5
"""

import argparse
import json
import time
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional, Sequence, Tuple

from person_searcher.domain.fashion_graph import FashionConceptGraph
from person_searcher.query.term_decomposer import TermDecomposer
from person_searcher.storage.term_store import TermDecompositionStore

THRESHOLDS = [round(step * 0.05, 2) for step in range(0, 21)]
DEFAULT_THRESHOLDS = {"llm_verbalized": 0.9, "self_consistency": 0.8, "proposed": 0.8}


def is_correct(gold: Dict[str, object], category: str, base_type: str) -> bool:
    return category in gold["category"] and base_type in gold["base_type"]


def summarize(rows: Sequence[Dict[str, object]], method: str, threshold: float) -> Dict[str, object]:
    accepted = [row for row in rows if row[f"{method}_score"] is not None
                and row[f"{method}_score"] >= threshold]
    correct = [row for row in accepted if row[f"{method}_correct"]]
    total = len(rows)
    return {
        "threshold": threshold,
        "accepted": len(accepted),
        "correct": len(correct),
        "wrong_learning": len(accepted) - len(correct),
        "precision": round(len(correct) / len(accepted), 4) if accepted else 0.0,
        "coverage": round(len(correct) / total, 4) if total else 0.0,
    }


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> Optional[float]:
    """Probability that a correct answer scores higher than a wrong one."""

    positives = [score for score, label in zip(scores, labels) if label]
    negatives = [score for score, label in zip(scores, labels) if not label]
    if not positives or not negatives:
        return None
    wins = 0.0
    for positive in positives:
        for negative in negatives:
            wins += 1.0 if positive > negative else 0.5 if positive == negative else 0.0
    return round(wins / (len(positives) * len(negatives)), 4)


def modifier_f1(gold: Sequence[str], predicted: Sequence[str]) -> float:
    gold_set, predicted_set = set(gold), set(predicted)
    if not gold_set and not predicted_set:
        return 1.0
    overlap = len(gold_set & predicted_set)
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted_set)
    recall = overlap / len(gold_set)
    return 2 * precision * recall / (precision + recall)


def evaluate_term(
    decomposer: TermDecomposer,
    graph: FashionConceptGraph,
    gold: Dict[str, object],
    samples: int,
    seed_base: int,
) -> Dict[str, object]:
    term = str(gold["term"])
    row: Dict[str, object] = {"term": term, "split": gold["split"]}

    lexical = graph.lookup(term)
    row["fixed_lexicon_score"] = 1.0 if lexical else None
    row["fixed_lexicon_correct"] = bool(lexical) and is_correct(gold, lexical[0], lexical[1])

    head = graph.head_noun(term)
    row["head_noun"] = head.surface if head else None
    row["head_noun_rule_score"] = 1.0 if head else None
    row["head_noun_rule_correct"] = bool(head) and is_correct(gold, head.category, head.item_type)

    started = time.perf_counter()
    deterministic = decomposer.sample(term, seed=seed_base, temperature=0.0)
    row["deterministic_latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
    if deterministic:
        row["llm_answer"] = [deterministic["category"], deterministic["base_type"]]
        row["llm_verbalized_score"] = float(deterministic["confidence"])
        row["llm_verbalized_correct"] = is_correct(
            gold, str(deterministic["category"]), str(deterministic["base_type"])
        )
    else:
        row["llm_answer"] = None
        row["llm_verbalized_score"] = None
        row["llm_verbalized_correct"] = False

    started = time.perf_counter()
    votes = [
        vote
        for vote in (
            decomposer.sample(term, seed=seed_base + 1 + index, temperature=decomposer.temperature)
            for index in range(samples)
        )
        if vote is not None
    ]
    row["sampling_latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
    if votes:
        record = decomposer.aggregate(term, votes)
        majority_correct = is_correct(gold, str(record["category"]), str(record["base_type"]))
        row.update(
            {
                "majority_answer": [record["category"], record["base_type"]],
                "modifiers": record["modifiers"],
                "agreement": record["agreement"],
                "head_check": record["head_check"],
                "schema_valid": record["schema_valid"],
                "knowledge_certainty": record["knowledge_certainty"],
                "status": record["learning_status"],
                "self_consistency_score": record["agreement"],
                "self_consistency_correct": majority_correct,
                "proposed_score": record["knowledge_certainty"],
                "proposed_correct": majority_correct,
                "modifier_f1": round(modifier_f1(gold["modifiers"], record["modifiers"]), 4),
            }
        )
        decomposer.store.put(record)
    else:
        row.update(
            {
                "self_consistency_score": None,
                "self_consistency_correct": False,
                "proposed_score": None,
                "proposed_correct": False,
            }
        )
    started = time.perf_counter()
    decomposer.store.get(term)
    row["cache_lookup_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return row


def report_for(rows: List[Dict[str, object]]) -> Dict[str, object]:
    methods = ["fixed_lexicon", "head_noun_rule", "llm_verbalized", "self_consistency", "proposed"]
    report: Dict[str, object] = {"n": len(rows)}
    for method in methods:
        default = DEFAULT_THRESHOLDS.get(method, 1.0)
        scored = [row for row in rows if row[f"{method}_score"] is not None]
        entry = {
            "at_default_threshold": summarize(rows, method, default),
            "answer_accuracy": round(
                sum(bool(row[f"{method}_correct"]) for row in rows) / len(rows), 4
            ) if rows else 0.0,
        }
        if method in DEFAULT_THRESHOLDS:
            entry["sweep"] = [summarize(rows, method, threshold) for threshold in THRESHOLDS]
            entry["auroc"] = auroc(
                [float(row[f"{method}_score"]) for row in scored],
                [bool(row[f"{method}_correct"]) for row in scored],
            )
            entry["distinct_score_values"] = sorted(
                {round(float(row[f"{method}_score"]), 2) for row in scored}
            )
        report[method] = entry
    with_head = [row for row in rows if row.get("head_noun")]
    without_head = [row for row in rows if not row.get("head_noun")]
    report["by_head_noun"] = {
        "with_head": {"n": len(with_head), "proposed": summarize(with_head, "proposed", 0.8)},
        "without_head": {"n": len(without_head), "proposed": summarize(without_head, "proposed", 0.8)},
    }
    modifier_scores = [row["modifier_f1"] for row in rows if row.get("proposed_correct")]
    report["modifier_f1_on_correct"] = round(mean(modifier_scores), 4) if modifier_scores else None
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--terms", type=Path, default=Path("eval/ood_terms.json"))
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, default=Path("artifacts/term_decomposer_evaluation.json"))
    args = parser.parse_args()

    terms = json.loads(args.terms.read_text(encoding="utf-8"))["terms"]
    if args.limit:
        terms = terms[: args.limit]
    graph = FashionConceptGraph()

    runs = []
    for run in range(1, args.runs + 1):
        store_path = Path(f"artifacts/term-eval-run-{run}.db")
        if store_path.exists():
            store_path.unlink()
        decomposer = TermDecomposer(
            TermDecompositionStore(store_path),
            graph=graph,
            model=args.model,
            samples=args.samples,
            temperature=args.temperature,
        )
        rows = []
        for index, gold in enumerate(terms, start=1):
            row = evaluate_term(decomposer, graph, gold, args.samples, seed_base=run * 1000)
            rows.append(row)
            print(
                f"[run {run}] {index:>2}/{len(terms)} {gold['term']:<12} "
                f"llm={row.get('llm_answer')} conf={row.get('llm_verbalized_score')} "
                f"maj={row.get('majority_answer')} agr={row.get('agreement')} "
                f"head={row.get('head_check')} c_k={row.get('knowledge_certainty')} "
                f"ok={row.get('proposed_correct')}",
                flush=True,
            )
        runs.append(
            {
                "run": run,
                "rows": rows,
                "all": report_for(rows),
                "dev": report_for([row for row in rows if row["split"] == "dev"]),
                "test": report_for([row for row in rows if row["split"] == "test"]),
            }
        )

    output = {
        "model": args.model,
        "samples": args.samples,
        "temperature": args.temperature,
        "default_thresholds": DEFAULT_THRESHOLDS,
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== test split, run 1 ===")
    test = runs[0]["test"]
    header = f"{'method':<18}{'acc':>6}{'accept':>8}{'wrong':>7}{'prec':>7}{'cover':>7}{'AUROC':>7}"
    print(header)
    for method in ["fixed_lexicon", "head_noun_rule", "llm_verbalized", "self_consistency", "proposed"]:
        entry = test[method]
        summary = entry["at_default_threshold"]
        print(
            f"{method:<18}{entry['answer_accuracy']:>6.2f}{summary['accepted']:>8}"
            f"{summary['wrong_learning']:>7}{summary['precision']:>7.2f}"
            f"{summary['coverage']:>7.2f}{str(entry.get('auroc', '-')):>7}"
        )
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
