"""E2: Parse witness-style queries into constraint graphs and score them.

Views scored from the same LLM call:
  llm_only  - the LLM's own polarity/certainty labels
  fused     - LLM cross-checked with the Korean cue rules (proposed)
Optional baseline (--with-legacy): the existing flat OllamaQueryParser, which
cannot express negation, forgetting or hedging (everything is positive/hard).

Usage:
  PYTHONPATH=src python scripts/evaluate_graph_parser.py --split test
"""

import argparse
import json
import time
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional, Sequence

from person_searcher.domain.constraint_graph import ConstraintGraph, ItemNode
from person_searcher.domain.vocabulary import CATEGORY_MATCH_GROUP
from person_searcher.query.graph_parser import OllamaGraphParser
from person_searcher.query.term_decomposer import TermDecomposer
from person_searcher.storage.term_store import TermDecompositionStore

HARD_THRESHOLD = 0.8


def band_of(item: ItemNode) -> str:
    return "hard" if item.speaker_certainty >= HARD_THRESHOLD else "soft"


def category_ok(gold: Dict[str, object], predicted: ItemNode) -> bool:
    allowed = set()
    for category in gold["category"]:
        allowed.update(CATEGORY_MATCH_GROUP.get(category, (category,)))
    return predicted.category in allowed


def pair_score(gold: Dict[str, object], predicted: ItemNode) -> float:
    if not category_ok(gold, predicted):
        return -1.0
    score = 1.0
    score += 2.0 if gold["polarity"] == predicted.polarity else 0.0
    score += 1.0 if predicted.item_type in gold["item_type"] else 0.0
    score += 1.0 if set(gold["colors"]) & set(predicted.colors) else 0.0
    score += 0.5 if set(gold["colors"]) == set(predicted.colors) else 0.0
    return score


def align(gold_items: Sequence[Dict[str, object]], predicted: Sequence[ItemNode]):
    pairs = []
    for gold_index, gold in enumerate(gold_items):
        for predicted_index, item in enumerate(predicted):
            score = pair_score(gold, item)
            if score >= 0:
                pairs.append((score, gold_index, predicted_index))
    pairs.sort(reverse=True)
    used_gold, used_predicted, matched = set(), set(), []
    for _, gold_index, predicted_index in pairs:
        if gold_index in used_gold or predicted_index in used_predicted:
            continue
        used_gold.add(gold_index)
        used_predicted.add(predicted_index)
        matched.append((gold_items[gold_index], predicted[predicted_index]))
    return matched


def score_graph(gold_items: Sequence[Dict[str, object]], graph: ConstraintGraph) -> Dict[str, object]:
    matched = align(gold_items, graph.items)
    detail = []
    for gold, item in matched:
        polarity_ok = gold["polarity"] == item.polarity
        band_ok = None
        if gold["polarity"] != "unknown" and polarity_ok:
            band_ok = gold["band"] == band_of(item)
        type_ok = item.item_type in gold["item_type"]
        colors_ok = set(gold["colors"]) == set(item.colors)
        exact = type_ok and colors_ok and polarity_ok and band_ok is not False
        detail.append(
            {
                "gold_polarity": gold["polarity"],
                "gold_band": gold["band"],
                "pred": {
                    "category": item.category,
                    "item_type": item.item_type,
                    "colors": item.colors,
                    "polarity": item.polarity,
                    "speaker_certainty": item.speaker_certainty,
                    "knowledge_certainty": item.knowledge_certainty,
                },
                "type_ok": type_ok,
                "colors_ok": colors_ok,
                "polarity_ok": polarity_ok,
                "band_ok": band_ok,
                "exact": exact,
            }
        )
    return {
        "gold": len(gold_items),
        "predicted": len(graph.items),
        "matched": len(matched),
        "detail": detail,
        "query_exact": len(matched) == len(gold_items) == len(graph.items)
        and all(entry["exact"] for entry in detail),
    }


def aggregate(results: Sequence[Dict[str, object]]) -> Dict[str, object]:
    gold = sum(result["gold"] for result in results)
    predicted = sum(result["predicted"] for result in results)
    matched = sum(result["matched"] for result in results)
    details = [entry for result in results for entry in result["detail"]]

    def rate(values: List[bool]) -> Optional[float]:
        return round(sum(values) / len(values), 4) if values else None

    precision = matched / predicted if predicted else 0.0
    recall = matched / gold if gold else 0.0
    by_polarity = {}
    for polarity in ("positive", "negative", "unknown"):
        subset = [entry for entry in details if entry["gold_polarity"] == polarity]
        by_polarity[polarity] = {
            "n": len(subset),
            "polarity_acc": rate([entry["polarity_ok"] for entry in subset]),
        }
    band_entries = [entry for entry in details if entry["band_ok"] is not None]
    soft_entries = [entry for entry in band_entries if entry["gold_band"] == "soft"]
    hard_entries = [entry for entry in band_entries if entry["gold_band"] == "hard"]
    return {
        "items_gold": gold,
        "item_precision": round(precision, 4),
        "item_recall": round(recall, 4),
        "item_f1": round(2 * precision * recall / (precision + recall), 4)
        if precision + recall
        else 0.0,
        "type_acc": rate([entry["type_ok"] for entry in details]),
        "color_exact_acc": rate([entry["colors_ok"] for entry in details]),
        "polarity_acc": rate([entry["polarity_ok"] for entry in details]),
        "polarity_by_gold": by_polarity,
        "band_acc": rate([entry["band_ok"] for entry in band_entries]),
        "soft_recall": rate([entry["band_ok"] for entry in soft_entries]),
        "hard_recall": rate([entry["band_ok"] for entry in hard_entries]),
        "item_exact_acc": rate([entry["exact"] for entry in details]),
        "query_exact_acc": rate([result["query_exact"] for result in results]),
    }


def flat_graph(graph: ConstraintGraph) -> ConstraintGraph:
    """Same LLM output squeezed into a flat schema: no negation/forgetting,
    every remaining condition treated as certain (fair same-LLM baseline)."""

    items = [
        item.model_copy(update={"speaker_certainty": 1.0})
        for item in graph.items
        if item.polarity == "positive"
    ]
    return ConstraintGraph(query=graph.query, items=items)


def legacy_graph(query: str, parser) -> ConstraintGraph:
    condition = parser.parse(query)
    items = []
    for group, conditions in (("clothing", condition.clothing), ("accessories", condition.accessories)):
        for item in conditions:
            items.append(
                ItemNode(
                    node_id=f"l{len(items)}",
                    group=group,
                    category=item.category,
                    item_type=item.item_type,
                    colors=list(item.colors),
                    polarity="positive",
                    speaker_certainty=1.0,
                )
            )
    return ConstraintGraph(query=query, items=items)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--queries", type=Path, default=Path("eval/graph_queries.json"))
    parser.add_argument("--split", choices=["dev", "test", "human", "all"], default="test")
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--samples", type=int, default=3, help="decomposer self-consistency k")
    parser.add_argument("--term-db", type=Path, default=Path("artifacts/graph-eval-terms.db"))
    parser.add_argument("--keep-term-db", action="store_true", help="reuse learned terms (warm cache)")
    parser.add_argument("--with-legacy", action="store_true")
    parser.add_argument("--fusion", choices=["asymmetric", "symmetric"], default="asymmetric")
    parser.add_argument("--output", type=Path, default=Path("artifacts/graph_parser_evaluation.json"))
    args = parser.parse_args()

    queries = json.loads(args.queries.read_text(encoding="utf-8"))["queries"]
    if args.split != "all":
        queries = [query for query in queries if query["split"] == args.split]

    if args.term_db.exists() and not args.keep_term_db:
        args.term_db.unlink()
    decomposer = TermDecomposer(
        TermDecompositionStore(args.term_db), model=args.model, samples=args.samples
    )
    graph_parser = OllamaGraphParser(model=args.model, decomposer=decomposer, fusion=args.fusion)
    legacy_parser = None
    if args.with_legacy:
        from person_searcher.query.ollama_parser import OllamaQueryParser

        legacy_parser = OllamaQueryParser(model=args.model)

    records = []
    for index, query in enumerate(queries, start=1):
        record: Dict[str, object] = {"id": query["id"], "type": query["type"], "query": query["query"]}
        try:
            fused, trace = graph_parser.parse_with_trace(query["query"])
            record["fused"] = score_graph(query["items"], fused)
            record["flat"] = score_graph(query["items"], flat_graph(fused))
            record["llm_only"] = score_graph(query["items"], trace.llm_only_graph)
            record["latency_ms"] = trace.latency_ms
            record["llm_calls"] = trace.llm_calls
            record["term_resolutions"] = trace.term_resolutions
            record["graph"] = fused.model_dump()
        except ValueError as exc:
            record["error"] = str(exc)
        if legacy_parser is not None:
            started = time.perf_counter()
            try:
                record["legacy"] = score_graph(query["items"], legacy_graph(query["query"], legacy_parser))
            except ValueError as exc:
                record["legacy_error"] = str(exc)
            record["legacy_latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        records.append(record)
        fused_result = record.get("fused", {})
        print(
            f"{index:>2}/{len(queries)} {query['id']} [{query['type']:<8}] "
            f"exact={fused_result.get('query_exact')} calls={record.get('llm_calls')} "
            f"{record.get('latency_ms')}ms  {query['query']}",
            flush=True,
        )

    ok = [record for record in records if "fused" in record]
    summary: Dict[str, object] = {
        "n_queries": len(queries),
        "parse_failures": len(records) - len(ok),
        "latency_ms_mean": round(mean(record["latency_ms"] for record in ok), 1) if ok else None,
        "llm_calls_mean": round(mean(record["llm_calls"] for record in ok), 2) if ok else None,
        "views": {},
        "by_type": {},
    }
    views = ["flat", "llm_only", "fused"] + (["legacy"] if args.with_legacy else [])
    for view in views:
        summary["views"][view] = aggregate([record[view] for record in records if view in record])
    for query_type in sorted({record["type"] for record in records}):
        subset = [record for record in records if record["type"] == query_type]
        summary["by_type"][query_type] = {
            view: aggregate([record[view] for record in subset if view in record]) for view in views
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"model": args.model, "split": args.split, "summary": summary, "records": records},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n=== {args.split} split: {len(queries)} queries ===")
    keys = ["item_f1", "type_acc", "color_exact_acc", "polarity_acc", "band_acc",
            "soft_recall", "item_exact_acc", "query_exact_acc"]
    print(f"{'view':<10}" + "".join(f"{key[:12]:>13}" for key in keys))
    for view in views:
        values = summary["views"][view]
        print(f"{view:<10}" + "".join(f"{str(values[key]):>13}" for key in keys))
    print(f"latency mean {summary['latency_ms_mean']} ms, llm calls mean {summary['llm_calls_mean']}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
