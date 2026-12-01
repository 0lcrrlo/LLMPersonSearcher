"""Search CCTV crops with an uncertainty-aware constraint graph.

  PYTHONPATH=src python scripts/search_graph.py \
      "아마 남색 패딩이었던 것 같은데 검정일 수도 있어요, 모자는 안 썼어요"

Prints the parsed graph (c_s, c_k, weight, route per edge), any relaxation
steps, and ranked detections with a per-edge explanation.  Add --clip to
re-rank modifiers (크롭, 오버핏, ...) with OpenCLIP, --dot to dump Graphviz.
"""

import argparse
import json
import sqlite3
import time
from pathlib import Path

from person_searcher.query.graph_parser import OllamaGraphParser
from person_searcher.query.router import SearchRoute, SearchRouter
from person_searcher.query.term_decomposer import TermDecomposer
from person_searcher.retrieval import EdgeRoute, ExecutorConfig, GraphSearchExecutor
from person_searcher.storage.term_store import TermDecompositionStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query")
    parser.add_argument("--database", type=Path, default=Path("artifacts/search.db"))
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--hard-threshold", type=float, default=0.8)
    parser.add_argument("--clip", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dot", action="store_true")
    parser.add_argument("--attribute-source", help="e.g. vlm:qwen2.5vl:3b (default: all rows)")
    args = parser.parse_args()

    if not args.database.exists():
        parser.error(f"Database does not exist: {args.database}")

    started = time.perf_counter()
    decomposer = TermDecomposer(
        TermDecompositionStore(args.database), model=args.model, samples=args.samples
    )
    graph_parser = OllamaGraphParser(model=args.model, decomposer=decomposer)
    try:
        graph, trace = graph_parser.parse_with_trace(args.query)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"Parsing failed: {exc}") from exc

    embedder = cache = None
    if args.clip:
        from person_searcher.vision.multimodal import EmbeddingCache, OpenCLIPEmbedder

        embedder = OpenCLIPEmbedder(device=args.device)
        cache = EmbeddingCache(args.database)
        cache.initialize()
    executor = GraphSearchExecutor(
        args.database,
        config=ExecutorConfig(
            hard_threshold=args.hard_threshold, attribute_source=args.attribute_source
        ),
        embedder=embedder,
        embedding_cache=cache,
    )
    try:
        outcome = executor.search(graph, limit=args.limit)
    except sqlite3.Error as exc:
        raise SystemExit(f"Search failed: {exc}") from exc
    total_ms = (time.perf_counter() - started) * 1000

    print("[1] Constraint graph")
    for edge in outcome.plan:
        item = edge.item
        print(
            f"  {item.node_id} {item.polarity:<8} {item.category:<10} {item.item_type or '-':<14}"
            f" colors={item.colors} mods={item.modifiers} surface='{item.surface}'\n"
            f"      c_s={item.speaker_certainty:.2f} c_k={item.knowledge_certainty:.2f}"
            f" w={edge.weight:.2f} -> {edge.route.value}{' +clip' if edge.use_clip else ''}"
            f"  notes={item.notes}"
        )
    for relation in graph.relations:
        print(f"  {relation.source} --{relation.type}--> {relation.target}")
    if trace.term_resolutions:
        print("\n[2] Learned terms")
        print(json.dumps(trace.term_resolutions, ensure_ascii=False, indent=2))
    if outcome.relaxation_steps:
        print("\n[3] Relaxation")
        for step in outcome.relaxation_steps:
            print(f"  {step}")
    if outcome.clip_prompt:
        print(f"\n[4] CLIP prompt: {outcome.clip_prompt} ({'applied' if embedder else 'not applied, use --clip'})")

    print(f"\n[5] Results ({len(outcome.results)} of {outcome.candidate_count} candidates)")
    for row in outcome.results:
        matches = ", ".join(f"{entry['node']}={entry['match']:.2f}" for entry in row["explanation"])
        print(
            f"  #{row['id']:<5} score={row['score']:.3f} video={row['video_id']} "
            f"frame={row['frame_number']}  [{matches}]  {row['crop_path']}"
        )
    print(
        f"\nparse {trace.latency_ms:.0f} ms ({trace.llm_calls} LLM calls), "
        f"search {outcome.latency_ms:.1f} ms, total {total_ms:.0f} ms"
    )
    if args.dot:
        print("\n" + graph.to_dot())

    routes = outcome.route_summary()
    legacy_route = (
        SearchRoute.MULTIMODAL_FALLBACK
        if not routes.get(EdgeRoute.HARD_FILTER.value) and not routes.get(EdgeRoute.SOFT_SCORE.value)
        else SearchRoute.DICTIONARY_SQL
        if trace.term_resolutions
        else SearchRoute.STANDARD_SQL
    )
    SearchRouter(args.database).execute(
        args.query,
        legacy_route,
        result_count=len(outcome.results),
        unknown_terms=[entry["term"] for entry in trace.term_resolutions],
        resolved_terms=[json.dumps(routes)],
        latency_ms=total_ms,
    )


if __name__ == "__main__":
    main()
