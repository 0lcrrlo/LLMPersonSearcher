import argparse
import json
import time
from pathlib import Path

from person_searcher.domain.models import PersonSearchCondition
from person_searcher.query.ollama_parser import OllamaQueryParser
from person_searcher.query.router import SearchRouter
from person_searcher.query.translation import translate_fashion_query


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Demonstrate confidence-aware SQL/multimodal routing."
    )
    parser.add_argument(
        "query",
        nargs="?",
        default="크롭톱과 버뮤다 팬츠를 입은 사람이 어두운 CCTV에서 흘러가듯 보이는 사람",
    )
    parser.add_argument("--database", type=Path, default=Path("artifacts/search.db"))
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--force-multimodal", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    condition = OllamaQueryParser(model=args.model).parse(args.query)
    router = SearchRouter(args.database)
    unknown_terms = [
        term
        for term in ("크롭톱", "버뮤다 팬츠")
        if term in args.query
    ]
    resolved_terms = []
    for term in unknown_terms:
        resolved = router.dictionary.resolve(term)
        if resolved is not None:
            resolved_terms.append(resolved)

    route = router.route(
        args.query,
        condition,
        unknown_terms=unknown_terms,
        resolved_terms=resolved_terms,
        force_multimodal=args.force_multimodal,
    )
    latency = (time.perf_counter() - started) * 1000
    router.execute(
        args.query,
        route,
        result_count=0,
        unknown_terms=unknown_terms,
        resolved_terms=resolved_terms,
        latency_ms=latency,
    )

    print("[1] Parsed condition")
    print(json.dumps(condition.model_dump(), ensure_ascii=False, indent=2))
    print("\n[2] Unknown/dictionary terms")
    print(json.dumps({
        "unknown_terms": unknown_terms,
        "resolved_terms": resolved_terms,
    }, ensure_ascii=False, indent=2))
    print("\n[3] English CLIP preprocessing")
    print(translate_fashion_query(args.query))
    print("\n[4] Selected route")
    print(route.value)


if __name__ == "__main__":
    main()
