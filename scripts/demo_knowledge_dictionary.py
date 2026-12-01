import argparse
import json
from pathlib import Path

from person_searcher.query.knowledge_resolver import (
    OllamaFashionTermResolver,
    UnknownFashionTermDetector,
)
from person_searcher.storage.knowledge_dictionary import KnowledgeDictionary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Demonstrate OOD fashion-term learning through Ollama."
    )
    parser.add_argument(
        "query",
        nargs="?",
        default="크롭톱에 버뮤다 팬츠를 입은 사람 찾아줘",
    )
    parser.add_argument("--database", type=Path, default=Path("artifacts/search.db"))
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--threshold", type=float, default=0.9)
    args = parser.parse_args()
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1.")

    dictionary = KnowledgeDictionary(args.database)
    dictionary.initialize()
    detector = UnknownFashionTermDetector(dictionary.known_terms())
    unknown_terms = detector.detect(args.query)
    resolver = OllamaFashionTermResolver(
        dictionary,
        model=args.model,
        threshold=args.threshold,
    )

    print("[1] Natural-language query")
    print(args.query)
    print("\n[2] Unknown fashion terms")
    print(json.dumps(unknown_terms, ensure_ascii=False))

    results = [resolver.resolve(term) for term in unknown_terms]
    print("\n[3] Dictionary resolution")
    print(json.dumps(results, ensure_ascii=False, indent=2))

    print("\n[4] Next-query behavior")
    if unknown_terms:
        print(
            "Verified terms would use cached dictionary lookup; "
            "unverified terms would remain outside standard SQL."
        )


if __name__ == "__main__":
    main()
