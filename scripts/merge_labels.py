"""Merge adjudicated labels over the primary annotator's labels.

  python scripts/merge_labels.py eval/attribute_labels.json eval/attribute_labels_adjudicated.json \
      --output eval/attribute_labels_final.json

Every crop keeps the primary label unless the adjudication file has an entry
for it, in which case the adjudicated entry wins.
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("primary", type=Path)
    parser.add_argument("adjudicated", type=Path)
    parser.add_argument("--output", type=Path, default=Path("eval/attribute_labels_final.json"))
    args = parser.parse_args()

    primary = json.loads(args.primary.read_text(encoding="utf-8"))["labels"]
    adjudicated = json.loads(args.adjudicated.read_text(encoding="utf-8"))["labels"]
    primary = {Path(k).as_posix(): v for k, v in primary.items()}
    adjudicated = {Path(k).as_posix(): v for k, v in adjudicated.items()}
    unknown = sorted(set(adjudicated) - set(primary))
    if unknown:
        raise SystemExit(f"Adjudicated crops missing from primary labels: {unknown[:3]}")
    merged = {**primary, **adjudicated}
    args.output.write_text(
        json.dumps({"labels": merged, "adjudicated": sorted(adjudicated)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    changed = sum(primary[k] != adjudicated[k] for k in adjudicated)
    print(f"{len(merged)} labels, {len(adjudicated)} adjudicated ({changed} changed) -> {args.output}")


if __name__ == "__main__":
    main()
