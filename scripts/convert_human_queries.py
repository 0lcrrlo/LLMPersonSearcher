"""Convert the query sheet export (eval/human_queries.json) to the E2 gold format.

  python scripts/convert_human_queries.py

Format-only changes, no change of meaning:
* untyped accessories use the category as type (bag / hat / shoes), untyped
  clothing an empty type - the same convention as eval/graph_queries.json;
* a type disjunction the sheet could not express ("코트나 재킷",
  "크로스백 아니면 백팩") becomes one item with several acceptable types
  (listed in DISJUNCTIONS by query id);
* relations keep the sheet's item indices.
"""

import argparse
import json
from pathlib import Path

SOURCE = Path("eval/human_queries.json")
TARGET = Path("eval/human_graph_queries.json")
ACCESSORY = {"bag", "hat", "shoes"}
# query id -> (indices of items to merge, acceptable types)
DISJUNCTIONS = {
    "eval/human_queries.json": {
        "h24": ([0, 1], ["coat", "jacket"]),
        "h20": ([1], ["cross_body_bag", "backpack", "bag"]),
    },
    # "4~50대 또는 60대 이상": the second age group was entered in the gender row
    "eval/human_queries_test2.json": {
        "h22": ([1, 2], ["middle_aged", "older"]),
    },
}


def convert_item(item):
    category = item["category"]
    item_type = item.get("item_type") or ""
    if item_type == "other":
        item_type = item.get("other", "")
    if not item_type and category in ACCESSORY:
        item_type = category
    colors = [c for c in (item.get("color1"), item.get("color2")) if c]
    return {"category": [category], "item_type": [item_type], "colors": colors,
            "polarity": item["polarity"], "band": item["band"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--target", type=Path, default=TARGET)
    args = parser.parse_args()
    queries = json.loads(args.source.read_text(encoding="utf-8"))["queries"]
    converted = []
    for query in queries:
        items = [convert_item(item) for item in query["items"]]
        relations = [dict(r) for r in query.get("relations") or []]
        disjunctions = DISJUNCTIONS.get(args.source.as_posix(), {})
        if query["id"] in disjunctions:
            indices, types = disjunctions[query["id"]]
            merged = dict(items[indices[0]], item_type=types)
            keep = [i for i in range(len(items)) if i not in indices[1:]]
            items = [merged if i == indices[0] else items[i] for i in keep]
            remap = {old: new for new, old in enumerate(keep)}
            relations = [{"outer": remap[r["outer"]], "inner": remap[r["inner"]]} for r in relations
                         if r["outer"] in remap and r["inner"] in remap]
        converted.append({
            "id": query["id"], "split": "human", "type": query["style"], "query": query["query"].strip(),
            "detection_id": query["detection_id"], "crop_path": query["crop_path"],
            "items": items, "relations": relations,
        })
    args.target.write_text(json.dumps({
        "description": "Witness-style queries written by a person looking at held-out test crops, with gold "
                       "conditions written from the sentence before any system output was seen. "
                       "Converted from eval/human_queries.json by scripts/convert_human_queries.py.",
        "queries": converted,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(converted)} queries, {sum(len(q['items']) for q in converted)} items -> {args.target}")


if __name__ == "__main__":
    main()
