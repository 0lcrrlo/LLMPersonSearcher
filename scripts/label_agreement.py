"""Inter-annotator agreement between two label exports.

  PYTHONPATH=src python scripts/label_agreement.py eval/attribute_labels.json eval/attribute_labels_b.json

Reports, on crops both annotators found usable: per-field raw agreement and
Cohen's kappa, plus agreement on the "unusable" decision itself.  Report this
alongside model accuracy so readers can see how reliable the ground truth is.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

FIELDS = ("upper_color", "upper_type", "lower_color", "lower_type", "bag", "bag_color")


def load(path: Path) -> Dict[str, dict]:
    labels = json.loads(path.read_text(encoding="utf-8"))["labels"]
    return {Path(key).as_posix(): value for key, value in labels.items()}


def value(entry: dict, field: str) -> str:
    raw = entry.get(field, "") or ""
    return "none" if field == "bag" and raw == "" else raw


def kappa(pairs: List[Tuple[str, str]]) -> Optional[float]:
    if not pairs:
        return None
    observed = sum(a == b for a, b in pairs) / len(pairs)
    left = Counter(a for a, _ in pairs)
    right = Counter(b for _, b in pairs)
    expected = sum(left[k] * right[k] for k in left) / (len(pairs) ** 2)
    if expected >= 1.0:
        return 1.0
    return round((observed - expected) / (1 - expected), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    first, second = load(args.first), load(args.second)
    shared = sorted(set(first) & set(second))
    unusable_pairs = [(str(bool(first[k].get("unusable"))), str(bool(second[k].get("unusable")))) for k in shared]
    both_usable = [k for k in shared if not first[k].get("unusable") and not second[k].get("unusable")]

    report = {
        "shared_crops": len(shared),
        "both_usable": len(both_usable),
        "unusable_agreement": round(sum(a == b for a, b in unusable_pairs) / len(unusable_pairs), 4)
        if unusable_pairs else None,
        "unusable_kappa": kappa(unusable_pairs),
        "fields": {},
        "disagreements": [],
    }
    for field in FIELDS:
        pairs = [(value(first[k], field), value(second[k], field)) for k in both_usable]
        report["fields"][field] = {
            "agreement": round(sum(a == b for a, b in pairs) / len(pairs), 4) if pairs else None,
            "kappa": kappa(pairs),
        }
    for key in both_usable:
        diff = {f: [value(first[key], f), value(second[key], f)] for f in FIELDS
                if value(first[key], f) != value(second[key], f)}
        if diff:
            report["disagreements"].append({"crop_path": key, "diff": diff})

    print(f"shared {report['shared_crops']}, both usable {report['both_usable']}, "
          f"unusable agreement {report['unusable_agreement']} (kappa {report['unusable_kappa']})")
    for field, values in report["fields"].items():
        print(f"  {field:<12} agreement {values['agreement']}  kappa {values['kappa']}")
    print(f"  crops with any disagreement: {len(report['disagreements'])}")
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
