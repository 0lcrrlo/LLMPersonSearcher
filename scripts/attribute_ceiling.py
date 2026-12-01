"""How well could ANY attribute-only search do on this gallery?

  python scripts/attribute_ceiling.py --labels eval/attribute_labels_final.json

Assumes a perfect extractor and a perfect query: the target is ranked
uniformly among the gallery people whose labels share its attribute
signature.  Reports the expected R@1/R@5 ceiling for several signatures,
plus random chance.  Explains low absolute numbers caused by a homogeneous
gallery (most people in winter Korean CCTV wear black).
"""

import argparse
import json
from collections import Counter
from pathlib import Path

SIGNATURES = {
    "upper_color": ("upper_color",),
    "upper+lower color": ("upper_color", "lower_color"),
    "colors + types": ("upper_color", "upper_type", "lower_color", "lower_type"),
    "colors + types + bag": ("upper_color", "upper_type", "lower_color", "lower_type", "bag"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", type=Path, default=Path("eval/attribute_labels_final.json"))
    parser.add_argument("--gallery-size", type=int, help="for random chance (default: labeled people)")
    args = parser.parse_args()

    labels = json.loads(args.labels.read_text(encoding="utf-8"))["labels"]
    people = [v for v in labels.values() if not v.get("unusable")]
    n = len(people)
    gallery = args.gallery_size or n
    print(f"people {n}; random chance R@1 {1 / gallery:.3f}, R@5 {min(1, 5 / gallery):.3f} (gallery {gallery})")
    for name, fields in SIGNATURES.items():
        key = lambda v: tuple((v.get(f) or ("none" if f == "bag" else "")) for f in fields)
        counts = Counter(key(v) for v in people)
        sizes = [counts[key(v)] for v in people]
        print(
            f"{name:<22} unique {sum(s == 1 for s in sizes) / n:.2f}  mean group {sum(sizes) / n:5.1f}  "
            f"ceiling R@1 {sum(1 / s for s in sizes) / n:.2f}  R@5 {sum(min(1, 5 / s) for s in sizes) / n:.2f}"
        )


if __name__ == "__main__":
    main()
