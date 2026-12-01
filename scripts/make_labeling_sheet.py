"""Build a local, offline HTML sheet for labeling clothing ground truth.

  PYTHONPATH=src python scripts/make_labeling_sheet.py --database artifacts/eval.db --count 150

Open the printed HTML file in a browser (nothing is uploaded anywhere), pick
the attributes for each crop, and press "Export JSON".  Save the file as
eval/attribute_labels.json; scripts/evaluate_attributes.py scores extractors
against it.  Progress is kept in the browser's localStorage between sessions.
Labels are keyed by crop_path so they survive re-ingestion into another DB.

Adjudication: ``--compare A.json B.json`` lists only crops where two annotators
disagree, shows both answers on each card, and pre-fills annotator A's labels.

``--schema extra --usable-from eval/attribute_labels_final.json`` labels the
fine-grained cues used by clarifying questions (upper pattern, shoe colour,
hat) on every usable crop.
"""

import argparse
import html
import json
import os
import random
import sqlite3
from contextlib import closing
from pathlib import Path
from urllib.parse import quote

from person_searcher.domain.vocabulary import COLORS

UPPER = ["", "t_shirt", "shirt", "hoodie", "sweater", "dress", "jacket", "coat", "padded_coat", "anorak"]
LOWER = ["", "pants", "jeans", "leggings", "shorts", "skirt"]
BAG = ["none", "backpack", "cross_body_bag", "tote_bag", "bag"]
COLOR_OPTIONS = ["", *COLORS]
PATTERN = ["", "solid", "striped", "checked", "logo_text", "print"]
HAT = ["none", "cap", "beanie", "other_hat"]

SCHEMAS = {
    "base": {
        "fields": [
            ("upper_color", COLOR_OPTIONS, "상의(가장 바깥) 색"),
            ("upper_type", UPPER, "상의 종류"),
            ("lower_color", COLOR_OPTIONS, "하의 색"),
            ("lower_type", LOWER, "하의 종류"),
            ("bag", BAG, "가방"),
            ("bag_color", COLOR_OPTIONS, "가방 색"),
        ],
        "done": ["upper_color", "lower_color"],
        "guide": "기준: 상의는 가장 바깥 옷(코트·패딩 포함), 하의는 다리를 덮는 옷(원피스 치마부분=skirt), 애매하면 비워 두세요.",
        "download": "attribute_labels.json",
    },
    "extra": {
        "fields": [
            ("upper_pattern", PATTERN, "상의(가장 바깥) 무늬"),
            ("shoes_color", COLOR_OPTIONS, "신발 색(주된 색)"),
            ("hat", HAT, "모자"),
            ("hat_color", COLOR_OPTIONS, "모자 색"),
        ],
        "done": ["upper_pattern", "shoes_color", "hat"],
        "guide": "무늬: solid=민무늬, striped=줄무늬, checked=체크, logo_text=로고·글씨, print=그림·패턴. "
                 "신발이 안 보이면 비워 두세요. 모자는 없으면 none 그대로.",
        "download": "attribute_labels_extra.json",
    },
}
GENDER = ["", "female", "male"]
AGE = ["", "child", "teen", "young_adult", "middle_aged", "older"]
DEMO_FIELDS = [
    ("apparent_gender", GENDER, "겉보기 성별"),
    ("age_group", AGE, "겉보기 연령대"),
]
DEMO_GUIDE = ("성별·연령대는 겉보기 추정입니다(신원 판단 아님). 애매하면 비워 두세요. "
              "연령대: child=어린이, teen=10대, young_adult=20~30대, middle_aged=40~50대, older=60대 이상.")
SCHEMAS["demographic"] = {
    "fields": DEMO_FIELDS,
    "done": ["apparent_gender", "age_group"],
    "guide": DEMO_GUIDE,
    "download": "attribute_labels_demographic.json",
}
SCHEMAS["full"] = {
    "fields": SCHEMAS["base"]["fields"] + SCHEMAS["extra"]["fields"],
    "done": SCHEMAS["base"]["done"],
    "guide": SCHEMAS["base"]["guide"] + " " + SCHEMAS["extra"]["guide"],
    "download": "attribute_labels_test.json",
}
SCHEMAS["full_demographic"] = {
    "fields": SCHEMAS["full"]["fields"] + DEMO_FIELDS,
    "done": SCHEMAS["base"]["done"],
    "guide": SCHEMAS["full"]["guide"] + " " + DEMO_GUIDE,
    "download": "attribute_labels_test2.json",
}


def select(name: str, options, label: str) -> str:
    rendered = "".join(f'<option value="{o}">{o or "—"}</option>' for o in options)
    return f'<label>{label}<select data-field="{name}">{rendered}</select></label>'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=Path("artifacts/eval.db"))
    parser.add_argument("--count", type=int, default=150)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("artifacts/labeling/index.html"))
    parser.add_argument("--from-manifest", type=Path,
                        help="sample from an earlier sheet's manifest (second annotator)")
    parser.add_argument("--storage-key", default="attribute-labels-v1",
                        help="browser storage key; use a different one per annotator")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("A", "B"),
                        help="adjudication sheet for crops where two label files disagree")
    parser.add_argument("--schema", choices=sorted(SCHEMAS), default="base")
    parser.add_argument("--manifests", type=Path, nargs="+",
                        help="restrict to the crops of these manifests (all of them, no sampling)")
    parser.add_argument("--usable-from", type=Path, nargs="+",
                        help="only crops not marked unusable in this label file (all of them)")
    parser.add_argument("--split", help="only crops from this dataset split (e.g. validation)")
    parser.add_argument("--exclude-videos-of", type=Path, nargs="+",
                        help="skip every crop from a video that appears in these manifests "
                             "(held-out test set: no video shared with the development set)")
    args = parser.parse_args()

    schema = SCHEMAS[args.schema]
    fields = tuple(name for name, _, _ in schema["fields"])
    compare = None
    if args.compare:
        first, second = (
            {Path(k).as_posix(): v for k, v in json.loads(path.read_text(encoding="utf-8"))["labels"].items()}
            for path in args.compare
        )

        def norm(entry, field):
            raw = entry.get(field, "") or ""
            return "none" if field == "bag" and not raw else raw

        disputed = set()
        for key in set(first) & set(second):
            a, b = first[key], second[key]
            if bool(a.get("unusable")) != bool(b.get("unusable")):
                disputed.add(key)
            elif not a.get("unusable") and any(norm(a, f) != norm(b, f) for f in fields):
                disputed.add(key)
        compare = (first, second, disputed)

    with closing(sqlite3.connect(args.database)) as connection:
        rows = connection.execute(
            "SELECT id, crop_path, event_class, video_id, frame_number FROM person_detection "
            "WHERE category = 'person' AND (? IS NULL OR split = ?) ORDER BY id",
            (args.split, args.split),
        ).fetchall()
    if args.exclude_videos_of:
        seen = {
            int(entry["detection_id"])
            for path in args.exclude_videos_of
            for entry in json.loads(path.read_text(encoding="utf-8"))
        }
        seen_videos = {row[3] for row in rows if row[0] in seen}
        rows = [row for row in rows if row[3] not in seen_videos]
        print(f"{len(rows)} crops from {len({row[3] for row in rows})} videos not in the development set")
    if args.from_manifest:
        allowed = {
            int(entry["detection_id"])
            for entry in json.loads(args.from_manifest.read_text(encoding="utf-8"))
        }
        rows = [row for row in rows if row[0] in allowed]
    if args.manifests:
        listed = {int(e["detection_id"]) for path in args.manifests
                  for e in json.loads(path.read_text(encoding="utf-8"))}
        rows = [row for row in rows if row[0] in listed]
    if args.usable_from:
        usable = {
            Path(key).as_posix()
            for path in args.usable_from
            for key, value in json.loads(path.read_text(encoding="utf-8"))["labels"].items()
            if not value.get("unusable")
        }
        rows = [row for row in rows if Path(row[1]).as_posix() in usable]
    if compare or args.usable_from:
        chosen = [row for row in rows if not compare or Path(row[1]).as_posix() in compare[2]]
    else:
        rng = random.Random(args.seed)
        chosen = sorted(rng.sample(rows, min(args.count, len(rows))))

    def describe(entry):
        if entry.get("unusable"):
            return "판단 불가"
        return " · ".join(f"{f}={entry.get(f) or '-'}" for f in fields)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cards = []
    for detection_id, crop_path, event_class, video_id, frame in chosen:
        relative = os.path.relpath(Path(crop_path).resolve(), args.output.parent.resolve())
        src = quote(relative.replace(os.sep, "/"))
        key = Path(crop_path).as_posix()
        cards.append(
            f'<div class="card" data-key="{html.escape(key)}" data-id="{detection_id}">'
            f'<img src="{src}" loading="lazy" alt="crop {detection_id}">'
            f'<div class="form"><b>#{detection_id}</b> <small>{html.escape(event_class)} / {video_id} / {frame}</small>'
            + (f'<div class="note"><b>A</b> {html.escape(describe(compare[0][key]))}<br>'
               f'<b>B</b> {html.escape(describe(compare[1][key]))}</div>' if compare else "")
            + "".join(select(name, options, label) for name, options, label in schema["fields"])
            + '<label class="skip"><input type="checkbox" data-field="unusable"> 판단 불가(가림·흐림)</label>'
            + "</div></div>"
        )

    prefill = {key: compare[0][key] for key in compare[2]} if compare else {}
    page = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<title>Attribute Labeling</title>
<style>
 body{{font-family:system-ui,sans-serif;margin:16px;background:#f6f6f4;color:#222}}
 header{{position:sticky;top:0;background:#f6f6f4;padding:8px 0;z-index:2;border-bottom:1px solid #ddd}}
 .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:12px;margin-top:12px}}
 .card{{display:flex;gap:10px;background:#fff;border:1px solid #ddd;border-radius:8px;padding:8px}}
 .card.done{{border-color:#4a8;box-shadow:0 0 0 2px #4a83 inset}}
 img{{height:260px;width:auto;max-width:150px;object-fit:contain;background:#eee}}
 .form{{display:flex;flex-direction:column;gap:4px;font-size:13px;flex:1}}
 label{{display:flex;justify-content:space-between;gap:6px}} select{{width:130px}}
 button{{padding:6px 12px;margin-right:6px}}
 .note{{font-size:12px;background:#fff6d8;border-radius:4px;padding:4px}}
</style></head><body>
<header><b>의류 정답 라벨링</b> — {len(chosen)} crops · <span id="progress"></span>
 <button id="export">Export JSON</button> <button id="reset">초기화</button>
 <div><small>{html.escape(schema["guide"])}</small></div>
</header>
<div class="grid">{''.join(cards)}</div>
<script>
const KEY = {json.dumps(args.storage_key)};
let store = {{}};
try {{ store = JSON.parse(localStorage.getItem(KEY) || "null") || {json.dumps(prefill, ensure_ascii=False)}; }} catch (e) {{ store = {json.dumps(prefill, ensure_ascii=False)}; }}
const cards = [...document.querySelectorAll(".card")];
const DONE = {json.dumps(schema["done"])};
function save() {{ try {{ localStorage.setItem(KEY, JSON.stringify(store)); }} catch (e) {{}} progress(); }}
function progress() {{
  let done = 0;
  cards.forEach(c => {{ const v = store[c.dataset.key]; const ok = v && (v.unusable || DONE.some(f => v[f]));
    c.classList.toggle("done", !!ok); if (ok) done++; }});
  document.getElementById("progress").textContent = done + " / " + cards.length + " 완료";
}}
cards.forEach(card => {{
  const key = card.dataset.key; const saved = store[key] || {{}};
  card.querySelectorAll("[data-field]").forEach(el => {{
    const f = el.dataset.field;
    if (el.type === "checkbox") el.checked = !!saved[f]; else if (saved[f] !== undefined) el.value = saved[f];
    el.addEventListener("change", () => {{
      store[key] = store[key] || {{detection_id: Number(card.dataset.id)}};
      store[key][f] = el.type === "checkbox" ? el.checked : el.value; save();
    }});
  }});
}});
document.getElementById("export").onclick = () => {{
  const blob = new Blob([JSON.stringify({{labels: store}}, null, 2)], {{type: "application/json"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = {json.dumps(schema["download"])}; a.click();
}};
document.getElementById("reset").onclick = () => {{ if (confirm("모든 라벨을 지울까요?")) {{ store = {{}}; save(); location.reload(); }} }};
progress();
</script></body></html>"""
    args.output.write_text(page, encoding="utf-8")
    manifest = args.output.with_name("manifest.json")
    manifest.write_text(
        json.dumps([{"detection_id": r[0], "crop_path": Path(r[1]).as_posix()} for r in chosen],
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Open in a browser: {args.output.resolve()}")
    print(f"{len(chosen)} crops; manifest: {manifest}")


if __name__ == "__main__":
    main()
