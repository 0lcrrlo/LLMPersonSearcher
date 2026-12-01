"""Local HTML sheet for writing witness-style queries with human gold conditions.

  PYTHONPATH=src python scripts/make_query_sheet.py

For each numbered crop (usable crops of the held-out test set) the writer
1. describes the person in one Korean sentence like a witness, in the style
   the card asks for (plain / hedged / negation-forgetting / complex), and
2. right below, writes the conditions that *the sentence* states (not what the
   photo shows), before ever seeing the system's parse.

Export -> eval/human_queries.json.  The gold items use the E2 format
(category, item_type, colors, polarity, band) plus ``relations`` (layered_over),
so scripts/evaluate_graph_parser.py can score the parser against them, and the
target crop gives end-to-end retrieval ground truth.
Nothing is uploaded; images are read from the local crop files.
"""

import argparse
import html
import json
import os
import random
from pathlib import Path
from urllib.parse import quote

STYLES = [
    ("plain", "단정", "확실하게 말하기 (예: 검은 패딩에 청바지 입었어요)"),
    ("hedged", "추측", "'아마', '~같아요', 'A인지 B인지' 섞기"),
    ("negation", "부정·망각", "'안 멨어요', '기억 안 나요' 섞기"),
    ("complex", "복합", "'~안에 ~'(겹쳐 입음), 'A 아니면 B'(선택), 여러 항목"),
]
PARTS = [("outerwear", "겉옷"), ("upper_body", "상의"), ("lower_body", "하의"),
         ("bag", "가방"), ("hat", "모자"), ("shoes", "신발"),
         ("gender", "성별"), ("age_group", "연령대")]
TYPES = [
    ("", "(종류 언급 없음)"), ("padded_coat", "패딩"), ("coat", "코트"), ("jacket", "재킷·점퍼"),
    ("anorak", "아노락·바람막이"), ("t_shirt", "티셔츠"), ("shirt", "셔츠"), ("hoodie", "후드티"),
    ("sweater", "스웨터·니트·맨투맨"), ("dress", "원피스"), ("pants", "바지"), ("jeans", "청바지"),
    ("leggings", "레깅스"), ("shorts", "반바지"), ("skirt", "치마"), ("backpack", "백팩"),
    ("cross_body_bag", "크로스백"), ("tote_bag", "토트·숄더백"), ("bag", "가방(종류 없음)"),
    ("cap", "캡모자"), ("beanie", "비니"), ("other_hat", "기타 모자"), ("hat", "모자(종류 없음)"),
    ("shoes", "신발"), ("other", "기타(직접 입력)"),
    ("female", "[성별] 여자"), ("male", "[성별] 남자"),
    ("child", "[연령] 어린이"), ("teen", "[연령] 10대"), ("young_adult", "[연령] 20~30대"),
    ("middle_aged", "[연령] 40~50대"), ("older", "[연령] 60대 이상"),
]
COLORS = [("", "(색 언급 없음)"), ("black", "검정"), ("white", "흰색"), ("gray", "회색"), ("navy", "남색"),
          ("blue", "파랑"), ("beige", "베이지"), ("brown", "갈색"), ("green", "초록"), ("red", "빨강"),
          ("yellow", "노랑"), ("pink", "분홍"), ("purple", "보라"), ("orange", "주황")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", type=Path, default=Path("eval/attribute_labels_test2.json"))
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--output", type=Path, default=Path("artifacts/query_sheet_test2/index.html"))
    parser.add_argument("--storage-key", default="human-queries-test2")
    parser.add_argument("--download", default="human_queries_test2.json")
    args = parser.parse_args()

    labels = json.loads(args.labels.read_text(encoding="utf-8"))["labels"]
    usable = sorted((int(v["detection_id"]), Path(k).as_posix()) for k, v in labels.items() if not v.get("unusable"))
    chosen = sorted(random.Random(args.seed).sample(usable, min(args.count, len(usable))))
    args.output.parent.mkdir(parents=True, exist_ok=True)

    cards = []
    for index, (detection_id, crop_path) in enumerate(chosen):
        style = STYLES[index % len(STYLES)]
        relative = os.path.relpath(Path(crop_path).resolve(), args.output.parent.resolve())
        cards.append(
            f'<section class="card" data-id="{detection_id}" data-key="{html.escape(crop_path)}" data-style="{style[0]}">'
            f'<img src="{quote(relative.replace(os.sep, "/"))}" alt="crop {detection_id}">'
            f'<div class="body"><div class="head"><b>Q{index + 1}</b> <span class="tag {style[0]}">{style[1]}</span>'
            f' <small>{html.escape(style[2])}</small></div>'
            '<textarea placeholder="목격자처럼 한두 문장으로 묘사"></textarea>'
            '<div class="items"></div>'
            '<div class="row"><button class="add">+ 조건 추가</button>'
            '<label class="rel">겹쳐 입음: <select class="outer"></select> 안에 <select class="inner"></select></label></div>'
            '</div></section>'
        )

    def options(pairs):
        return "".join(f'<option value="{v}">{html.escape(k)}</option>' for v, k in pairs)

    page = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Witness Query Sheet</title>
<style>
 body{{font-family:system-ui,sans-serif;margin:16px;background:#f6f6f4;color:#222}}
 header{{position:sticky;top:0;background:#f6f6f4;padding:8px 0;z-index:2;border-bottom:1px solid #ddd}}
 .card{{display:flex;gap:12px;background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px;margin:12px 0}}
 .card.done{{border-color:#4a8;box-shadow:0 0 0 2px #4a83 inset}}
 img{{height:300px;width:auto;max-width:170px;object-fit:contain;background:#eee}}
 .body{{flex:1;display:flex;flex-direction:column;gap:6px;min-width:0}}
 textarea{{width:100%;min-height:52px;font-size:15px;box-sizing:border-box}}
 .item{{display:flex;flex-wrap:wrap;gap:4px;align-items:center;font-size:13px;background:#f3f5f8;padding:4px;border-radius:4px}}
 .item input.other{{width:90px}} select{{max-width:150px}}
 .tag{{padding:1px 6px;border-radius:8px;font-size:12px;color:#fff}}
 .plain{{background:#4a7}} .hedged{{background:#c80}} .negation{{background:#a45}} .complex{{background:#56a}}
 .row{{display:flex;flex-wrap:wrap;gap:12px;align-items:center;font-size:13px}}
 .rules{{font-size:13px;line-height:1.5}} button{{padding:4px 10px}}
</style></head><body>
<header><b>목격자 질의 작성</b> · <span id="progress"></span>
 <button id="export">Export JSON</button> <button id="reset">초기화</button>
 <div class="rules">① 사진을 보고 목격자처럼 문장을 씁니다(카드의 유형 스타일로). 옷을 일부러 틀리게 말해도 됩니다.<br>
 ② 조건은 <b>사진이 아니라 문장 기준</b>으로 적습니다. "아마 회색"이라고 썼으면 실제가 검정이어도 회색·추측.<br>
 ③ 'A인지 B인지' → 색1·색2 + 추측. '안 멨어요' → 없음. '기억 안 나요' → 기억안남. 시스템 결과를 보기 전에 적습니다.<br>
 ④ 실제 목격자처럼 성별·나이대도 자연스럽게 넣어 주세요(예: "40대쯤 남자", "젊은 여자"; 매번 넣을 필요는 없음, 틀려도 됨).
 문장에 있으면 조건도 추가: 부위 <b>성별</b> + 종류 [성별] 여자/남자, 부위 <b>연령대</b> + 종류 [연령] …. "쯤", "~같아요"면 추측. 색은 비워 둡니다.</div>
</header>
<main>{''.join(cards)}</main>
<template id="item"><div class="item">
 <b class="n"></b>
 <select data-f="category">{options(PARTS)}</select>
 <select data-f="item_type">{options(TYPES)}</select><input class="other" data-f="other" placeholder="기타 종류" hidden>
 <select data-f="color1">{options(COLORS)}</select><select data-f="color2">{options(COLORS)}</select>
 <select data-f="polarity"><option value="positive">있음</option><option value="negative">없음</option><option value="unknown">기억안남</option></select>
 <select data-f="band"><option value="hard">단정</option><option value="soft">추측</option></select>
 <button class="del">삭제</button></div></template>
<script>
const KEY = {json.dumps(args.storage_key)};
let store = {{}};
try {{ store = JSON.parse(localStorage.getItem(KEY) || "{{}}") || {{}}; }} catch (e) {{ store = {{}}; }}
function save() {{ try {{ localStorage.setItem(KEY, JSON.stringify(store)); }} catch (e) {{}} progress(); }}
const cards = [...document.querySelectorAll(".card")];
function progress() {{
  let done = 0;
  cards.forEach(c => {{ const v = store[c.dataset.key]; const ok = v && v.query && v.items && v.items.length;
    c.classList.toggle("done", !!ok); if (ok) done++; }});
  document.getElementById("progress").textContent = done + " / " + cards.length + " 완료";
}}
function render(card) {{
  const key = card.dataset.key, entry = store[key], box = card.querySelector(".items");
  box.innerHTML = "";
  entry.items.forEach((item, i) => {{
    const node = document.getElementById("item").content.firstElementChild.cloneNode(true);
    node.querySelector(".n").textContent = (i + 1) + ".";
    node.querySelectorAll("[data-f]").forEach(el => {{
      const f = el.dataset.f; if (item[f] !== undefined) el.value = item[f];
      if (f === "other") el.hidden = item.item_type !== "other";
      el.addEventListener("change", () => {{ item[f] = el.value;
        if (f === "item_type") node.querySelector(".other").hidden = el.value !== "other"; save(); }});
      el.addEventListener("input", () => {{ if (f === "other") {{ item[f] = el.value; save(); }} }});
    }});
    node.querySelector(".del").onclick = () => {{ entry.items.splice(i, 1); entry.relations = []; render(card); save(); }};
    box.appendChild(node);
  }});
  ["outer", "inner"].forEach(cls => {{
    const sel = card.querySelector("." + cls);
    sel.innerHTML = '<option value="">-</option>' + entry.items.map((_, i) => `<option value="${{i}}">${{i + 1}}번</option>`).join("");
    const rel = (entry.relations || [])[0]; if (rel) sel.value = rel[cls];
  }});
}}
cards.forEach(card => {{
  const key = card.dataset.key;
  store[key] = store[key] || {{detection_id: Number(card.dataset.id), style: card.dataset.style, query: "", items: [], relations: []}};
  const ta = card.querySelector("textarea"); ta.value = store[key].query;
  ta.addEventListener("input", () => {{ store[key].query = ta.value; save(); }});
  card.querySelector(".add").onclick = () => {{
    store[key].items.push({{category: "outerwear", item_type: "", color1: "", color2: "", polarity: "positive", band: "hard"}});
    render(card); save(); }};
  ["outer", "inner"].forEach(cls => card.querySelector("." + cls).addEventListener("change", () => {{
    const o = card.querySelector(".outer").value, i = card.querySelector(".inner").value;
    store[key].relations = (o !== "" && i !== "" && o !== i) ? [{{outer: Number(o), inner: Number(i)}}] : []; save(); }}));
  render(card);
}});
document.getElementById("export").onclick = () => {{
  const queries = cards.map((c, n) => {{ const e = store[c.dataset.key];
    return {{id: "h" + (n + 1), crop_path: c.dataset.key, ...e}}; }}).filter(e => e.query);
  const blob = new Blob([JSON.stringify({{queries}}, null, 2)], {{type: "application/json"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = {json.dumps(args.download)}; a.click();
}};
document.getElementById("reset").onclick = () => {{ if (confirm("모두 지울까요?")) {{ localStorage.removeItem(KEY); location.reload(); }} }};
progress();
</script></body></html>"""
    args.output.write_text(page, encoding="utf-8")
    print(f"Open in a browser: {args.output.resolve()}  ({len(chosen)} crops)")


if __name__ == "__main__":
    main()
