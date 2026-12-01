"""Build a local "witness simulation" page that collects realistic queries.

  PYTHONPATH=src python scripts/make_witness_sheet.py --count 40

Each trial shows one person crop for a few seconds, hides it, runs a short
distractor task, and then asks the participant to describe the person in
Korean the way they would report to a CCTV operator.  Memory errors, hedges
("아마"), negations and forgetting appear naturally, which is exactly what the
retrieval experiment needs.  The target crop is the ground truth.

Participants must not have seen the crops before (the labelers have).
Nothing leaves the computer: the page is opened from disk, progress is kept
in localStorage, and "Export JSON" downloads witness_queries_<name>.json.
"""

import argparse
import html
import json
import os
import random
from pathlib import Path
from urllib.parse import quote


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", type=Path, default=Path("eval/attribute_labels_final.json"))
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--view-seconds", type=float, default=5.0)
    parser.add_argument("--delay-seconds", type=float, default=10.0)
    parser.add_argument("--output", type=Path, default=Path("artifacts/witness/index.html"))
    args = parser.parse_args()

    labels = json.loads(args.labels.read_text(encoding="utf-8"))["labels"]
    usable = sorted(
        (Path(key).as_posix(), value["detection_id"])
        for key, value in labels.items()
        if not value.get("unusable")
    )
    targets = random.Random(args.seed).sample(usable, min(args.count, len(usable)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    trials = []
    for crop_path, detection_id in targets:
        relative = os.path.relpath(Path(crop_path).resolve(), args.output.parent.resolve())
        trials.append(
            {
                "crop_path": crop_path,
                "detection_id": detection_id,
                "src": quote(relative.replace(os.sep, "/")),
            }
        )

    page = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<title>Witness Simulation</title>
<style>
 :root{{--bg:#f5f4f0;--fg:#1f1f1f;--muted:#666;--card:#fff;--line:#ddd;--accent:#2d6cdf}}
 body{{font-family:system-ui,sans-serif;margin:0;background:var(--bg);color:var(--fg)}}
 main{{max-width:720px;margin:0 auto;padding:24px 16px}}
 .card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:20px;margin-top:16px}}
 .stage{{min-height:420px;display:flex;align-items:center;justify-content:center;flex-direction:column;gap:12px}}
 img{{max-height:400px;max-width:100%}}
 textarea{{width:100%;min-height:110px;font-size:16px;padding:8px;box-sizing:border-box}}
 input[type=text],input[type=number]{{font-size:16px;padding:6px}}
 button{{font-size:16px;padding:8px 18px;border-radius:6px;border:1px solid var(--accent);background:var(--accent);color:#fff;cursor:pointer}}
 button.secondary{{background:#fff;color:var(--accent)}}
 .muted{{color:var(--muted);font-size:14px}} .big{{font-size:40px;font-weight:600}}
 .hidden{{display:none}}
</style></head><body><main>
<h2>목격 시뮬레이션</h2>
<div class="muted" id="status"></div>

<div class="card" id="intro">
 <p>CCTV 화면 속 인물을 <b>{args.view_seconds:g}초</b> 동안 보여드립니다. 사진은 자동으로 사라지고 다시 볼 수 없습니다.
 잠시 간단한 계산을 한 뒤, <b>관제 요원에게 신고하듯</b> 기억나는 대로 그 사람을 설명해 주세요.</p>
 <ul class="muted">
  <li>평소 말하듯 자유롭게 쓰세요. 예: "아마 남색 패딩이었던 것 같고, 가방은 기억이 안 나요"</li>
  <li>확실하지 않으면 확실하지 않다고, 없었던 것은 없었다고 쓰셔도 됩니다.</li>
  <li>이 사진들을 라벨링 등으로 미리 본 적이 있다면 참여하지 말아 주세요.</li>
 </ul>
 <label>이름(또는 별칭) <input type="text" id="participant" placeholder="예: p1"></label>
 <p><button id="start">시작</button></p>
</div>

<div class="card hidden" id="trial"><div class="stage" id="stage"></div></div>

<div class="card hidden" id="done">
 <p>모든 시행을 마쳤습니다. 감사합니다!</p>
 <button id="export">Export JSON</button> <button class="secondary" id="reset">기록 초기화</button>
</div>
<p class="muted">진행 상황은 이 브라우저에만 저장됩니다. 중간에 닫아도 이어서 할 수 있습니다.
 <button class="secondary" id="exportNow">지금까지 내보내기</button></p>
</main>
<script>
const TRIALS = {json.dumps(trials, ensure_ascii=False)};
const VIEW_MS = {int(args.view_seconds * 1000)}, DELAY_MS = {int(args.delay_seconds * 1000)};
const KEY = "witness-simulation-v1";
let state = {{participant: "", order: [], index: 0, answers: []}};
try {{ state = JSON.parse(localStorage.getItem(KEY) || "null") || state; }} catch (e) {{}}
const $ = id => document.getElementById(id);
function save() {{ try {{ localStorage.setItem(KEY, JSON.stringify(state)); }} catch (e) {{}} status(); }}
function status() {{ $("status").textContent = state.participant
  ? `참여자 ${{state.participant}} · ${{state.answers.length}} / ${{TRIALS.length}} 완료` : ""; }}
function seeded(name) {{ let h = 2166136261; for (const c of name) {{ h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); }}
  return () => {{ h ^= h << 13; h ^= h >>> 17; h ^= h << 5; return ((h >>> 0) % 100000) / 100000; }}; }}
function show(id) {{ ["intro", "trial", "done"].forEach(x => $(x).classList.toggle("hidden", x !== id)); }}

function next() {{
  if (state.index >= state.order.length) {{ show("done"); return; }}
  const trial = TRIALS[state.order[state.index]];
  show("trial");
  const stage = $("stage");
  stage.innerHTML = `<p class="muted">${{state.index + 1}}번째 · 준비되면 시작하세요</p><button id="go">사진 보기</button>`;
  $("go").onclick = () => {{
    const img = new Image(); img.src = trial.src; img.alt = "target";
    stage.innerHTML = ""; stage.appendChild(img);
    const shownAt = Date.now();
    setTimeout(() => distractor(trial, shownAt), VIEW_MS);
  }};
}}

function distractor(trial, shownAt) {{
  const a = 7 + Math.floor(Math.random() * 40), b = 3 + Math.floor(Math.random() * 9);
  const stage = $("stage"); const end = Date.now() + DELAY_MS;
  stage.innerHTML = `<p>잠시 계산해 주세요</p><div class="big">${{a}} × ${{b}} = ?</div>
    <input type="number" id="calc" autofocus><p class="muted" id="left"></p>`;
  const timer = setInterval(() => {{
    const left = Math.max(0, Math.ceil((end - Date.now()) / 1000));
    $("left").textContent = left + "초 후 진술 단계로 넘어갑니다";
    if (left === 0) {{ clearInterval(timer); describe(trial, shownAt); }}
  }}, 200);
}}

function describe(trial, shownAt) {{
  const stage = $("stage");
  stage.innerHTML = `<p>방금 본 사람을 관제 요원에게 설명해 주세요.</p>
    <textarea id="q" placeholder="예: 아마 남색 패딩이었던 것 같고 검은 바지를 입었어요. 가방은 기억이 잘 안 나요."></textarea>
    <div><button id="submit">제출</button> <button class="secondary" id="skip">전혀 기억 안 남(건너뛰기)</button></div>`;
  $("q").focus();
  const record = skipped => {{
    const text = $("q").value.trim();
    if (!skipped && !text) {{ $("q").focus(); return; }}
    state.answers.push({{participant: state.participant, crop_path: trial.crop_path,
      detection_id: trial.detection_id, query: skipped ? "" : text, skipped,
      view_ms: VIEW_MS, delay_ms: DELAY_MS, written_at: new Date().toISOString(),
      seconds_from_view: Math.round((Date.now() - shownAt) / 1000)}});
    state.index += 1; save(); next();
  }};
  $("submit").onclick = () => record(false);
  $("skip").onclick = () => record(true);
}}

function exportJson() {{
  const blob = new Blob([JSON.stringify({{queries: state.answers}}, null, 2)], {{type: "application/json"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = `witness_queries_${{state.participant || "anon"}}.json`; a.click();
}}
$("start").onclick = () => {{
  const name = $("participant").value.trim();
  if (!name) {{ $("participant").focus(); return; }}
  if (state.participant !== name) {{
    const rnd = seeded(name); const order = TRIALS.map((_, i) => i);
    for (let i = order.length - 1; i > 0; i--) {{ const j = Math.floor(rnd() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }}
    state = {{participant: name, order, index: 0, answers: []}};
  }}
  save(); next();
}};
$("export").onclick = exportJson; $("exportNow").onclick = exportJson;
$("reset").onclick = () => {{ if (confirm("기록을 지울까요? 먼저 내보내기를 했는지 확인하세요.")) {{
  localStorage.removeItem(KEY); location.reload(); }} }};
if (state.participant) {{ $("participant").value = state.participant; status();
  if (state.index > 0) {{ $("start").textContent = "이어서 하기"; }} }}
</script></body></html>"""
    args.output.write_text(page, encoding="utf-8")
    manifest = args.output.with_name("targets.json")
    manifest.write_text(
        json.dumps([{"crop_path": t["crop_path"], "detection_id": t["detection_id"]} for t in trials],
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Open in a browser: {args.output.resolve()}")
    print(f"{len(trials)} targets; manifest: {manifest}")


if __name__ == "__main__":
    main()
