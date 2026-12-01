"""Build the static replay page from replay/*.trace.json.

    python space/build_static.py      # writes space/static/index.html + README.md

Hugging Face serves Static Spaces for free, while a Gradio Space on cpu-basic
needs a PRO plan. This page has the live Space's layout and markup (ui_render.py)
and, when Run is pressed, replays a recorded run of the live GPU Space at its
recorded speed: each stage starts and ends when it did on the GPU, and its output
appears when that stage finished. Every replay is labelled as one; nothing on the
page claims to be live. `deploy.py --mode static` publishes it to the Space.
"""
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ui_render as ui  # noqa: E402

OUT = HERE / "static"

samples = json.loads((HERE / "samples" / "samples.json").read_text(encoding="utf-8"))
traces = {sid: json.loads(p.read_text(encoding="utf-8"))
          for sid in samples if (p := HERE / "replay" / f"{sid}.trace.json").exists()}
name = {sid: ui.LANG_NAME.get(samples[sid]["lang"], samples[sid]["lang"]) for sid in traces}
order = sorted(traces, key=lambda s: (s != "fleurs_ta", name[s], -samples[s].get("n_readers", 4)))

STAGE_TEXT = {
    "load": "Decoding audio",
    "diarization": "Diarization - pyannote 3.1",
    "asr_indicconformer": "ASR - IndicConformer-600M",
    "asr_whisper_fallback": "Language outside the served set - Whisper large-v3 fallback",
    "attribution": "Assigning words to speakers",
}


def when(utc: str) -> str:
    return time.strftime("%b %Y", time.strptime(utc, "%Y-%m-%dT%H:%M:%SZ"))


def hw(trace: dict) -> str:
    g = (trace.get("hardware") or "GPU").replace("Tesla ", "")
    return f"{g} GPU" if "GPU" not in g and g != "CPU" else g


data = {}
for sid in order:
    tr, meta = traces[sid], samples[sid]
    res = tr["output"]
    data[sid] = {
        "label": ui.sample_label(meta),
        "audio": f"samples/{meta['file']}",
        "when": when(tr["recorded_utc"]),
        "hw": hw(tr),
        "stages": [dict(s, text=STAGE_TEXT.get(s["stage"], s["stage"])) for s in tr["stages"]],
        "summary": ui.summary_html(res, "recorded", name[sid]),
        "timeline": ui.timeline_html(res, meta["turns"]),
        "transcript": ui.transcript_html(res),
    }

options = "".join(f'<option value="{sid}">{ui.esc(data[sid]["label"])}</option>' for sid in order)
first = order[0]
# "</" inside a <script> could close it early; "<\/" is the same string to JavaScript.
data_js = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")

page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Indic Speaker ASR</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap" rel="stylesheet">
<style>
:root {{ --body-text-color:#1f2937; --body-text-color-subdued:#6b7280; --border-color-primary:#e5e7eb;
  --background-fill-secondary:#f3f4f6; --bg:#ffffff; --card:#f9fafb; --accent:#4f46e5;
  --font:Inter, system-ui, sans-serif; }}
@media (prefers-color-scheme: dark) {{ :root {{ --body-text-color:#e5e7eb; --body-text-color-subdued:#9ca3af;
  --border-color-primary:#2a2f3a; --background-fill-secondary:#1c212b; --bg:#0b0f19; --card:#111827;
  --accent:#6366f1; }} }}
* {{ box-sizing:border-box; }}
body {{ background:var(--bg); color:var(--body-text-color); font:16px/1.5 var(--font); margin:0; }}
main {{ max-width:1180px; margin:0 auto; padding:16px 16px 40px; }}
.banner {{ position:sticky; top:0; z-index:5; background:var(--accent); color:#fff; text-align:center;
  font-size:.85em; font-weight:600; padding:6px 12px; letter-spacing:.01em; }}
.banner a {{ color:#fff; }}
.card {{ background:var(--card); border:1px solid var(--border-color-primary); border-radius:12px;
  padding:16px; min-width:0; }}
.cols {{ display:grid; grid-template-columns:4fr 6fr; gap:16px; margin:14px 0; }}
.grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
@media (max-width:820px) {{ .cols, .grid2 {{ grid-template-columns:1fr; }} }}
label.f {{ display:block; font-size:.85em; font-weight:600; margin:0 0 4px; }}
select, .fake {{ width:100%; font:inherit; padding:8px 10px; border-radius:8px;
  border:1px solid var(--border-color-primary); background:var(--bg); color:var(--body-text-color); }}
.fake {{ opacity:.6; }}
.row2 {{ display:grid; grid-template-columns:3fr 2fr; gap:10px; margin:12px 0; }}
audio {{ width:100%; margin:12px 0 4px; }}
.off {{ font-size:.85em; color:var(--body-text-color-subdued); border:1px dashed var(--border-color-primary);
  border-radius:8px; padding:8px 10px; }}
button.run {{ width:100%; font:inherit; font-weight:600; padding:10px; border:0; border-radius:8px;
  background:var(--accent); color:#fff; cursor:pointer; }}
button.run:disabled {{ opacity:.6; cursor:default; }}
.steps {{ list-style:none; padding:0; margin:10px 0 0; font-size:.88em; }}
.steps li {{ display:flex; gap:8px; align-items:center; padding:2px 0; color:var(--body-text-color-subdued); }}
.steps li .ic {{ width:16px; text-align:center; }}
.steps li.now {{ color:var(--body-text-color); font-weight:600; }}
.steps li.done {{ color:var(--body-text-color); }}
.steps li .d {{ margin-left:auto; font-variant-numeric:tabular-nums; }}
.spin {{ display:inline-block; width:10px; height:10px; border:2px solid var(--accent);
  border-right-color:transparent; border-radius:50%; animation:sp .7s linear infinite; }}
@keyframes sp {{ to {{ transform:rotate(360deg); }} }}
.fade {{ animation:fd .35s ease-out; }}
@keyframes fd {{ from {{ opacity:0; transform:translateY(4px); }} }}
.grow .isa-bar {{ transform-origin:left; animation:gr .45s ease-out; }}
@keyframes gr {{ from {{ transform:scaleX(0); }} }}
.ph {{ color:var(--body-text-color-subdued); font-style:italic; padding:6px 0; }}
a {{ color:var(--accent); }}
{ui.CSS}
</style></head><body>
<div class="banner" id="banner">Replaying a recorded run - live inference is off on this page</div>
<main>
{ui.hero_html()}
<div id="status"></div>
<div class="cols">
 <div class="card">
  <label class="f" for="pick">{len(order)} samples - recorded runs of the live GPU Space</label>
  <select id="pick">{options}</select>
  <audio id="audio" controls preload="none"></audio>
  <div class="off">Upload and microphone are off: live inference is not running here. Run the
   pipeline yourself from <a href="{ui.REPO_URL}" target="_blank">GitHub</a>.</div>
  <div class="row2">
   <div><label class="f">Language</label><div class="fake">Auto-detect</div></div>
   <div><label class="f">Speakers (0 = auto)</label><div class="fake">0</div></div>
  </div>
  <button class="run" id="run">Run - replay the recorded run</button>
  <ul class="steps" id="steps"></ul>
 </div>
 <div class="card">
  <div id="summary"></div><div id="timeline"></div><div id="transcript"></div>
  {ui.LIMITS_HTML}
 </div>
</div>
<div class="grid2"><div class="card">{ui.results_html()}</div><div class="card">{ui.HOW_HTML}</div></div>
</main>
<script>
var DATA = {data_js};
var $ = function (id) {{ return document.getElementById(id); }};
var timers = [], ticker = null, cur = null;

function pill(state, text) {{
  $('status').innerHTML = '<div class="isa-wrap"><span class="isa-pill isa-' + state +
    '"><span class="isa-dot"></span>' + text + '</span></div>';
}}
function stop() {{
  timers.forEach(clearTimeout); timers = [];
  if (ticker) {{ clearInterval(ticker); ticker = null; }}
  $('run').disabled = false;
}}
function steps(d, upto, now) {{
  $('steps').innerHTML = d.stages.map(function (s, i) {{
    var cls = i < upto ? 'done' : (i === upto && now ? 'now' : '');
    var ic = i < upto ? '&#10003;' : (i === upto && now ? '<span class="spin"></span>' : '&middot;');
    return '<li class="' + cls + '"><span class="ic">' + ic + '</span>' + s.text +
      '<span class="d">' + (s.end - s.start).toFixed(2) + ' s</span></li>';
  }}).join('');
}}
function label(d) {{
  $('banner').textContent = 'Replaying a recorded run \\u00b7 ' + d.hw + ' \\u00b7 ' + d.when +
    ' - live inference is off on this page';
}}
function show(sid) {{
  stop(); cur = sid; var d = DATA[sid];
  label(d);
  $('audio').src = d.audio;
  $('summary').innerHTML = d.summary;
  $('timeline').innerHTML = d.timeline;
  $('transcript').innerHTML = d.transcript;
  steps(d, d.stages.length, false);
  pill('replay', 'Showing a recorded run. Press Run to replay it at its recorded speed.');
}}
function run() {{
  var d = DATA[cur]; stop(); label(d);
  $('run').disabled = true;
  $('summary').innerHTML = '<div class="ph">Replaying the recorded run...</div>';
  $('timeline').innerHTML = ''; $('transcript').innerHTML = '';
  var t0 = performance.now();
  ticker = setInterval(function () {{
    pill('warm', 'Replaying recorded run: ' + ((performance.now() - t0) / 1000).toFixed(2) + ' s');
  }}, 50);
  d.stages.forEach(function (s, i) {{
    timers.push(setTimeout(function () {{ steps(d, i, true); }}, s.start * 1000));
    timers.push(setTimeout(function () {{
      steps(d, i + 1, true);
      if (s.stage === 'diarization') {{
        $('timeline').innerHTML = d.timeline;
        $('timeline').firstChild.classList.add('grow');
      }}
    }}, s.end * 1000));
  }});
  var end = d.stages.length ? d.stages[d.stages.length - 1].end : 0;
  timers.push(setTimeout(function () {{
    stop();
    $('timeline').innerHTML = d.timeline;
    $('transcript').innerHTML = d.transcript; $('transcript').firstChild.classList.add('fade');
    $('summary').innerHTML = d.summary; $('summary').firstChild.classList.add('fade');
    steps(d, d.stages.length, false);
    pill('ready', 'Replay finished in ' + end.toFixed(2) + ' s, as recorded on the GPU. Run it again any time.');
  }}, end * 1000 + 30));
}}
$('pick').addEventListener('change', function () {{ show(this.value); }});
$('run').addEventListener('click', run);
show({json.dumps(first)});
if (/[?&]run=1/.test(location.search)) run();
</script>
</body></html>
"""

OUT.mkdir(exist_ok=True)
(OUT / "index.html").write_text(page, encoding="utf-8")
readme = (HERE / "README.md").read_text(encoding="utf-8")
readme = re.sub(r"sdk: gradio\n", "sdk: static\n", readme)
readme = re.sub(r"(sdk_version|python_version|app_file|suggested_hardware):.*\n", "", readme)
readme = re.sub(r"preload_from_hub:\n(  - .*\n)+", "", readme)
(OUT / "README.md").write_text(readme.replace("---\n\n", "app_file: index.html\n---\n\n", 1),
                               encoding="utf-8")
print(f"wrote {OUT / 'index.html'} with {len(order)} recorded runs")
