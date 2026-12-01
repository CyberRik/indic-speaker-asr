"""Build a static (no-Python) replay page from replay/*.json.

    python space/build_static.py      # writes space/static/index.html + README.md

Hugging Face serves Static Spaces for free, while a Gradio Space on cpu-basic
needs a PRO plan. This page shows the same recorded outputs as DEMO_MODE=replay,
with the same audio, so the demo can outlive the GPU credits at no cost.
`deploy.py --mode static` publishes it to the Space.
"""
import html
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "static"
COLORS = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#db2777"]
NAMES = {"hi": "Hindi", "mr": "Marathi", "bn": "Bengali", "gu": "Gujarati", "kn": "Kannada",
         "ml": "Malayalam", "or": "Odia", "pa": "Punjabi", "ta": "Tamil", "te": "Telugu"}

samples = json.loads((HERE / "samples" / "samples.json").read_text(encoding="utf-8"))
app_src = (HERE / "app.py").read_text(encoding="utf-8")
about_md = re.search(r'ABOUT = """(.*?)"""', app_src, re.S).group(1)


def md_to_html(md: str) -> str:
    """Just enough Markdown for the ABOUT block: headings, lists, tables, bold, links."""
    out, table = [], []

    def inline(s):
        s = html.escape(s, quote=False)
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"\*(.+?)\*", r"<i>\1</i>", s)
        s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
        return re.sub(r"\[(.+?)\]\((.+?)\)", r'<a href="\2">\1</a>', s)

    para = []
    for line in md.strip().splitlines() + [""]:
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if not all(set(c) <= set("-: ") for c in cells):
                table.append(cells)
            continue
        if table:
            head, *body = table
            out.append("<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr>"
                       + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>"
                                 for r in body) + "</table>")
            table = []
        if not line.strip() or line.startswith("#") or re.match(r"\d+\. ", line):
            if para:
                out.append("<p>" + inline(" ".join(para)) + "</p>")
                para = []
        if line.startswith("### "):
            out.append(f"<h3>{inline(line[4:])}</h3>")
        elif re.match(r"\d+\. ", line):
            out.append(f"<p class=step>{inline(line)}</p>")
        elif line.strip():
            if out and out[-1].startswith("<p class=step>") and line.startswith("   "):
                out[-1] = out[-1][:-4] + " " + inline(line.strip()) + "</p>"
            else:
                para.append(line.strip())
    return "\n".join(out)


def ts(sec):
    m, s = divmod(max(sec, 0.0), 60)
    return f"{int(m):02d}:{s:04.1f}"


cards = []
for sid, meta in samples.items():
    p = HERE / "replay" / f"{sid}.json"
    if not p.exists():
        continue
    res = json.loads(p.read_text(encoding="utf-8"))
    spk = sorted({t["speaker"] for t in res["turns"]})
    col = {s: COLORS[i % len(COLORS)] for i, s in enumerate(spk)}
    turns = "".join(
        f'<div class=turn style="border-color:{col[t["speaker"]]}"><div class=meta>'
        f'<b style="color:{col[t["speaker"]]}">{html.escape(t["speaker"])}</b> '
        f'{ts(t["start"])} - {ts(t["end"])}</div><div class=text>{html.escape(t["text"])}</div></div>'
        for t in res["turns"])
    src = ("Whisper large-v3 (language-ID fallback)" if res["asr_source"] == "whisper"
           else f"IndicConformer-600M, {res['indicconformer_lang']} block")
    tm = res.get("timing_sec", {})
    ref = ", ".join(f"{t['start']:.1f}-{t['end']:.1f} s" for t in meta["turns"])
    cards.append(f"""
<section class=card>
 <h2>{NAMES.get(meta['lang'], meta['lang'])} <span class=dim>{meta['duration']:.0f} s, 4 readers</span></h2>
 <audio controls preload=none src="samples/{meta['file']}"></audio>
 <p class=dim>{res['n_speakers']} speakers found by pyannote 3.1 &middot; words from {src}
 &middot; {tm.get('total', 0):.1f} s on {res.get('device', '?')}<br>Constructed turn boundaries: {ref}</p>
 {turns}
</section>""")

page = f"""<!doctype html>
<html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1">
<title>Indic Speaker ASR</title>
<style>
:root {{ --bg:#ffffff; --fg:#1f2937; --dim:#6b7280; --card:#f9fafb; --line:#e5e7eb; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#0f1115; --fg:#e5e7eb; --dim:#9ca3af; --card:#171a21; --line:#2a2f3a; }} }}
body {{ background:var(--bg); color:var(--fg); font:16px/1.5 system-ui, sans-serif; margin:0; }}
main {{ max-width:880px; margin:0 auto; padding:24px 16px; }}
.dim {{ color:var(--dim); font-size:.9em; font-weight:normal; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; margin:18px 0; }}
.card h2 {{ margin:0 0 8px; font-size:1.2em; }}
audio {{ width:100%; }}
.turn {{ border-left:4px solid; padding-left:10px; margin:10px 0; }}
.meta {{ font-size:.85em; color:var(--dim); }}
.text {{ font-size:1.1em; }}
table {{ border-collapse:collapse; font-size:.9em; display:block; overflow-x:auto; }}
td, th {{ border:1px solid var(--line); padding:4px 8px; }}
a {{ color:#2563eb; }}
</style></head><body><main>
<h1>Indic speaker-attributed ASR</h1>
<p><b>Who said what, in multi-speaker Indic audio.</b> These outputs were produced by the live GPU
version of this demo (pyannote 3.1 + IndicConformer-600M with a Whisper large-v3 language-ID
fallback) on the bundled samples and saved verbatim. The live models are not running now; the
code is at <a href="https://github.com/CyberRik/indic-speaker-asr">github.com/CyberRik/indic-speaker-asr</a>.</p>
{''.join(cards)}
<section>{md_to_html(about_md)}</section>
</main></body></html>
"""

OUT.mkdir(exist_ok=True)
(OUT / "index.html").write_text(page, encoding="utf-8")
readme = (HERE / "README.md").read_text(encoding="utf-8")
readme = re.sub(r"sdk: gradio\n", "sdk: static\n", readme)
readme = re.sub(r"(sdk_version|python_version|app_file|suggested_hardware):.*\n", "", readme)
(OUT / "README.md").write_text(readme.replace("---\n\n", "app_file: index.html\n---\n\n", 1),
                               encoding="utf-8")
print(f"wrote {OUT / 'index.html'} with {len(cards)} samples")
