"""HTML rendering shared by the Gradio app (live and replay) and the static page.

Pure Python, no Gradio import, so build_static.py renders exactly what the Space shows.
Colours come from CSS variables that Gradio defines (and static/index.html redefines),
so the same markup works in light and dark themes.
"""
from __future__ import annotations

import html

REPO_URL = "https://github.com/CyberRik/indic-speaker-asr"
WRITEUP_URL = f"{REPO_URL}/blob/main/writeup/writeup.pdf"
FLEURS_URL = "https://huggingface.co/datasets/google/fleurs"

COLORS = ["#3b82f6", "#f97316", "#10b981", "#a855f7", "#ef4444", "#14b8a6",
          "#eab308", "#ec4899"]

LANGUAGES = [
    ("Auto-detect", "auto"),
    ("Hindi", "hi"), ("Marathi", "mr"), ("Bengali", "bn"), ("Gujarati", "gu"),
    ("Kannada", "kn"), ("Malayalam", "ml"), ("Odia", "or"), ("Punjabi", "pa"),
    ("Tamil", "ta"), ("Telugu", "te"),
]
LANG_NAME = {v: k for k, v in LANGUAGES[1:]}

CSS = """
.isa-wrap {font-family: var(--font, system-ui, sans-serif); color: var(--body-text-color);}
.isa-dim {color: var(--body-text-color-subdued); font-size: 0.88em;}
.isa-hero h1 {margin: 0 0 4px; font-size: 1.75em; line-height: 1.2;}
.isa-hero p {margin: 4px 0 10px; font-size: 1.05em;}
.isa-badges a {display: inline-block; margin: 0 6px 6px 0; padding: 3px 10px;
  border-radius: 999px; border: 1px solid var(--border-color-primary);
  text-decoration: none; font-size: 0.85em; color: var(--body-text-color);}
.isa-badges a b {color: #3b82f6;}
.isa-pill {display: inline-flex; align-items: center; gap: 8px; padding: 5px 12px;
  border-radius: 999px; font-size: 0.9em; border: 1px solid var(--border-color-primary);}
.isa-dot {width: 9px; height: 9px; border-radius: 50%; display: inline-block;}
.isa-warm .isa-dot {background: #eab308; animation: isa-pulse 1.2s infinite;}
.isa-ready .isa-dot {background: #10b981;}
.isa-err .isa-dot {background: #ef4444;}
.isa-replay .isa-dot {background: #a855f7;}
@keyframes isa-pulse {50% {opacity: 0.25;}}
.isa-src {display: inline-block; font-size: 0.8em; font-weight: 600; letter-spacing: 0.02em;
  padding: 2px 9px; border-radius: 6px; margin-bottom: 6px;}
.isa-src.rec {background: rgba(168,85,247,0.15); color: #a855f7;}
.isa-src.live {background: rgba(16,185,129,0.15); color: #10b981;}
.isa-summary {margin: 4px 0 12px; line-height: 1.5;}
.isa-tl {margin: 6px 0 14px;}
.isa-lane {display: flex; align-items: center; gap: 8px; margin: 5px 0;}
.isa-lane-name {flex: 0 0 92px; font-size: 0.85em; font-weight: 600; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis;}
.isa-track {position: relative; flex: 1; height: 18px; border-radius: 4px;
  background: var(--background-fill-secondary, rgba(127,127,127,0.12));}
.isa-bar {position: absolute; top: 2px; bottom: 2px; border-radius: 3px; min-width: 2px;}
.isa-bar.ref {background: rgba(127,127,127,0.45); font-size: 10px; color: #fff;
  text-align: center; line-height: 14px; overflow: hidden;}
.isa-axis {position: relative; height: 16px; margin-left: 100px; font-size: 0.75em;
  color: var(--body-text-color-subdued);}
.isa-axis span {position: absolute; transform: translateX(-50%);}
.isa-axis span:first-child {transform: none;}
.isa-axis span:last-child {transform: translateX(-100%);}
.isa-turn {border-left: 4px solid; padding: 2px 0 2px 12px; margin: 0 0 12px;}
.isa-turn-meta {font-size: 0.82em; color: var(--body-text-color-subdued);}
.isa-turn-meta b {margin-right: 6px;}
.isa-turn-text {font-size: 1.12em; line-height: 1.6;}
.isa-transcript {max-height: 460px; overflow-y: auto; padding-right: 4px;}
.isa-limits {border-left: 4px solid #eab308; padding: 6px 12px; margin: 8px 0;
  background: rgba(234,179,8,0.08); border-radius: 4px; font-size: 0.92em;}
.isa-table {border-collapse: collapse; font-size: 0.9em; width: 100%;}
.isa-table th, .isa-table td {border-bottom: 1px solid var(--border-color-primary);
  padding: 5px 8px; text-align: right;}
.isa-table th:first-child, .isa-table td:first-child {text-align: left;}
.isa-table tr.best td {font-weight: 700;}
.isa-scroll {overflow-x: auto;}
@media (max-width: 640px) {
  .isa-lane-name {flex-basis: 72px; font-size: 0.78em;}
  .isa-axis {margin-left: 80px;}
  .isa-hero h1 {font-size: 1.4em;}
}
"""


def sample_label(meta: dict) -> str:
    name = LANG_NAME.get(meta["lang"], meta["lang"])
    n, turns = meta.get("n_readers", 4), len(meta["turns"])
    return f"{name} - {n} speakers, {turns} turns, {meta['duration']:.0f} s"


def esc(s) -> str:
    return html.escape(str(s))


def ts(sec: float) -> str:
    m, s = divmod(max(float(sec), 0.0), 60)
    return f"{int(m)}:{s:04.1f}"


def _spk_key(s: str):
    tail = s.split()[-1]
    return int(tail) if tail.isdigit() else 99


def speaker_colors(res: dict) -> dict:
    spk = {t["speaker"] for t in res.get("turns", [])} | {
        d["speaker"] for d in res.get("diarization", [])}
    return {s: COLORS[i % len(COLORS)] for i, s in enumerate(sorted(spk, key=_spk_key))}


def hero_html() -> str:
    return f"""
<div class="isa-wrap isa-hero">
 <h1>Who said what, in multi-speaker Indic audio</h1>
 <p>Speaker diarization + Indic ASR + word-to-speaker attribution, across nine scripts.
 Benchmarked on 12.26 h of real YouTube conversations with 2-8 speakers.</p>
 <div class="isa-badges">
  <a href="{REPO_URL}" target="_blank"><b>GitHub</b> CyberRik/indic-speaker-asr</a>
  <a href="{WRITEUP_URL}" target="_blank"><b>Write-up</b> PDF, 2 pages</a>
  <a href="{REPO_URL}/blob/main/data/results/results_table.md" target="_blank"><b>Results</b> full tables</a>
  <a href="https://huggingface.co/pyannote/speaker-diarization-3.1" target="_blank"><b>pyannote</b> 3.1</a>
  <a href="https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual" target="_blank"><b>AI4Bharat</b> IndicConformer-600M</a>
  <a href="https://huggingface.co/Systran/faster-whisper-large-v3" target="_blank"><b>Whisper</b> large-v3</a>
 </div>
</div>"""


def status_html(state: str, text: str) -> str:
    return (f'<div class="isa-wrap"><span class="isa-pill isa-{state}">'
            f'<span class="isa-dot"></span>{esc(text)}</span></div>')


def summary_html(res: dict, origin: str, sample_label: str | None = None) -> str:
    if origin == "live":
        src = '<span class="isa-src live">LIVE RESULT - just computed on the GPU</span>'
    else:
        what = f" for the {esc(sample_label)} sample" if sample_label else ""
        src = (f'<span class="isa-src rec">RECORDED RUN{what} - real output of the live '
               f'Space on a T4 GPU</span>')
    lang = res.get("indicconformer_lang")
    if res.get("asr_source") == "whisper":
        asr = (f"IndicConformer's language vote said <b>{esc(lang)}</b> (outside the nine served "
               f"scripts), so the words come from the <b>Whisper large-v3 fallback</b>.")
    else:
        how = "you chose" if res.get("indicconformer_lang_forced") else "detected automatically"
        asr = (f"Words from <b>IndicConformer-600M</b>, decoded in "
               f"<b>{esc(LANG_NAME.get(lang, lang))}</b> ({how}).")
    tm = res.get("timing_sec", {})
    took = (f" Processed in <b>{tm['total']:.1f} s</b> on {'a T4 GPU' if res.get('device') == 'cuda' else 'CPU'}."
            if "total" in tm else "")
    trunc = (f" Only the first {res['settings']['max_sec']:.0f} s of the "
             f"{res['input_duration']:.0f} s upload were processed." if res.get("truncated") else "")
    return (f'<div class="isa-wrap">{src}<div class="isa-summary"><b>{res["n_speakers"]} speakers</b> '
            f'in {res["duration"]:.1f} s of audio, {len(res["turns"])} turns, '
            f'{res["stats"]["n_words"]} words. {asr}{took}{trunc}</div></div>')


def timeline_html(res: dict, ref_turns: list | None = None) -> str:
    dur = max(float(res.get("duration") or 0), 0.1)
    col = speaker_colors(res)
    pct = lambda x: f"{100 * max(0.0, min(float(x), dur)) / dur:.3f}%"  # noqa: E731
    lanes = []
    by_spk: dict[str, list] = {}
    for d in res.get("diarization", []):
        by_spk.setdefault(d["speaker"], []).append(d)
    for spk in sorted(by_spk, key=_spk_key):
        bars = "".join(
            f'<div class="isa-bar" title="{esc(spk)} {ts(d["start"])}-{ts(d["end"])}" '
            f'style="left:{pct(d["start"])};width:calc({pct(d["end"])} - {pct(d["start"])});'
            f'background:{col[spk]}"></div>' for d in by_spk[spk])
        lanes.append(f'<div class="isa-lane"><div class="isa-lane-name" style="color:{col[spk]}">'
                     f'{esc(spk)}</div><div class="isa-track">{bars}</div></div>')
    if ref_turns:
        bars = "".join(
            f'<div class="isa-bar ref" title="Reader {i + 1}: {ts(t["start"])}-{ts(t["end"])}" '
            f'style="left:{pct(t["start"])};width:calc({pct(t["end"])} - {pct(t["start"])})">'
            f'R{i + 1}</div>' for i, t in enumerate(ref_turns))
        lanes.append('<div class="isa-lane"><div class="isa-lane-name isa-dim" '
                     'title="Ground truth: where each reader\'s sentence is in the clip">'
                     f'Truth</div><div class="isa-track">{bars}</div></div>')
    ticks = 5
    axis = "".join(f'<span style="left:{100 * i / ticks:.1f}%">{ts(dur * i / ticks)}</span>'
                   for i in range(ticks + 1))
    legend = ('Who speaks when (pyannote 3.1)' +
              ('; grey "Truth" lane: where each reader\'s sentence really is' if ref_turns else ''))
    return (f'<div class="isa-wrap isa-tl"><div class="isa-dim" style="margin-bottom:4px">'
            f'{legend}</div>{"".join(lanes) or "<i>No speech found.</i>"}'
            f'<div class="isa-axis">{axis}</div></div>')


def transcript_html(res: dict) -> str:
    col = speaker_colors(res)
    rows = "".join(
        f'<div class="isa-turn" style="border-color:{col.get(t["speaker"], "#888")}">'
        f'<div class="isa-turn-meta"><b style="color:{col.get(t["speaker"], "#888")}">'
        f'{esc(t["speaker"])}</b>{ts(t["start"])} - {ts(t["end"])}</div>'
        f'<div class="isa-turn-text">{esc(t["text"])}</div></div>' for t in res.get("turns", []))
    return (f'<div class="isa-wrap isa-transcript">'
            f'{rows or "<i>No words were recognised.</i>"}</div>')


RESULTS_ROWS = [
    ("IndicConformer, naive decode", "93.66", "94.15", "18.54", "27.34", False),
    ("IndicConformer, language-locked", "78.82", "79.67", "20.12", "27.34", False),
    ("+ language-ID fallback to Whisper (this demo)", "71.71", "72.96", "9.32", "27.34", True),
    ("Whisper large-v3 alone", "85.70", "86.67", "21.27", "27.34", False),
]


def results_html() -> str:
    rows = "".join(
        f'<tr class="{"best" if best else ""}"><td>{esc(n)}</td><td>{w}</td><td>{c}</td>'
        f'<td>{wd}</td><td>{d}</td></tr>' for n, w, c, wd, d, best in RESULTS_ROWS)
    return f"""
<div class="isa-wrap">
 <h3 style="margin:4px 0">Results on the benchmark</h3>
 <div class="isa-dim">99 real YouTube conversations, 12.26 h, 9 scripts, 2-8 speakers; every system
 x pyannote 3.1. Lower is better. Strict scoring: DER at collar 0 with overlapped speech scored.</div>
 <div class="isa-scroll"><table class="isa-table">
  <tr><th>System</th><th>WER</th><th>cpWER</th><th>WDER</th><th>DER</th></tr>{rows}
 </table></div>
 <p class="isa-dim">The language-ID fallback cut cpWER from 79.67 to 72.96 with 0 of 99 recordings
 worse, and halved the word-diarization error (20.12 to 9.32). WER/cpWER: word errors, without /
 with speaker labels. WDER: words given to the wrong speaker. DER: diarization time error.</p>
</div>"""


HOW_HTML = f"""
<div class="isa-wrap">
 <h3 style="margin:4px 0">How it works</h3>
 <ol style="margin:4px 0 8px 18px; line-height:1.55">
  <li><b>Diarization</b>: pyannote 3.1 finds who speaks when.</li>
  <li><b>ASR, once per recording</b>: IndicConformer-600M (ONNX, CTC). Its output layer is one
   softmax <i>per language</i>, so the recording is first given one language by a frame vote and
   then decoded inside that language only. A naive argmax over all languages spells words in
   several scripts at once (WER 93.66 vs 78.82).</li>
  <li><b>Language-ID fallback</b>: if that vote lands outside the nine served scripts (Hindi and
   Marathi, Bengali, Gujarati, Kannada, Malayalam, Odia, Punjabi, Tamil, Telugu), the words come
   from Whisper large-v3 instead.</li>
  <li><b>Attribution</b>: every word goes to the speaker turn it overlaps most.</li>
 </ol>
 <p class="isa-dim">The 25 samples join read sentences by two to four different
 <a href="{FLEURS_URL}" target="_blank">Google FLEURS</a> readers (CC BY 4.0) with 0.5 s gaps;
 in the two-speaker clips the first voice returns after the second. Clean read speech, so
 easier than the conversational benchmark. Code:
 <a href="{REPO_URL}/tree/main/space" target="_blank">space/</a> imports the repo's
 <a href="{REPO_URL}/tree/main/pipeline" target="_blank">pipeline/</a> stages directly.</p>
</div>"""

LIMITS_HTML = """
<div class="isa-wrap isa-limits"><b>Known limits.</b> Auto language ID can mistake Hindi for
Urdu (it does on the Hindi sample; the Whisper fallback then takes over), so pick the language
if you know it. Speaker counts are estimated and can merge similar voices; set the number of
speakers if you know it. Spontaneous, noisy or code-mixed speech is hard: about 72% word error on
the benchmark. Input is capped at 3 minutes.</div>"""
