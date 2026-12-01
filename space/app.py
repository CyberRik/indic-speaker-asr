"""
Gradio demo: who said what, in multi-speaker Indic audio.

Runs the repo's best configuration end to end on one uploaded clip:

    pyannote 3.1 diarization          (pipeline/stage3_diarize.py, PyannoteBackend)
    IndicConformer-600M, language-locked CTC decode
                                      (pipeline/stage4_asr.py, IndicConformerBackend)
    language-ID fallback to Whisper large-v3 when IndicConformer's own language
    vote lands outside the served languages
                                      (pipeline/stage4_fallback.py, TARGET_LANGS)
    word -> speaker by maximum overlap (pipeline/stage4_attribute.py, attribute_clip)

The model code is imported from pipeline/, not re-implemented here.

Two modes, chosen by the DEMO_MODE environment variable:

    live    (default) load the models on the GPU and process uploads
    replay  load no model; show outputs that the live Space produced for the
            bundled samples (replay/*.json, written by make_replay.py), so the
            Space can run on free CPU hardware
"""

from __future__ import annotations

import glob
import html
import json
import os
import sys
import tempfile
import time
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEMO_MODE = os.environ.get("DEMO_MODE", "live").strip().lower()
MAX_SEC = float(os.environ.get("MAX_SEC", "180"))
SAMPLE_RATE = 16000


def _ensure_cuda_libs() -> None:
    """Put the pip-installed NVIDIA libraries on LD_LIBRARY_PATH, then re-exec.

    torch, onnxruntime-gpu and CTranslate2 (faster-whisper) all want cuDNN 9 and
    cuBLAS 12. torch ships them as nvidia-* wheels, but onnxruntime and
    CTranslate2 dlopen them by soname and do not look inside site-packages, so
    without this one of them silently drops to the CPU. LD_LIBRARY_PATH is read
    by the loader at process start, hence the re-exec.
    """
    if os.environ.get("_ISA_CUDA_LIBS") or not sys.platform.startswith("linux"):
        return
    import importlib.util

    spec = importlib.util.find_spec("nvidia")
    dirs = []
    for base in (spec.submodule_search_locations if spec else None) or []:
        dirs += sorted(glob.glob(os.path.join(base, "*", "lib")))
    os.environ["_ISA_CUDA_LIBS"] = "1"
    if dirs:
        old = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = ":".join(dirs + ([old] if old else []))
        os.execv(sys.executable, [sys.executable] + sys.argv)


if DEMO_MODE == "live":
    _ensure_cuda_libs()

import gradio as gr  # noqa: E402

# pipeline/ sits next to app.py on the Space, and one level up in the repo.
for cand in (HERE / "pipeline", HERE.parent / "pipeline"):
    if (cand / "stage4_asr.py").exists():
        sys.path.insert(0, str(cand))
        break

SAMPLES = json.loads((HERE / "samples" / "samples.json").read_text(encoding="utf-8"))
REPLAY_DIR = HERE / "replay"

LANGUAGES = [
    ("Auto-detect (benchmarked setting)", "auto"),
    ("Hindi", "hi"), ("Marathi", "mr"), ("Bengali", "bn"), ("Gujarati", "gu"),
    ("Kannada", "kn"), ("Malayalam", "ml"), ("Odia", "or"), ("Punjabi", "pa"),
    ("Tamil", "ta"), ("Telugu", "te"),
]
LANG_NAME = {v: k for k, v in LANGUAGES}
LANG_NAME["auto"] = "auto"
SAMPLE_LABEL = {
    sid: f"{LANG_NAME.get(m['lang'], m['lang'])} - {m['duration']:.0f} s, 4 readers (FLEURS)"
    for sid, m in SAMPLES.items()
}


# --------------------------------------------------------------------------
# live pipeline
# --------------------------------------------------------------------------

class Pipeline:
    """The three models, loaded once at startup."""

    def __init__(self):
        import numpy as np
        import torch
        from stage3_diarize import PyannoteBackend
        from stage4_asr import BLOCK_SIZE, IndicConformerBackend, WhisperBackend

        self.np, self.torch = np, torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[env ] device={self.device}", flush=True)
        token = os.environ.get("HF_TOKEN") or None

        t0 = time.time()
        self.diar = PyannoteBackend("pyannote31", token, self.device)
        # PyannoteBackend hands the pipeline a file path. Feed it the waveform
        # instead, so decoding does not depend on the container's FFmpeg build,
        # and so the speaker-count hint can be passed through.
        self.diar.pipeline = _WaveformFeeder(self.diar.pipeline, torch)

        class LockableIC(IndicConformerBackend):
            """IndicConformerBackend whose language vote can be pinned.

            With `forced_block` set, every other language block is masked out
            before the vote, so the clip is decoded inside the chosen language's
            256-token block -- the same calibrated, per-language decode as the
            benchmarked setting, with the language taken from the user instead
            of from the model's frame vote.
            """
            forced_block = None

            def _forward(self, pcm):
                best_idx, best_val, blank_val, n, frame_sec = super()._forward(pcm)
                if self.forced_block is not None:
                    best_val = best_val.copy()
                    keep = best_val[:, self.forced_block].copy()
                    best_val[:] = -np.inf
                    best_val[:, self.forced_block] = keep
                return best_idx, best_val, blank_val, n, frame_sec

        self.ic = LockableIC(self.device, lang_lock=True)
        self.block_of = {self.ic.id2lang[b * BLOCK_SIZE]: b
                         for b in range(self.ic.blank_id // BLOCK_SIZE)}
        self.whisper = WhisperBackend(self.device)
        print(f"[env ] models ready in {time.time() - t0:.0f} s", flush=True)

    def run(self, audio_path: str, language: str, num_speakers: int) -> dict:
        import librosa
        from stage4_attribute import attribute_clip
        from stage4_fallback import TARGET_LANGS

        np = self.np
        timing = {}
        t0 = time.time()
        full = librosa.get_duration(path=audio_path)
        pcm, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True, duration=MAX_SEC)
        pcm = pcm.astype("float32")
        duration = pcm.shape[0] / SAMPLE_RATE
        if duration < 1.0:
            raise gr.Error("The audio is shorter than one second.")
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "input.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())
            timing["load"] = time.time() - t0

            t = time.time()
            self.diar.pipeline.num_speakers = num_speakers or None
            diar_turns = self.diar(wav_path, "input")
            timing["diarization"] = time.time() - t

        t = time.time()
        self.ic.forced_block = None if language == "auto" else self.block_of[language]
        try:
            ic = self.ic.transcribe(pcm, duration)
        finally:
            self.ic.forced_block = None
        timing["indicconformer"] = time.time() - t

        # stage4_fallback.py's rule, applied to one clip.
        source, asr, whisper_lang = "indicconformer", ic, None
        if ic["lang"] not in TARGET_LANGS:
            t = time.time()
            asr = self.whisper.transcribe(pcm, duration)
            timing["whisper"] = time.time() - t
            source, whisper_lang = "whisper", asr.get("lang")

        t = time.time()
        if diar_turns:
            att = attribute_clip(asr["words"], diar_turns)
        else:  # nothing heard by the diarizer: keep the words, one unknown speaker
            att = {"words": [dict(w, spk="?") for w in asr["words"]], "n_orphan": 0,
                   "n_overlap_words": 0, "n_boundary_words": 0}
        timing["attribution"] = time.time() - t
        timing["total"] = time.time() - t0

        names: dict[str, str] = {}
        for w in att["words"]:
            names.setdefault(w["spk"], f"Speaker {len(names) + 1}")
        for _s, _e, spk in sorted(diar_turns):
            names.setdefault(spk, f"Speaker {len(names) + 1}")

        turns = []
        for w in att["words"]:
            spk = names[w["spk"]]
            if turns and turns[-1]["speaker"] == spk:
                turns[-1]["end"] = w["end"]
                turns[-1]["text"] += " " + w["w"]
            else:
                turns.append({"speaker": spk, "start": w["start"], "end": w["end"],
                              "text": w["w"]})

        return {
            "settings": {"language": language, "num_speakers": num_speakers or "auto",
                         "max_sec": MAX_SEC},
            "duration": round(duration, 2),
            "input_duration": round(full, 2),
            "truncated": full > duration + 0.05,
            "indicconformer_lang": ic["lang"],
            "indicconformer_lang_forced": language != "auto",
            "indicconformer_lang_frames": dict(list(ic.get("lang_frames", {}).items())[:4]),
            "asr_source": source,
            "whisper_lang": whisper_lang,
            "n_speakers": len({t[2] for t in diar_turns}),
            "turns": [dict(t, start=round(t["start"], 2), end=round(t["end"], 2))
                      for t in turns],
            "diarization": [{"speaker": names[s], "start": round(a, 2), "end": round(b, 2)}
                            for a, b, s in diar_turns],
            "stats": {"n_words": len(att["words"]), "n_orphan": att["n_orphan"],
                      "n_overlap_words": att["n_overlap_words"],
                      "n_boundary_words": att["n_boundary_words"]},
            "timing_sec": {k: round(v, 2) for k, v in timing.items()},
            "device": self.device,
            "models": {"diarization": "pyannote/speaker-diarization-3.1",
                       "asr": "ai4bharat/indic-conformer-600m-multilingual (CTC, language-locked)",
                       "fallback": "faster-whisper large-v3 (greedy, temperature 0)"},
        }


class _WaveformFeeder:
    """Wraps a pyannote Pipeline: path in, in-memory waveform to the model."""

    def __init__(self, pipeline, torch):
        self.pipeline, self.torch, self.num_speakers = pipeline, torch, None

    def __call__(self, path):
        from stage4_asr import read_wav

        wav = self.torch.from_numpy(read_wav(Path(path))).unsqueeze(0)
        kwargs = {"num_speakers": self.num_speakers} if self.num_speakers else {}
        return self.pipeline({"waveform": wav, "sample_rate": SAMPLE_RATE}, **kwargs)


# --------------------------------------------------------------------------
# rendering (shared by live and replay)
# --------------------------------------------------------------------------

COLORS = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#db2777",
          "#0891b2", "#65a30d"]


def _ts(sec: float) -> str:
    m, s = divmod(max(sec, 0.0), 60)
    return f"{int(m):02d}:{s:04.1f}"


def render(res: dict):
    speakers = sorted({t["speaker"] for t in res["turns"]},
                      key=lambda s: int(s.split()[-1]) if s.split()[-1].isdigit() else 99)
    color = {s: COLORS[i % len(COLORS)] for i, s in enumerate(speakers)}
    rows = []
    for t in res["turns"]:
        c = color[t["speaker"]]
        rows.append(
            f'<div style="margin:0 0 10px 0;padding-left:10px;border-left:4px solid {c}">'
            f'<div style="font-size:0.85em;opacity:0.75"><b style="color:{c}">'
            f'{html.escape(t["speaker"])}</b> &nbsp;{_ts(t["start"])} - {_ts(t["end"])}</div>'
            f'<div style="font-size:1.1em;line-height:1.5">{html.escape(t["text"])}</div></div>')
    transcript = "".join(rows) or "<i>No words were recognised.</i>"

    table = [[t["speaker"], t["start"], t["end"], t["text"]] for t in res["turns"]]

    lang = res["indicconformer_lang"]
    how = "chosen by you" if res.get("indicconformer_lang_forced") else "its own frame vote"
    if res["asr_source"] == "whisper":
        asr_line = (f"IndicConformer's frame vote said **{lang}**, which is outside the served "
                    f"languages, so the words come from the **Whisper large-v3 fallback** "
                    f"(Whisper language: {res.get('whisper_lang')}).")
    else:
        asr_line = (f"Words from **IndicConformer-600M**, decoded inside the "
                    f"**{LANG_NAME.get(lang, lang)} ({lang})** block ({how}).")
    tm = res.get("timing_sec", {})
    parts = [f"{k} {v:.1f} s" for k, v in tm.items() if k not in ("load", "total")]
    s = res["stats"]
    info = [
        f"**{res['n_speakers']} speaker(s)** found by pyannote 3.1 in "
        f"{res['duration']:.1f} s of audio; {len(res['turns'])} turns, {s['n_words']} words.",
        asr_line,
        f"Words on a turn boundary: {s['n_boundary_words']}, in overlapped speech: "
        f"{s['n_overlap_words']}, outside any turn (given to the nearest): {s['n_orphan']}.",
    ]
    if tm:
        info.append(f"Time: {tm.get('total', 0):.1f} s on {res.get('device', '?')} "
                    f"({', '.join(parts)}).")
    if res.get("truncated"):
        info.append(f"Only the first {res['settings']['max_sec']:.0f} s of the "
                    f"{res['input_duration']:.0f} s upload were processed.")
    return transcript, table, "\n\n".join(info), res


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------

ABOUT = """
### How it works

1. **Diarization** - `pyannote/speaker-diarization-3.1` finds who speaks when.
2. **ASR, once per recording** - AI4Bharat **IndicConformer-600M** (ONNX, CTC head).
   Its CTC head is a *multi-softmax*: each language has its own 256-token block, so the
   recording is first assigned one language by a frame vote and then decoded inside that
   block only. A naive argmax over all blocks spells words in several scripts at once.
3. **Language-ID fallback** - if the vote lands outside the nine served scripts (Hindi and
   Marathi, Bengali, Gujarati, Kannada, Malayalam, Odia, Punjabi, Tamil, Telugu: in the
   benchmark it chose Urdu or Nepali on 13 of 99 recordings), the words come from
   **Whisper large-v3** instead.
4. **Attribution** - every word goes to the diarizer turn it overlaps most; consecutive
   words of one speaker form a turn.

Choosing a language pins step 2 to that language (step 3 then never triggers);
*Auto-detect* is the setting that was benchmarked.

### Results (12.26 h of YouTube conversation, 99 recordings, 9 scripts, 2-8 speakers)

| System (x pyannote 3.1) | WER | cpWER | WDER | DER |
|---|---|---|---|---|
| IndicConformer, naive decode | 93.66 | 94.15 | 18.54 | 27.34 |
| IndicConformer, language-locked | 78.82 | 79.67 | 20.12 | 27.34 |
| **+ language-ID fallback to Whisper (this demo)** | **71.71** | **72.96** | **9.32** | 27.34 |
| Whisper large-v3 | 85.70 | 86.67 | 21.27 | 27.34 |

Strict scoring: DER at collar 0 with overlapped speech scored. The fallback improved
cpWER on the corpus with 0 of 99 recordings worse. Spontaneous conversational Indic
speech is hard: expect many word errors, especially on noisy or code-mixed audio.

**Samples** are four read sentences by four different FLEURS readers (alternating
male/female), joined with 0.5 s gaps - clean read speech, so easier than the benchmark.
Source: [Google FLEURS](https://huggingface.co/datasets/google/fleurs), CC BY 4.0.

Code, write-up and full results: [github.com/CyberRik/indic-speaker-asr](https://github.com/CyberRik/indic-speaker-asr)
"""

HEADER = """
# Indic speaker-attributed ASR
**Who said what, in multi-speaker Indic audio.** Upload a recording (up to {max_min} min) in
one of nine Indic scripts and get a speaker-labelled, timestamped transcript.
"""

REPLAY_NOTE = """
> **Replay mode.** This Space is on free CPU hardware with no model loaded. The outputs
> below were produced by the live GPU version of this Space on the bundled samples and
> saved verbatim. Run it yourself from the [repository](https://github.com/CyberRik/indic-speaker-asr).
"""

CSS = ".transcript {max-height: 520px; overflow-y: auto; padding: 6px}"


def build_live(pipe: Pipeline):
    def run(audio, language, num_speakers):
        if not audio:
            raise gr.Error("Upload an audio file or pick a sample first.")
        return render(pipe.run(audio, language, int(num_speakers or 0)))

    with gr.Blocks(title="Indic speaker-attributed ASR", css=CSS) as demo:
        gr.Markdown(HEADER.format(max_min=f"{MAX_SEC / 60:g}"))
        with gr.Row():
            with gr.Column(scale=2):
                audio = gr.Audio(label="Audio", type="filepath", sources=["upload", "microphone"])
                language = gr.Dropdown(LANGUAGES, value="auto", label="Language")
                nspk = gr.Number(value=0, precision=0, minimum=0, maximum=8,
                                 label="Number of speakers (0 = let the diarizer decide)")
                btn = gr.Button("Transcribe", variant="primary")
                gr.Examples(
                    examples=[[str(HERE / "samples" / m["file"]), "auto", 0]
                              for m in SAMPLES.values()],
                    example_labels=list(SAMPLE_LABEL.values()),
                    inputs=[audio, language, nspk], label="Samples (FLEURS, CC BY 4.0)")
            with gr.Column(scale=3):
                info = gr.Markdown()
                transcript = gr.HTML(elem_classes="transcript")
        with gr.Accordion("Turns as a table / raw JSON", open=False):
            table = gr.Dataframe(headers=["speaker", "start", "end", "text"], wrap=True)
            raw = gr.JSON()
        with gr.Accordion("How it works / results", open=True):
            gr.Markdown(ABOUT)
        btn.click(run, [audio, language, nspk], [transcript, table, info, raw],
                  api_name="transcribe")
    return demo


def build_replay():
    available = {sid: REPLAY_DIR / f"{sid}.json" for sid in SAMPLES
                 if (REPLAY_DIR / f"{sid}.json").exists()}
    choices = [(SAMPLE_LABEL[sid], sid) for sid in available]

    def show(sid):
        res = json.loads(available[sid].read_text(encoding="utf-8"))
        return (str(HERE / "samples" / SAMPLES[sid]["file"]), *render(res))

    with gr.Blocks(title="Indic speaker-attributed ASR", css=CSS) as demo:
        gr.Markdown(HEADER.format(max_min=f"{MAX_SEC / 60:g}") + REPLAY_NOTE)
        with gr.Row():
            with gr.Column(scale=2):
                pick = gr.Dropdown(choices, value=choices[0][1] if choices else None,
                                   label="Sample")
                audio = gr.Audio(label="Audio", type="filepath", interactive=False)
            with gr.Column(scale=3):
                info = gr.Markdown()
                transcript = gr.HTML(elem_classes="transcript")
        with gr.Accordion("Turns as a table / raw JSON", open=False):
            table = gr.Dataframe(headers=["speaker", "start", "end", "text"], wrap=True)
            raw = gr.JSON()
        with gr.Accordion("How it works / results", open=True):
            gr.Markdown(ABOUT)
        outs = [audio, transcript, table, info, raw]
        pick.change(show, pick, outs, api_name="replay")
        if choices:
            demo.load(show, pick, outs)
    return demo


if __name__ == "__main__":
    if DEMO_MODE == "replay":
        app = build_replay()
    else:
        app = build_live(Pipeline())
    app.queue(default_concurrency_limit=1, max_size=16).launch(
        allowed_paths=[str(HERE / "samples")])
