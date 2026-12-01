"""
Gradio demo: who said what, in multi-speaker Indic audio.

Runs the repo's best configuration end to end on one clip:

    pyannote 3.1 diarization          (pipeline/stage3_diarize.py, PyannoteBackend)
    IndicConformer-600M, language-locked CTC decode
                                      (pipeline/stage4_asr.py, IndicConformerBackend)
    language-ID fallback to Whisper large-v3 when IndicConformer's own language
    vote lands outside the served languages
                                      (pipeline/stage4_fallback.py, TARGET_LANGS)
    word -> speaker by maximum overlap (pipeline/stage4_attribute.py, attribute_clip)

The model code is imported from pipeline/, not re-implemented here.

Two modes, chosen by the DEMO_MODE environment variable:

    live    (default) the UI comes up at once showing a recorded result, while the
            models load on the GPU in a background thread; then uploads run live
    replay  load no model; show the outputs that the live Space produced for the
            bundled samples (replay/*.json, written by make_replay.py), so the
            Space can run without a GPU
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import tempfile
import threading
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

_T_START = time.time()
import gradio as gr  # noqa: E402

import ui_render as ui  # noqa: E402

# pipeline/ sits next to app.py on the Space, and one level up in the repo.
for cand in (HERE / "pipeline", HERE.parent / "pipeline"):
    if (cand / "stage4_asr.py").exists():
        sys.path.insert(0, str(cand))
        break

SAMPLES = json.loads((HERE / "samples" / "samples.json").read_text(encoding="utf-8"))
REPLAY_DIR = HERE / "replay"
REPLAYS = {sid: json.loads((REPLAY_DIR / f"{sid}.json").read_text(encoding="utf-8"))
           for sid in SAMPLES if (REPLAY_DIR / f"{sid}.json").exists()}
SAMPLE_NAME = {sid: ui.LANG_NAME.get(SAMPLES[sid]["lang"], SAMPLES[sid]["lang"]) for sid in SAMPLES}
SAMPLE_LABEL = {sid: ui.sample_label(SAMPLES[sid]) for sid in SAMPLES}
# Tamil four-speaker first (a clean result is the best first impression), then by language.
ORDER = sorted(REPLAYS, key=lambda s: (s != "fleurs_ta", SAMPLE_NAME[s],
                                       -SAMPLES[s].get("n_readers", 4)))
SAMPLE_MD5 = {hashlib.md5((HERE / "samples" / m["file"]).read_bytes()).hexdigest(): sid
              for sid, m in SAMPLES.items()}


def sample_path(sid: str) -> str:
    return str(HERE / "samples" / SAMPLES[sid]["file"])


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
        self.gpu_name = torch.cuda.get_device_name(0) if self.device == "cuda" else "CPU"
        print(f"[env ] device={self.device} ({self.gpu_name})", flush=True)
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
        # (stage, start, end) in seconds from the start of the request: the trace
        # that the static page replays at its real speed.
        stages: list[tuple[str, float, float]] = []
        started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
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
            stages.append(("load", 0.0, timing["load"]))

            t = time.time()
            self.diar.pipeline.num_speakers = num_speakers or None
            diar_turns = self.diar(wav_path, "input")
            timing["diarization"] = time.time() - t
            stages.append(("diarization", t - t0, time.time() - t0))

        t = time.time()
        self.ic.forced_block = None if language == "auto" else self.block_of[language]
        try:
            ic = self.ic.transcribe(pcm, duration)
        finally:
            self.ic.forced_block = None
        timing["indicconformer"] = time.time() - t
        stages.append(("asr_indicconformer", t - t0, time.time() - t0))

        # stage4_fallback.py's rule, applied to one clip.
        source, asr, whisper_lang = "indicconformer", ic, None
        if ic["lang"] not in TARGET_LANGS:
            t = time.time()
            asr = self.whisper.transcribe(pcm, duration)
            timing["whisper"] = time.time() - t
            stages.append(("asr_whisper_fallback", t - t0, time.time() - t0))
            source, whisper_lang = "whisper", asr.get("lang")

        t = time.time()
        if diar_turns:
            att = attribute_clip(asr["words"], diar_turns)
        else:  # nothing heard by the diarizer: keep the words, one unknown speaker
            att = {"words": [dict(w, spk="?") for w in asr["words"]], "n_orphan": 0,
                   "n_overlap_words": 0, "n_boundary_words": 0}
        timing["attribution"] = time.time() - t
        stages.append(("attribution", t - t0, time.time() - t0))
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
            "gpu": self.gpu_name,
            "trace": {"started_utc": started_utc,
                      "stages": [{"stage": n, "start": round(a, 3), "end": round(b, 3)}
                                 for n, a, b in stages]},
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
# background model loading
# --------------------------------------------------------------------------

WARMUP_EST = int(os.environ.get("WARMUP_EST", "60"))


class Loader:
    """Loads Pipeline in a thread so the page is served before the GPU is ready."""

    def __init__(self):
        self.pipe, self.error, self.t0 = None, None, time.time()
        self.ready = threading.Event()
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            self.pipe = Pipeline()
        except BaseException as exc:  # noqa: BLE001 -- SystemExit from a backend included
            self.error = f"{type(exc).__name__}: {exc}"
            print(f"[fail] model load: {self.error}", flush=True)
        finally:
            self.load_sec = time.time() - self.t0
            self.ready.set()

    def status(self):
        if not self.ready.is_set():
            left = max(5, WARMUP_EST - int(time.time() - self.t0))
            return ui.status_html("warm", f"GPU models warming up, about {left} s left. "
                                          "Recorded results below work right away.")
        if self.error:
            return ui.status_html("err", "Models failed to load; recorded results still work.")
        return ui.status_html("ready", "Ready: models loaded on the GPU. Pick a sample or upload audio.")


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------

def view(res: dict, origin: str, sid: str | None):
    ref = SAMPLES[sid]["turns"] if sid else None
    table = [[t["speaker"], t["start"], t["end"], t["text"]] for t in res["turns"]]
    return (ui.summary_html(res, origin, SAMPLE_NAME.get(sid) if sid else None),
            ui.timeline_html(res, ref), ui.transcript_html(res), table, res)


THEME = gr.themes.Soft(primary_hue="indigo", secondary_hue="slate", radius_size="md",
                       font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"])
APP_CSS = ui.CSS + """
.gradio-container {max-width: 1180px !important; margin: 0 auto;}
footer {display: none !important;}
#isa-samples .wrap {gap: 6px;}
"""


def build(loader: Loader | None):
    live = loader is not None
    first = ORDER[0] if ORDER else None

    def show_sample(sid):
        if not sid:
            return (gr.update(),) + (gr.update(),) * 5
        return (sample_path(sid), *view(REPLAYS[sid], "recorded", sid))

    with gr.Blocks(title="Indic Speaker ASR", theme=THEME, css=APP_CSS) as demo:
        gr.HTML(ui.hero_html())
        status = gr.HTML(loader.status() if live else ui.status_html(
            "replay", "Replay mode: recorded results from the live GPU version; no model is running."))
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=300):
                pick = gr.Dropdown([(SAMPLE_LABEL[s], s) for s in ORDER], value=first,
                                   label=f"{len(ORDER)} samples - the recorded result shows instantly",
                                   elem_id="isa-samples")
                audio = gr.Audio(value=sample_path(first) if first else None, type="filepath",
                                 label="Audio" + (" (or upload / record your own, max 3 min)" if live else ""),
                                 sources=["upload", "microphone"] if live else None,
                                 interactive=live)
                if live:
                    with gr.Row():
                        language = gr.Dropdown(ui.LANGUAGES, value="auto", label="Language",
                                               scale=3, min_width=160)
                        nspk = gr.Number(value=0, precision=0, minimum=0, maximum=8, scale=2,
                                         min_width=120, label="Speakers (0 = auto)")
                    btn = gr.Button("Re-run live on GPU", variant="primary")
            with gr.Column(scale=6, min_width=320):
                init = view(REPLAYS[first], "recorded", first) if first else ("",) * 3 + ([], {})
                summary = gr.HTML(init[0])
                timeline = gr.HTML(init[1])
                transcript = gr.HTML(init[2])
                gr.HTML(ui.LIMITS_HTML)
        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                gr.HTML(ui.results_html())
            with gr.Column(scale=1, min_width=300):
                gr.HTML(ui.HOW_HTML)
        with gr.Accordion("Turns as a table / raw JSON output", open=False):
            table = gr.Dataframe(value=init[3], headers=["speaker", "start", "end", "text"],
                                 wrap=True)
            raw = gr.JSON(value=init[4])

        outs = [summary, timeline, transcript, table, raw]
        pick.input(show_sample, pick, [audio, *outs], api_name="replay")

        if live:
            def run(audio_path, language, num_speakers, progress=gr.Progress()):
                if not audio_path:
                    raise gr.Error("Upload or record audio, or pick a sample first.")
                if not loader.ready.is_set():
                    progress(0, desc="Waiting for the GPU models to finish loading")
                    loader.ready.wait(timeout=900)
                if loader.error or loader.pipe is None:
                    raise gr.Error("The models failed to load on this machine; see the logs.")
                progress(0.1, desc="Diarizing and transcribing on the GPU")
                res = loader.pipe.run(audio_path, language, int(num_speakers or 0))
                md5 = hashlib.md5(Path(audio_path).read_bytes()).hexdigest()
                return view(res, "live", SAMPLE_MD5.get(md5))

            def own_audio():
                return gr.update(value=None), gr.update(value="Transcribe live on GPU")

            audio.upload(own_audio, None, [pick, btn], api_name=False)
            audio.stop_recording(own_audio, None, [pick, btn], api_name=False)
            pick.input(lambda s: gr.update(value="Re-run live on GPU"), pick, btn, api_name=False)
            btn.click(run, [audio, language, nspk], outs, api_name="transcribe")

            timer = gr.Timer(2.0, active=not loader.ready.is_set())

            def tick():
                return loader.status(), gr.Timer(active=not loader.ready.is_set())

            timer.tick(tick, None, [status, timer], show_progress="hidden", api_name=False)
            demo.load(tick, None, [status, timer], show_progress="hidden", api_name=False)
    return demo


if __name__ == "__main__":
    print(f"[boot] imports done in {time.time() - _T_START:.1f} s", flush=True)
    loader = Loader() if DEMO_MODE != "replay" else None
    app = build(loader)
    print(f"[boot] UI built at {time.time() - _T_START:.1f} s", flush=True)
    app.queue(default_concurrency_limit=1, max_size=16).launch(
        allowed_paths=[str(HERE / "samples")], ssr_mode=False)
