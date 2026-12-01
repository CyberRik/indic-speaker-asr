---
title: Indic Speaker-Attributed ASR
emoji: 🗣️
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 5.49.1
python_version: "3.11"
app_file: app.py
pinned: false
short_description: Who said what in multi-speaker Indic audio
suggested_hardware: t4-small
preload_from_hub:
  - pyannote/wespeaker-voxceleb-resnet34-LM
  - Systran/faster-whisper-large-v3
---

# Indic speaker-attributed ASR

Demo of [CyberRik/indic-speaker-asr](https://github.com/CyberRik/indic-speaker-asr):
pyannote 3.1 diarization + AI4Bharat IndicConformer-600M (language-locked CTC decode)
with a language-ID fallback to Whisper large-v3, and word-to-speaker attribution by
maximum overlap. The model code is the repository's `pipeline/` stages, imported as is.

## Modes

| `DEMO_MODE` | Hardware | What it does |
|---|---|---|
| `live` (default) | GPU (t4-small) | page comes up at once with a recorded result; the models load in a background thread (the public Whisper and WeSpeaker weights are baked into the image by `preload_from_hub`; the gated pyannote and IndicConformer repos cannot be preloaded and download at start-up), then uploads run live (first 3 min) |
| `replay` | cpu-basic | loads no model; shows the outputs the live Space produced for the samples (`replay/*.json`) |
| static page | none (free) | `build_static.py` builds one HTML page with the same layout that replays each recorded run (`replay/*.trace.json`) at its recorded speed, clearly labelled as a replay |

`python space/deploy.py --mode live|replay|static` switches the Space (it sets `DEMO_MODE`
and the hardware: t4-small with a 15-minute sleep, or cpu-basic). A Gradio Space on
cpu-basic needs a PRO plan; without one, `--mode static` is the free option.
`replay/*.json` (outputs) and `replay/*.trace.json` (outputs plus when each stage started and
ended on the GPU) were recorded from the live Space by `make_replay.py`.

Live mode needs a `HF_TOKEN` secret whose account has accepted the terms of
`pyannote/speaker-diarization-3.1`, `pyannote/segmentation-3.0` and
`ai4bharat/indic-conformer-600m-multilingual`.

## Samples

25 clips in `samples/*.flac`, built by `make_samples.py` from
[Google FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0) in all ten
served language codes (Hindi, Marathi, Bengali, Gujarati, Kannada, Malayalam, Odia,
Punjabi, Tamil, Telugu). Each joins read sentences from different FLEURS recordings with
0.5 s of silence: four readers (ABCD), three readers (ABC), or two readers where the first
one's sentence is cut at a pause and the second speaks in between (ABA), so a voice returns.
`samples/samples.json` lists the source FLEURS file of every turn and its exact start/end.
Peak-normalised; otherwise unmodified. FLEURS has no speaker IDs, so two same-gender readers
in one clip are different recordings but could rarely be the same person.
