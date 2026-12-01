---
title: Indic Speaker-Attributed ASR
emoji: 🗣️
colorFrom: indigo
colorTo: green
sdk: static
pinned: false
short_description: Who said what in multi-speaker Indic audio
app_file: index.html
---

# Indic speaker-attributed ASR

Demo of [CyberRik/indic-speaker-asr](https://github.com/CyberRik/indic-speaker-asr):
pyannote 3.1 diarization + AI4Bharat IndicConformer-600M (language-locked CTC decode)
with a language-ID fallback to Whisper large-v3, and word-to-speaker attribution by
maximum overlap. The model code is the repository's `pipeline/` stages, imported as is.

## Modes

| `DEMO_MODE` | Hardware | What it does |
|---|---|---|
| `live` (default) | GPU (t4-small) | loads the three models, transcribes uploads (first 3 min) |
| `replay` | cpu-basic (free) | loads no model; shows the outputs the live Space produced for the samples (`replay/*.json`) |

Live mode needs a `HF_TOKEN` secret whose account has accepted the terms of
`pyannote/speaker-diarization-3.1`, `pyannote/segmentation-3.0` and
`ai4bharat/indic-conformer-600m-multilingual`.

## Samples

`samples/*.flac` are built from [Google FLEURS](https://huggingface.co/datasets/google/fleurs)
(CC BY 4.0): four read sentences by four different readers (alternating male/female)
joined with 0.5 s of silence, one clip each for Hindi, Bengali, Tamil, Telugu, Marathi
and Gujarati. `samples/samples.json` lists the source FLEURS file of each turn and its
exact start/end in the clip. Peak-normalised; otherwise unmodified.
