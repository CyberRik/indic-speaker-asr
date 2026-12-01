"""Record the live Space's real runs on the bundled samples.

    python space/make_replay.py            # Space must be running in live mode
    python space/make_replay.py fleurs_ta  # only these samples

For every sample, one request to the /transcribe endpoint of the deployed Space:

    replay/<sample>.json        the raw JSON output, verbatim (used by the Gradio app)
    replay/<sample>.trace.json  the same output plus its timed trace: when each
                                stage (load, diarization, ASR, fallback, attribution)
                                started and ended on the GPU, measured inside the
                                Space, and the client-side round trip. The static
                                page replays runs at this recorded speed.

Nothing here is hand-written: both files come from the live models.
"""
import json
import os
import sys
import time
from pathlib import Path

from gradio_client import Client, handle_file

REPO = "Rik0411/indic-speaker-asr"
HERE = Path(__file__).resolve().parent
samples = json.loads((HERE / "samples" / "samples.json").read_text(encoding="utf-8"))
only = set(sys.argv[1:])
client = Client(REPO, token=os.environ.get("HF_TOKEN"), verbose=False)
out = HERE / "replay"
out.mkdir(exist_ok=True)
for sid, meta in samples.items():
    if only and sid not in only:
        continue
    t0 = time.time()
    *_ui, raw = client.predict(
        handle_file(str(HERE / "samples" / meta["file"])), "auto", 0, api_name="/transcribe")
    round_trip = time.time() - t0
    raw["sample"] = sid
    (out / f"{sid}.json").write_text(json.dumps(raw, ensure_ascii=False, indent=1) + "\n",
                                     encoding="utf-8")
    trace = {
        "sample": sid,
        "space": REPO,
        "recorded_utc": raw["trace"]["started_utc"],
        "hardware": raw.get("gpu"),
        "request": raw["settings"],
        "client_round_trip_sec": round(round_trip, 2),
        "stages": raw["trace"]["stages"],
        "granularity": "stage: each stage's output is available when that stage ends",
        "output": raw,
    }
    (out / f"{sid}.trace.json").write_text(json.dumps(trace, ensure_ascii=False, indent=1) + "\n",
                                           encoding="utf-8")
    print(f"{sid}: {raw['asr_source']} lang={raw['indicconformer_lang']} "
          f"{raw['n_speakers']} spk, {len(raw['turns'])} turns, "
          f"{raw['timing_sec'].get('total')} s on {raw.get('gpu')}", flush=True)
