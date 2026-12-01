"""Record the live Space's outputs on the bundled samples, for DEMO_MODE=replay.

    python space/make_replay.py            # Space must be running in live mode

Each replay/<sample>.json is the raw JSON output of the /transcribe endpoint,
saved verbatim, so replay mode shows exactly what the deployed models returned.
"""
import json
import os
from pathlib import Path

from gradio_client import Client, handle_file

REPO = "Rik0411/indic-speaker-asr"
HERE = Path(__file__).resolve().parent
samples = json.loads((HERE / "samples" / "samples.json").read_text(encoding="utf-8"))
client = Client(REPO, token=os.environ.get("HF_TOKEN"))
out = HERE / "replay"
out.mkdir(exist_ok=True)
for sid, meta in samples.items():
    _html, _table, _info, raw = client.predict(
        handle_file(str(HERE / "samples" / meta["file"])), "auto", 0, api_name="/transcribe")
    raw["sample"] = sid
    (out / f"{sid}.json").write_text(json.dumps(raw, ensure_ascii=False, indent=1) + "\n",
                                     encoding="utf-8")
    print(sid, raw["asr_source"], raw["indicconformer_lang"], raw["n_speakers"], "speakers",
          len(raw["turns"]), "turns", raw["timing_sec"].get("total"), "s")
