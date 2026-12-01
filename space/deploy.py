"""Push space/ (plus the pipeline stages it imports) to the Hugging Face Space.

    python space/deploy.py                       # code only
    python space/deploy.py --setup               # also create the Space, secret, hardware
    python space/deploy.py --mode replay         # switch to replay on free CPU
    python space/deploy.py --mode live           # back to live on a T4 (sleeps after 15 min)
    python space/deploy.py --mode static         # free: static replay page (build_static.py)

Gradio on cpu-basic needs a PRO plan on the Space owner's account. Without PRO,
use --mode static: the same recorded outputs as a Static Space, which is free.

Needs HF_TOKEN in the environment (an account with access to the gated models).
"""
import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

REPO = "Rik0411/indic-speaker-asr"
HERE = Path(__file__).resolve().parent
STAGES = ["stage3_diarize.py", "stage4_asr.py", "stage4_attribute.py", "stage4_fallback.py"]
HARDWARE = {"live": "t4-small", "replay": "cpu-basic", "static": "cpu-basic"}
SLEEP_SEC = 900

ap = argparse.ArgumentParser()
ap.add_argument("--setup", action="store_true")
ap.add_argument("--mode", choices=sorted(HARDWARE))
ap.add_argument("--no-upload", action="store_true")
ap.add_argument("--repo", default=REPO, help="Space to publish to (default: %(default)s)")
args = ap.parse_args()
REPO = args.repo

token = os.environ["HF_TOKEN"]
api = HfApi(token=token)

if args.setup:
    # Gradio Spaces on free cpu-basic need a PRO plan, so create straight onto the GPU.
    if not api.repo_exists(REPO, repo_type="space"):
        api.create_repo(REPO, repo_type="space", space_sdk="gradio", private=False,
                        space_hardware=HARDWARE["live"], space_sleep_time=SLEEP_SEC)
    api.add_space_secret(REPO, "HF_TOKEN", token)
    api.add_space_variable(REPO, "DEMO_MODE", args.mode or "live")

if args.mode == "static":
    static = HERE / "static"
    for name in ("index.html", "README.md"):
        api.upload_file(path_or_fileobj=str(static / name), path_in_repo=name, repo_id=REPO,
                        repo_type="space", commit_message=f"Static replay: {name}")
    api.upload_folder(repo_id=REPO, repo_type="space", folder_path=str(HERE / "samples"),
                      path_in_repo="samples", commit_message="Static replay: samples")
    try:
        api.request_space_hardware(REPO, "cpu-basic")
    except Exception as exc:  # a static Space needs no hardware; report and carry on
        print(f"[note] hardware request: {type(exc).__name__}: {str(exc)[:200]}")
elif not args.no_upload:
    api.upload_folder(repo_id=REPO, repo_type="space", folder_path=str(HERE),
                      ignore_patterns=["deploy.py", "make_replay.py", "build_static.py", "static/*",
                                       "__pycache__/*"],
                      commit_message="Update Space from CyberRik/indic-speaker-asr space/")
    for name in STAGES:
        api.upload_file(path_or_fileobj=str(HERE.parent / "pipeline" / name),
                        path_in_repo=f"pipeline/{name}", repo_id=REPO, repo_type="space",
                        commit_message=f"Sync pipeline/{name}")

if args.mode:
    api.add_space_variable(REPO, "DEMO_MODE", args.mode)
if (args.mode or args.setup) and args.mode != "static":
    mode = args.mode or "live"
    hw = HARDWARE[mode]
    if hw == "cpu-basic":
        api.request_space_hardware(REPO, hw)
    else:
        api.request_space_hardware(REPO, hw, sleep_time=SLEEP_SEC)
        api.set_space_sleep_time(REPO, SLEEP_SEC)

rt = api.get_space_runtime(REPO)
print(f"{REPO}: stage={rt.stage} hardware={rt.hardware} requested={rt.requested_hardware} "
      f"sleep_time={rt.sleep_time}")
