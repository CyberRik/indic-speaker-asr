"""Build the demo's sample clips from Google FLEURS (CC BY 4.0).

    python space/make_samples.py          # writes space/samples/*.flac + samples.json

Each clip joins read sentences from different FLEURS recordings with 0.5 s of
silence, so where each reader speaks is known exactly (samples.json "turns").
Patterns, one letter per reader (genders alternate so readers are distinct):

    ABCD   four readers, one sentence each
    ABC    three readers
    ABA    two readers; A's sentence is cut at its quietest point near the middle
           and B speaks in between, so the same voice returns

FLEURS has no speaker IDs, so two same-gender readers in one clip are different
recordings but could in rare cases be the same person. Existing clips are kept.
"""
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

OUT = Path(__file__).resolve().parent / "samples"
BASE = "https://huggingface.co/datasets/google/fleurs/resolve/main/data"
SR, GAP = 16000, 0.5

# Split per language: the first one that has both genders in useful numbers.
SPLIT = {"bn": "train", "ml": "train", "or": "train", "pa": "train"}
CFG = {"hi": "hi_in", "mr": "mr_in", "bn": "bn_in", "gu": "gu_in", "kn": "kn_in",
       "ml": "ml_in", "or": "or_in", "pa": "pa_in", "ta": "ta_in", "te": "te_in"}

# (clip id, language, pattern)
CLIPS = [(f"fleurs_{lg}", lg, "ABCD") for lg in CFG]
CLIPS += [(f"fleurs_{lg}_2spk", lg, "ABA") for lg in CFG]
CLIPS += [(f"fleurs_{lg}_3spk", lg, "ABC") for lg in ("hi", "bn", "ta", "kn", "pa")]

GENDER = {"A": "male", "B": "female", "C": "male", "D": "female"}
SPLIT_FLIP = {"A": "female", "B": "male"}  # ABA: a female voice that returns


def slots_for(pattern):
    """One slot per distinct reader: (letter, gender, min_sec, max_sec)."""
    out = []
    for ch in dict.fromkeys(pattern):
        if pattern == "ABA":
            g = SPLIT_FLIP[ch]
            lo, hi = (9.0, 15.0) if ch == "A" else (4.0, 11.0)
        else:
            g, lo, hi = GENDER[ch], 4.0, 11.0
        out.append((ch, g, lo, hi))
    return out


def quiet_cut(pcm):
    """Sample index of the quietest 200 ms window between 35% and 65% of the clip."""
    win = int(0.2 * SR)
    lo, hi = int(0.35 * len(pcm)), int(0.65 * len(pcm)) - win
    hop = int(0.02 * SR)
    best, best_e = (lo + hi) // 2, None
    for s in range(lo, max(lo + 1, hi), hop):
        e = float(np.mean(pcm[s:s + win] ** 2))
        if best_e is None or e < best_e:
            best, best_e = s + win // 2, e
    return best


def build_language(lg, clips, meta_all):
    split = SPLIT.get(lg, "test")
    rows = {}
    for line in requests.get(f"{BASE}/{CFG[lg]}/{split}.tsv", timeout=60).text.splitlines():
        p = line.split("\t")
        if len(p) >= 7:
            rows[p[1]] = dict(sent_id=p[0], n=int(p[5]), gender=p[6].strip().lower())

    need = [(cid, ch, g, lo, hi) for cid, pat in clips for ch, g, lo, hi in slots_for(pat)]
    got, used = {}, set()
    r = requests.get(f"{BASE}/{CFG[lg]}/audio/{split}.tar.gz", stream=True, timeout=60)
    r.raw.decode_content = True
    with tarfile.open(fileobj=r.raw, mode="r|gz") as tf:
        for m in tf:
            name = m.name.rsplit("/", 1)[-1]
            row = rows.get(name)
            if not row or row["sent_id"] in used:
                continue
            dur = row["n"] / SR
            for cid, ch, g, lo, hi in need:
                if (cid, ch) not in got and row["gender"] == g and lo <= dur <= hi:
                    pcm, sr = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype="float32")
                    assert sr == SR and pcm.ndim == 1
                    got[(cid, ch)] = (name, row, pcm)
                    used.add(row["sent_id"])
                    break
            if len(got) == len(need):
                break
    r.close()

    for cid, pat in clips:
        parts = []  # (letter, pcm, source file, row, piece)
        if pat == "ABA":
            name, row, pcm = got[(cid, "A")]
            cut = quiet_cut(pcm)
            b = got[(cid, "B")]
            parts = [("A", pcm[:cut], name, row, "first part"), ("B", b[2], b[0], b[1], None),
                     ("A", pcm[cut:], name, row, "second part")]
        else:
            for ch in pat:
                name, row, pcm = got[(cid, ch)]
                parts.append((ch, pcm, name, row, None))
        gap = np.zeros(int(GAP * SR), dtype="float32")
        audio, turns, t = [], [], 0.0
        for i, (ch, pcm, name, row, piece) in enumerate(parts):
            if i:
                audio.append(gap)
                t += GAP
            turn = {"start": round(t, 3), "end": round(t + len(pcm) / SR, 3),
                    "reader": f"R{'ABCD'.index(ch) + 1}", "gender": row["gender"],
                    "fleurs_file": name, "fleurs_sentence_id": row["sent_id"]}
            if piece:
                turn["piece"] = piece
            turns.append(turn)
            audio.append(pcm)
            t += len(pcm) / SR
        x = np.concatenate(audio)
        x = 0.9 * x / max(1e-6, float(np.abs(x).max()))
        sf.write(OUT / f"{cid}.flac", x, SR, format="FLAC")
        meta_all[cid] = {"file": f"{cid}.flac", "lang": lg, "fleurs_config": CFG[lg],
                         "split": split, "pattern": pat, "n_readers": len(set(pat)),
                         "duration": round(len(x) / SR, 2), "turns": turns}
        print(f"{cid}: {pat} {len(x) / SR:.1f} s", flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    path = OUT / "samples.json"
    meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for m in meta.values():  # clips made before patterns existed are all ABCD
        m.setdefault("pattern", "ABCD")
        m.setdefault("n_readers", 4)
    todo = [(c, lg, p) for c, lg, p in CLIPS if c not in meta or not (OUT / f"{c}.flac").exists()]
    only = set(sys.argv[1:])
    for lg in CFG:
        clips = [(c, p) for c, l2, p in todo if l2 == lg]
        if clips and (not only or lg in only):
            build_language(lg, clips, meta)
            path.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    path.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(meta)} samples")


if __name__ == "__main__":
    main()
