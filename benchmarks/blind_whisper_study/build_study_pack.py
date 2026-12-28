"""Build a loudness-matched (-23 LUFS), server-side-keyed blind listening study pack.

Selects 4 blinded arms per item (`tag_only`, `upstream_L9`, `student_L9`, `student_L8`)
across the 48 held-out items (`8 voices x 6 neutral sentences`) using the chosen best
operating dose for each steered arm (or auto-picked from Pareto scores). Also optionally
includes `plain_neutral` catch/anchor trials on a subset of items.

CRITICAL BLINDING GUARANTEES:
  - Copies audio into `pack/audio/clip_<randhex>.wav` (random 12-hex IDs, NO arm names).
  - Writes `pack/trials.json` (served to browsers — ZERO arm labels, ZERO doses).
  - Writes `pack/answer_key.json` (STRICTLY server-side — never served to browsers).
  - Loudness-matches every clip to `-23.0 LUFS` so listeners judge real whisper quality,
    not volume drop!

Usage:
    uv run python benchmarks/blind_whisper_study/build_study_pack.py \
        --study-manifest data/voice_lab/eval_v1_runs/whisper_steering_study/manifest.json \
        --arms tag_only upstream_L9_d145 student_L9_d100 student_L8_d100 \
        --out-dir data/voice_lab/blind_whisper_study_pack
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import shutil
import sys
from typing import Any

import numpy as np
import soundfile as sf

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "benchmarks"))

from eval_v1_metrics import normalize_lufs  # noqa: E402


def _stable_clip_id(rng: random.Random, used: set[str]) -> str:
    while True:
        cid = f"clip_{rng.getrandbits(48):012x}"
        if cid not in used:
            used.add(cid)
            return cid


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-manifest", type=pathlib.Path, required=True)
    p.add_argument(
        "--arms",
        nargs="+",
        required=True,
        help="Exactly 4 study arms (e.g. tag_only upstream_L9_d145 student_L9_d100 student_L8_d100)",
    )
    p.add_argument("--catch-arm", default="plain_neutral", help="Optional anchor/catch arm included on 8 items")
    p.add_argument("--target-lufs", type=float, default=-23.0)
    p.add_argument("--seed", type=int, default=20261228)
    p.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = p.parse_args()

    if len(args.arms) != 4:
        raise ValueError(f"Expected exactly 4 arms for A/B/C/D trials, got {len(args.arms)}: {args.arms}")

    manifest = json.loads(args.study_manifest.read_text(encoding="utf-8"))
    by_item_arm: dict[tuple[str, str], dict[str, Any]] = {}
    items_meta: dict[str, dict[str, Any]] = {}
    for e in manifest["entries"]:
        by_item_arm[(e["item_id"], e["arm"])] = e
        if e["item_id"] not in items_meta:
            items_meta[e["item_id"]] = {
                "item_id": e["item_id"],
                "speaker_id": e["speaker_id"],
                "gender": e["gender"],
                "sentence_id": e["sentence_id"],
                "plain_text": e["plain_text"],
                "ref_wav": e["ref_wav"],
            }

    out_dir = args.out_dir
    audio_dir = out_dir / "audio"
    ref_dir = out_dir / "refs"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    audio_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    used_ids: set[str] = set()

    # Copy anonymized speaker references
    spk_ref_file: dict[str, str] = {}
    for spk in sorted({m["speaker_id"] for m in items_meta.values()}):
        src_rel = next(m["ref_wav"] for m in items_meta.values() if m["speaker_id"] == spk)
        src_p = ROOT_DIR / src_rel
        ref_id = f"ref_{hashlib.sha256((spk + str(args.seed)).encode()).hexdigest()[:10]}.wav"
        wav, sr = sf.read(src_p, dtype="float32")
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        wav_norm = normalize_lufs(wav, int(sr), target_lufs=args.target_lufs)
        sf.write(ref_dir / ref_id, np.clip(wav_norm, -1.0, 1.0), int(sr), subtype="PCM_16")
        spk_ref_file[spk] = f"refs/{ref_id}"

    # Build 48 main trials + 8 catch trials (replacing 1 arm? No — dedicated 8 catch items using plain_neutral vs 3 arms so every listener sees at least 2!)
    item_ids = sorted(items_meta.keys())
    catch_items = set()
    if args.catch_arm:
        # Pick 1 item per speaker (8 total) for an extra plain_neutral vs steered catch trial?
        # Even cleaner: add 8 dedicated catch trials (plain_neutral + 3 arms) tagged ONLY server-side as catch=True
        for spk in sorted({m["speaker_id"] for m in items_meta.values()}):
            cands = [iid for iid in item_ids if items_meta[iid]["speaker_id"] == spk]
            catch_items.add(rng.choice(cands))

    client_trials: list[dict[str, Any]] = []
    answer_key: dict[str, Any] = {
        "schema": "voiceai.blind_whisper_answer_key/1",
        "seed": args.seed,
        "arms": list(args.arms),
        "catch_arm": args.catch_arm,
        "target_lufs": args.target_lufs,
        "clips": {},
        "trials": {},
    }

    def _export_clip(row: dict[str, Any], trial_id: str, slot_label: str) -> str:
        cid = _stable_clip_id(rng, used_ids)
        src_p = ROOT_DIR / row["wav"]
        if not src_p.is_file():
            raise FileNotFoundError(f"Missing WAV for {row['item_id']} / {row['arm']}: {src_p}")
        wav, sr = sf.read(src_p, dtype="float32")
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        wav_norm = normalize_lufs(wav, int(sr), target_lufs=args.target_lufs)
        dst = audio_dir / f"{cid}.wav"
        sf.write(dst, np.clip(wav_norm, -1.0, 1.0), int(sr), subtype="PCM_16")
        answer_key["clips"][cid] = {
            "trial_id": trial_id,
            "slot": slot_label,
            "item_id": row["item_id"],
            "speaker_id": row["speaker_id"],
            "gender": row["gender"],
            "sentence_id": row["sentence_id"],
            "arm": row["arm"],
            "group": row["group"],
            "dose": row["dose"],
            "source_index": row["source_index"],
            "perturbation_l2_norm": row["perturbation_l2_norm"],
        }
        return cid

    # Main 48 trials (all 4 study arms)
    for iid in item_ids:
        meta = items_meta[iid]
        trial_id = f"t_{hashlib.sha256(('main:' + iid + str(args.seed)).encode()).hexdigest()[:10]}"
        arm_order = list(args.arms)
        rng.shuffle(arm_order)
        clips_public = []
        for idx, arm_name in enumerate(arm_order):
            row = by_item_arm[(iid, arm_name)]
            cid = _export_clip(row, trial_id, chr(ord("A") + idx))
            clips_public.append({"clip_id": cid, "url": f"audio/{cid}.wav"})
        client_trials.append({
            "trial_id": trial_id,
            "text": meta["plain_text"],
            "ref_url": spk_ref_file[meta["speaker_id"]],
            "clips": clips_public,
        })
        answer_key["trials"][trial_id] = {
            "kind": "main",
            "item_id": iid,
            "speaker_id": meta["speaker_id"],
            "gender": meta["gender"],
            "sentence_id": meta["sentence_id"],
        }

    # Optional 8 catch trials (includes plain_neutral + 3 other arms, so listeners can spot unwhispered speech)
    if args.catch_arm:
        for iid in sorted(catch_items):
            if (iid, args.catch_arm) not in by_item_arm:
                continue
            meta = items_meta[iid]
            trial_id = f"t_{hashlib.sha256(('catch:' + iid + str(args.seed)).encode()).hexdigest()[:10]}"
            others = rng.sample(list(args.arms), 3)
            arm_order = [args.catch_arm] + others
            rng.shuffle(arm_order)
            clips_public = []
            for idx, arm_name in enumerate(arm_order):
                row = by_item_arm[(iid, arm_name)]
                cid = _export_clip(row, trial_id, chr(ord("A") + idx))
                clips_public.append({"clip_id": cid, "url": f"audio/{cid}.wav"})
            client_trials.append({
                "trial_id": trial_id,
                "text": meta["plain_text"],
                "ref_url": spk_ref_file[meta["speaker_id"]],
                "clips": clips_public,
            })
            answer_key["trials"][trial_id] = {
                "kind": "catch",
                "item_id": iid,
                "speaker_id": meta["speaker_id"],
                "gender": meta["gender"],
                "sentence_id": meta["sentence_id"],
            }

    public_pack = {
        "schema": "voiceai.blind_whisper_public_pack/1",
        "title": "Blinded Whisper Delivery Listening Study",
        "target_lufs": args.target_lufs,
        "n_trials_total": len(client_trials),
        "trials_per_listener": 24,
        "trials": client_trials,
    }
    (out_dir / "trials.json").write_text(json.dumps(public_pack, indent=2) + "\n", encoding="utf-8")
    (out_dir / "answer_key.json").write_text(json.dumps(answer_key, indent=2) + "\n", encoding="utf-8")
    print(
        f"[build_study_pack] DONE: {len(client_trials)} trials ({len(answer_key['clips'])} clips, "
        f"loudness={args.target_lufs} LUFS) -> {out_dir}"
    )


if __name__ == "__main__":
    main()
