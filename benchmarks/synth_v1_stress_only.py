"""Fast local synthesis-only pass for V1 OOD/long-form/ITN stress suite + teacher WAV prep.

Zero CPU ASR loaded! Synthesizes WAVs via zonos3-lean.exe (~3-4 min total) and writes
`data/voice_lab/eval_v1_runs/v1_stress/manifest.json` + teacher raw/norm WAVs so all heavy
scoring (Whisper large-v3-turbo CUDA fp16, WeSpeaker, -23 LUFS prosody, UTMOSv2) runs on
Modal L4 GPU in ~2 minutes.

Usage:
    uv run python benchmarks/synth_v1_stress_only.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Any

import numpy as np
import soundfile as sf

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT_DIR / "benchmarks"
RUNS_DIR = ROOT_DIR / "data" / "voice_lab" / "eval_v1_runs"
V1_EVAL_DIR = ROOT_DIR / "data" / "voice_lab" / "distill_runs" / "v1_eval"

sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from bench_eval_v1 import Zonos3LeanAdapter  # noqa: E402
from eval_v1_metrics import MectVerifier, normalize_lufs  # noqa: E402
from eval_v1_spec import load_eval_v1  # noqa: E402
from score_v1_suite import (  # noqa: E402
    ITN_STRESS_PROMPTS,
    LONG_FORM_PROMPTS,
    MODELS_MAP,
    _emb_to_npy_b64,
    _select_unseen_50,
    _synth_custom_request,
)


def prep_teacher_wavs() -> int:
    out_dir = RUNS_DIR / "v1_teacher_61b_ceiling"
    raw_dir = out_dir / "raw"
    norm_dir = out_dir / "norm"
    raw_dir.mkdir(parents=True, exist_ok=True)
    norm_dir.mkdir(parents=True, exist_ok=True)

    t_dir = V1_EVAL_DIR / "teacher_eval_v1"
    t_rows = {
        r["prompt_id"]: r
        for r in (json.loads(l) for l in (t_dir / "manifest_raw.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    eval_rows = load_eval_v1()
    written = 0
    for row in eval_rows:
        raw_wav = raw_dir / f"{row['id']}.wav"
        norm_wav = norm_dir / f"{row['id']}.wav"
        if raw_wav.is_file() and norm_wav.is_file():
            written += 1
            continue
        tr = t_rows.get(row["id"])
        audio_path = (t_dir / tr["audio"]) if tr and tr.get("audio") else None
        if audio_path is None or not audio_path.is_file():
            continue
        audio, sr = sf.read(audio_path, dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        sf.write(raw_wav, np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16")
        sf.write(norm_wav, normalize_lufs(audio, sr, target_lufs=-23.0), sr, subtype="PCM_16")
        written += 1
    print(f"[teacher-prep] ready {written}/{len(eval_rows)} raw+norm WAV pairs in {out_dir}", flush=True)
    return written


def main() -> None:
    t0 = time.monotonic()
    prep_teacher_wavs()

    u_rows, u_anchors = _select_unseen_50()
    print(f"[stress-synth] computing MECT embeddings for {len(u_anchors)} unseen anchors...", flush=True)
    mect = MectVerifier()
    u_mect_b64 = {spk: _emb_to_npy_b64(mect.embed_file(apath)) for spk, apath in u_anchors.items()}

    stress_root = RUNS_DIR / "v1_stress"
    stress_root.mkdir(parents=True, exist_ok=True)
    manifest_entries: list[dict[str, Any]] = []

    # Include teacher_61b unseen_50 entries directly (FLAC paths copied/referenced by bundle packer)
    u_dir = V1_EVAL_DIR / "unseen_synth_150"
    for r in u_rows:
        ap = u_dir / r["audio"]
        info = sf.info(ap) if ap.is_file() else None
        manifest_entries.append({
            "engine": "teacher_61b",
            "group": "unseen_50",
            "id": r["prompt_id"],
            "voice": r["voice"],
            "bucket": r["bucket"],
            "text": r["text"],
            "plain_text": r["plain_text"],
            "tags": list(r.get("tags") or []),
            "target_literal_words": list(r.get("target_literal_words") or []),
            "expect_digits": [],
            "audio_path": str(ap.relative_to(ROOT_DIR)).replace("\\", "/"),
            "audio_s": round(info.duration, 3) if info else 0.0,
            "hit_cap": False,
            "empty": not ap.is_file(),
            "error": None if ap.is_file() else "missing_teacher_flac",
        })

    for label, gguf in MODELS_MAP.items():
        text_mode = "plain" if label == "stock" else "inline"
        mdir = stress_root / label
        mdir.mkdir(parents=True, exist_ok=True)
        print(f"[stress-synth] starting {label} (text_mode={text_mode}, silence_prefill=3, temp=0.25)...", flush=True)
        t_eng = time.monotonic()
        adapter = Zonos3LeanAdapter(
            gpu_decoder=True,
            compressor="relaxed",
            temperature=0.25,
            silence_prefill_frames=3,
            use_steer=False,
            backbone_gguf=gguf,
            text_mode=text_mode,
        )
        try:
            adapter.start()
            # 1) Unseen 50
            for idx, r in enumerate(u_rows, 1):
                txt = r["text"] if text_mode == "inline" else r["plain_text"]
                mt = max(45, min(450, int(18 + max(len(txt), 12) * 2.1)))
                audio, sr, _, hit_cap, err = _synth_custom_request(
                    adapter, text=txt, seed=int(r.get("seed", 20261226)), max_tokens=mt,
                    speaker_embedding_b64=u_mect_b64[r["voice"]],
                    speaker_embedding_name=f"{r['voice']}.npy",
                )
                wav_p = mdir / f"u_{r['prompt_id']}.wav"
                audio_s = round(audio.size / sr, 3) if sr and audio.size else 0.0
                empty = bool(err or audio.size == 0 or float(np.max(np.abs(audio))) < 0.001)
                if not empty:
                    sf.write(wav_p, np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16")
                manifest_entries.append({
                    "engine": label, "group": "unseen_50", "id": r["prompt_id"],
                    "voice": r["voice"], "bucket": r["bucket"], "text": r["text"],
                    "plain_text": r["plain_text"], "tags": list(r.get("tags") or []),
                    "target_literal_words": list(r.get("target_literal_words") or []),
                    "expect_digits": [],
                    "audio_path": str(wav_p.relative_to(ROOT_DIR)).replace("\\", "/") if not empty else "",
                    "audio_s": audio_s, "hit_cap": hit_cap, "empty": empty, "error": err,
                })
                if idx % 25 == 0:
                    print(f"  [{label}] unseen_50 {idx}/{len(u_rows)}", flush=True)

            # 2) Long-form 20
            for i, p in enumerate(LONG_FORM_PROMPTS):
                txt = p["text"] if text_mode == "inline" else p["plain_text"]
                sid = adapter._speakers[p["voice"]]
                audio, sr, _, hit_cap, err = _synth_custom_request(
                    adapter, text=txt, seed=20261300 + i, max_tokens=450, speaker_id=sid,
                )
                wav_p = mdir / f"{p['id']}.wav"
                audio_s = round(audio.size / sr, 3) if sr and audio.size else 0.0
                empty = bool(err or audio.size == 0 or float(np.max(np.abs(audio))) < 0.001)
                if not empty:
                    sf.write(wav_p, np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16")
                manifest_entries.append({
                    "engine": label, "group": "long_form_20", "id": p["id"],
                    "voice": p["voice"], "bucket": p["kind"], "text": p["text"],
                    "plain_text": p["plain_text"], "tags": list(p["tags"]),
                    "target_literal_words": [], "expect_digits": [],
                    "audio_path": str(wav_p.relative_to(ROOT_DIR)).replace("\\", "/") if not empty else "",
                    "audio_s": audio_s, "hit_cap": hit_cap, "empty": empty, "error": err,
                })
            print(f"  [{label}] long_form_20 done", flush=True)

            # 3) Raw-LLM ITN 20
            for i, p in enumerate(ITN_STRESS_PROMPTS):
                sid = adapter._speakers[p["voice"]]
                audio, sr, _, hit_cap, err = _synth_custom_request(
                    adapter, text=p["text"], seed=20261400 + i, max_tokens=220, speaker_id=sid,
                )
                wav_p = mdir / f"{p['id']}.wav"
                audio_s = round(audio.size / sr, 3) if sr and audio.size else 0.0
                empty = bool(err or audio.size == 0 or float(np.max(np.abs(audio))) < 0.001)
                if not empty:
                    sf.write(wav_p, np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16")
                manifest_entries.append({
                    "engine": label, "group": "itn_20", "id": p["id"],
                    "voice": p["voice"], "bucket": "itn", "text": p["text"],
                    "plain_text": p["text"], "tags": [], "target_literal_words": [],
                    "expect_digits": list(p["expect_digits"]),
                    "audio_path": str(wav_p.relative_to(ROOT_DIR)).replace("\\", "/") if not empty else "",
                    "audio_s": audio_s, "hit_cap": hit_cap, "empty": empty, "error": err,
                })
            print(f"  [{label}] itn_20 done in {time.monotonic() - t_eng:.1f}s", flush=True)
        finally:
            adapter.close()

    mpath = stress_root / "manifest.json"
    mpath.write_text(json.dumps({"schema": "voiceai.v1_stress_manifest/1", "entries": manifest_entries}, indent=2) + "\n", encoding="utf-8")
    n_err = sum(bool(e["error"]) for e in manifest_entries)
    n_emp = sum(bool(e["empty"]) for e in manifest_entries)
    print(f"[stress-synth] ALL DONE {len(manifest_entries)} entries (empty={n_emp}, err={n_err}) in {time.monotonic() - t0:.1f}s -> {mpath}", flush=True)


if __name__ == "__main__":
    main()
