"""Download 20 distinct real human speakers (CC-BY-4.0) from openslr/librispeech_asr test.clean.

Saves lossless PCM16 WAVs (`5.0 <= dur <= 10.0 s`) to:
  data/voice_lab/distill_runs/v1_eval/real_human_20/refs/{speaker_id}.wav
and metadata to:
  data/voice_lab/distill_runs/v1_eval/real_human_20/manifest.json

Usage:
    uv run python benchmarks/prepare_real_human_eval.py
"""
from __future__ import annotations

import io
import json
import pathlib
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

REPO = "openslr/librispeech_asr"
OUT_DIR = pathlib.Path("data/voice_lab/distill_runs/v1_eval/real_human_20")
REFS_DIR = OUT_DIR / "refs"
TARGET_SPEAKERS = 20
MIN_DUR_S = 5.0
MAX_DUR_S = 10.0


def main() -> None:
    REFS_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    files = sorted(api.list_repo_files(REPO, repo_type="dataset"))
    candidates = [f for f in files if f.endswith(".parquet") and ("test" in f and "clean" in f)]
    if not candidates:
        candidates = [f for f in files if f.endswith(".parquet") and "test" in f]
    if not candidates:
        raise RuntimeError(f"No test parquet files found in {REPO}: sample={files[:20]}")
    print(f"[real-human] candidate shards: {candidates[:5]}", flush=True)

    picked: dict[str, dict[str, Any]] = {}
    for shard in candidates:
        if len(picked) >= TARGET_SPEAKERS:
            break
        print(f"[real-human] downloading {shard}...", flush=True)
        local_p = hf_hub_download(REPO, shard, repo_type="dataset")
        tbl = pq.read_table(local_p)
        cols = set(tbl.column_names)
        print(f"[real-human] schema cols={sorted(cols)} rows={tbl.num_rows}", flush=True)
        for i in range(tbl.num_rows):
            if len(picked) >= TARGET_SPEAKERS:
                break
            spk = str(tbl["speaker_id"][i].as_py())
            if spk in picked:
                continue
            audio_cell = tbl["audio"][i].as_py()
            if isinstance(audio_cell, dict) and audio_cell.get("bytes"):
                wav, sr = sf.read(io.BytesIO(audio_cell["bytes"]), dtype="float32", always_2d=False)
            elif isinstance(audio_cell, dict) and audio_cell.get("path"):
                wav, sr = sf.read(audio_cell["path"], dtype="float32", always_2d=False)
            else:
                continue
            if wav.ndim == 2:
                wav = wav.mean(axis=1)
            dur = wav.size / float(sr) if sr else 0.0
            if not (MIN_DUR_S <= dur <= MAX_DUR_S):
                continue
            peak = float(np.max(np.abs(wav))) if wav.size else 0.0
            if peak < 0.05 or peak >= 0.999:
                continue
            out_wav = REFS_DIR / f"ls_{spk}.wav"
            sf.write(out_wav, np.clip(wav, -1.0, 1.0), int(sr), subtype="PCM_16")
            txt = str(tbl["text"][i].as_py()) if "text" in cols else ""
            picked[spk] = {
                "speaker_id": f"ls_{spk}",
                "orig_speaker_id": spk,
                "wav": str(out_wav).replace("\\", "/"),
                "sample_rate": int(sr),
                "duration_s": round(dur, 3),
                "peak": round(peak, 4),
                "transcript": txt,
                "source_dataset": f"{REPO} ({shard})",
                "license": "CC-BY-4.0",
            }
            print(f"  [{len(picked)}/{TARGET_SPEAKERS}] ls_{spk} ({dur:.2f}s, sr={sr})", flush=True)

    manifest = {
        "schema": "voiceai.real_human_eval/1",
        "source_dataset": REPO,
        "license": "CC-BY-4.0",
        "n_speakers": len(picked),
        "speakers": list(picked.values()),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[real-human] DONE: {len(picked)}/{TARGET_SPEAKERS} speakers saved -> {OUT_DIR / 'manifest.json'}", flush=True)
    if len(picked) < TARGET_SPEAKERS:
        raise RuntimeError(f"Only collected {len(picked)}/{TARGET_SPEAKERS} real human speakers")


if __name__ == "__main__":
    main()
