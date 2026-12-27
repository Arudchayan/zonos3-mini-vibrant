"""Modal Raw-vs-Reencoded Causal Control (Approved A2 Explainability Experiment).

Pure single-variable scientific control on the exact 8,422 Stage 1 Pilot clips:
  1. `build_reencoded_pt` (L4): Encodes each clean clip's 44.1 kHz FLAC via the official
     `ZONOS3_finetuning/preprocess.py` `MossAutoencoder` dual-codec encoder into `int16[F,10]`,
     replaces ONLY `ex["codes"]` in `/vol/processed/stage1_pilot_v1.pt` (preserving identical
     `text_ids`, `speaker_embedding`, `conditions`, `measurements`, `duration`, `segment_id`,
     `source`, and order!), and logs exact frame-aligned CB0..CB9 token agreement vs raw codes.
  2. `train_reencoded_muon` (A100-40GB, Kill-Switch #3 `cap != (9, 0)`): Trains
     `pilot_reencoded_muon_v1` with the EXACT `distill/configs/pilot_full_muon.toml` config
     (`500` steps, `bs=8, ga=2`, `lr_scale=0.02`, `seed=20261226`, `split_seed=20261226`).
  3. `export_reencoded_gguf` (CPU): Exports `pilot_reencoded_muon_v1-q4_0-exp-q8_0-mix.gguf`
     + SHA-256.

Usage:
    uvx --from modal modal run distill/modal_reencoded_control.py
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any

import modal

APP_NAME = "voiceai-zonos3-reenc-control"
VOLUME_NAME = "zonos3-distill-vol"
VOL_PATH = "/vol"
CODEC_RATE = 44100
FRAME_HOP = 2940
L4_HOURLY_USD = 0.80
A100_40_HOURLY_USD = 2.10
MAX_NAN_STREAK = 3
MAX_GRAD_NORM = 50.0

vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libsndfile1", "build-essential")
    .run_commands(
        "pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 "
        "torch==2.9.1 torchaudio==2.9.1",
        "pip install --no-cache-dir "
        "'fla-core==0.5.2' "
        "'huggingface-hub>=0.36' "
        "'numpy<2.5' "
        "'pyarrow>=21' "
        "'scipy>=1.14' "
        "'soundfile>=0.13' "
        "'soxr>=0.5' "
        "'tokenizers>=0.21,<1.0' "
        "'transformers>=4.48' "
        "'safetensors' "
        "'dion @ git+https://github.com/microsoft/dion.git@dd6c02f5173dc43cc7a0974535d7011a74bda494' "
        "pyyaml omegaconf einops",
        "pip install --no-cache-dir --no-deps "
        "'zonos3 @ git+https://github.com/Zyphra/ZONOS3-Mini.git#subdirectory=model'",
        "git clone --depth 1 https://github.com/Zyphra/ZONOS3_finetuning.git /opt/ZONOS3_finetuning",
        "pip install --no-cache-dir 'tokenizers>=0.21,<1.0'",
    )
)

convert_image = (
    base_image
    .pip_install("gguf==0.19.0")
    .run_commands("git clone --depth 1 https://github.com/Zyphra/ZONOS3-Mini.git /opt/ZONOS3-Mini")
)

reenc_image = base_image.pip_install(
    "descript-audio-codec==1.0.0",
    "transformers>=4.56.0,<=4.57.3",
).pip_install("protobuf>=5.28,<7")

app = modal.App(APP_NAME)


@app.function(
    image=reenc_image,
    gpu="L40S",
    cpu=8.0,
    memory=24576,
    volumes={VOL_PATH: vol},
    timeout=3600,
    max_containers=1,
    scaledown_window=60,
)
def build_reencoded_pt(run_id: str = "stage1_pilot_v1") -> dict[str, Any]:
    import os

    import numpy as np
    import soundfile as sf
    import soxr
    import torch

    t0 = time.monotonic()
    os.environ["HF_HOME"] = f"{VOL_PATH}/hf_cache"
    mini_root = pathlib.Path(VOL_PATH) / "zonos3_mini"
    os.chdir(str(mini_root))

    out_pt = pathlib.Path(VOL_PATH) / "processed" / f"{run_id}_reencoded.pt"
    agr_path = pathlib.Path(VOL_PATH) / "processed" / f"{run_id}_reencoded_agreement.json"
    if out_pt.is_file() and agr_path.is_file():
        print(f"[reenc] reusing existing {out_pt}", flush=True)
        return json.loads(agr_path.read_text(encoding="utf-8"))

    raw_pt = pathlib.Path(VOL_PATH) / "processed" / f"{run_id}.pt"
    clean_manifest = pathlib.Path(VOL_PATH) / "runs" / run_id / "qc" / "manifest_clean.jsonl"
    run_dir = pathlib.Path(VOL_PATH) / "runs" / run_id
    payload = torch.load(raw_pt, map_location="cpu", weights_only=False)
    examples = payload["examples"]
    manifest_rows = [json.loads(l) for l in clean_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    audio_by_pid = {str(r["prompt_id"]): (run_dir / r["audio"]) for r in manifest_rows}
    print(f"[reenc] loaded {len(examples)} examples from {raw_pt}; manifest map={len(audio_by_pid)}", flush=True)

    sys.path.insert(0, "/opt/ZONOS3_finetuning")
    import preprocess as pp  # noqa: E402
    from zonos3.tokenizer import matched_codec  # noqa: E402

    entries = [e for e in matched_codec.registry().values() if e.get("family") == "dual"]
    print(f"[reenc] dual codec entry keys={list(entries[0].keys()) if entries else []}", flush=True)
    codec = pp.build_encoder(device="cuda:0", batch_size=8, chunk_seconds=12.0)
    print(f"[reenc] MossAutoencoder ready in {time.monotonic()-t0:.1f}s", flush=True)

    @dataclass
    class _Clip:
        audio: np.ndarray
        sample_rate: int
        idx: int
        error: str | None = None

    def _clip_iter():
        for i, ex in enumerate(examples):
            pid = str(ex["source"])
            ap = audio_by_pid.get(pid)
            if ap is None or not ap.is_file():
                yield _Clip(audio=np.zeros((1, 0), dtype=np.float32), sample_rate=CODEC_RATE, idx=i, error="missing_audio")
                continue
            wav, sr = sf.read(ap, dtype="float32", always_2d=False)
            mono = wav.mean(axis=1).astype(np.float32) if wav.ndim == 2 else np.asarray(wav, dtype=np.float32)
            a44 = soxr.resample(mono, sr, CODEC_RATE, quality="HQ") if sr != CODEC_RATE else mono
            a44 = np.ascontiguousarray(a44, dtype=np.float32)
            pk = float(np.max(np.abs(a44))) if a44.size else 0.0
            if pk > 1.0:
                a44 = a44 / pk
            yield _Clip(audio=a44[None, :], sample_rate=CODEC_RATE, idx=i)

    new_examples = list(examples)
    cb_match = np.zeros(10, dtype=np.int64)
    cb_total = np.zeros(10, dtype=np.int64)
    len_deltas: list[int] = []
    len_mismatch = 0
    replaced = 0
    skipped = 0

    with torch.inference_mode():
        for clip, re_codes in codec.encode_stream(_clip_iter()):
            if clip.error is not None or re_codes is None:
                skipped += 1
                continue
            i = clip.idx
            orig_c = examples[i]["codes"].numpy()
            re_np = np.asarray(re_codes, dtype=np.int16)
            if re_np.ndim != 2 or re_np.shape[1] != 10:
                skipped += 1
                continue
            d_len = int(re_np.shape[0]) - int(orig_c.shape[0])
            len_deltas.append(d_len)
            if d_len != 0:
                len_mismatch += 1
            n_cmp = min(int(orig_c.shape[0]), int(re_np.shape[0]))
            if n_cmp > 0:
                eq = (orig_c[:n_cmp] == re_np[:n_cmp])
                cb_match += eq.sum(axis=0)
                cb_total += n_cmp
            ex_copy = dict(examples[i])
            ex_copy["codes"] = torch.from_numpy(np.ascontiguousarray(re_np, dtype=np.int16))
            new_examples[i] = ex_copy
            replaced += 1
            if replaced in (1, 100) or replaced % 1000 == 0 or replaced == len(examples):
                agr = float(cb_match.sum() / max(1, cb_total.sum()))
                print(f"[reenc] {replaced}/{len(examples)} skipped={skipped} agree={agr:.4f} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    meta = dict(payload["metadata"])
    meta["direct_codes"] = False
    meta["reencoded_control"] = True
    torch.save({"examples": new_examples, "metadata": meta}, out_pt)

    per_cb = [round(float(cb_match[c] / max(1, cb_total[c])), 5) for c in range(10)]
    overall = round(float(cb_match.sum() / max(1, cb_total.sum())), 5)
    elapsed = time.monotonic() - t0
    report = {
        "schema": "voiceai.reencoded_agreement/1",
        "run_id": run_id,
        "examples_total": len(examples),
        "examples_replaced": replaced,
        "examples_skipped": skipped,
        "overall_token_agreement": overall,
        "per_codebook_agreement": {f"cb{c}": per_cb[c] for c in range(10)},
        "frame_length_mismatch_count": len_mismatch,
        "frame_length_delta_mean": round(float(np.mean(len_deltas)), 4) if len_deltas else 0.0,
        "elapsed_s": round(elapsed, 1),
        "est_l4_usd": round((elapsed / 3600.0) * L4_HOURLY_USD, 3),
    }
    agr_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    print(json.dumps(report, indent=2), flush=True)
    return report


@app.function(
    image=base_image,
    gpu="A100-40GB",
    cpu=8.0,
    memory=32768,
    volumes={VOL_PATH: vol},
    timeout=3600,
    max_containers=1,
    scaledown_window=60,
)
def train_reencoded_muon(toml_text: str, run_id: str = "stage1_pilot_v1", ckpt_name: str = "pilot_reencoded_muon_v1") -> dict[str, Any]:
    import os

    import torch

    t0 = time.monotonic()
    cap = torch.cuda.get_device_capability(0)
    gpu_name = torch.cuda.get_device_name(0)
    if cap == (9, 0):
        raise RuntimeError(f"KILL-SWITCH 3: Refusing Hopper {gpu_name} (sm_90)!")

    os.environ["HF_HOME"] = f"{VOL_PATH}/hf_cache"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    base_model = pathlib.Path(VOL_PATH) / "zonos3_mini" / "lm" / "zonos3_mini"
    pt_path = pathlib.Path(VOL_PATH) / "processed" / f"{run_id}_reencoded.pt"
    run_dir = pathlib.Path(VOL_PATH) / "checkpoints" / ckpt_name
    sum_path = run_dir / "train_summary.json"
    if sum_path.is_file():
        print(f"[train-reenc] reusing existing {sum_path}", flush=True)
        return json.loads(sum_path.read_text(encoding="utf-8"))

    ckpt_dir = run_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    recipe_path = pathlib.Path("/tmp/recipe.toml")
    recipe_path.write_text(toml_text, encoding="utf-8")

    cmd = [
        "torchrun", "--standalone", "--nproc-per-node=1",
        "/opt/ZONOS3_finetuning/finetune.py",
        "--config", str(recipe_path),
        "--base-model", str(base_model),
        "--data", str(pt_path),
        "--output", str(ckpt_dir),
    ]
    print(f"[train-reenc] gpu={gpu_name} cap={cap} cmd={' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, cwd="/opt/ZONOS3_finetuning", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    nan_streak = 0
    tail = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        tail.append(line.rstrip())
        if len(tail) > 60:
            tail.pop(0)
        m = re.search(r"\bloss=([0-9eE.+\-naninf]+)", line)
        if m:
            try:
                nan_streak = (nan_streak + 1) if not math.isfinite(float(m.group(1))) else 0
            except ValueError:
                nan_streak += 1
            if nan_streak >= MAX_NAN_STREAK:
                proc.terminate()
                raise RuntimeError(f"KILL-SWITCH: {nan_streak}x NaN/Inf in {ckpt_name}")
    rc = proc.wait()
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"torchrun failed (rc={rc}):\n" + "\n".join(tail[-20:]))

    metrics_rows = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_points = [
        {"step": m.get("step"), "train": round(float(m["training_loss"]), 4) if m.get("training_loss") is not None else None, "val": round(float(m["validation_loss"]), 4)}
        for m in metrics_rows if m.get("validation_loss") is not None
    ]
    elapsed = time.monotonic() - t0
    summary = {
        "schema": "voiceai.train_report/2",
        "ckpt_name": ckpt_name,
        "reencoded_control": True,
        "gpu": gpu_name,
        "compute_capability": list(cap),
        "step0_val_loss": next((p["val"] for p in val_points if p.get("step") == 0), None),
        "best_val": min(val_points, key=lambda x: x["val"]) if val_points else None,
        "val_curve": val_points,
        "elapsed_s": round(elapsed, 1),
        "est_a100_usd": round((elapsed / 3600.0) * A100_40_HOURLY_USD, 3),
    }
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=convert_image,
    cpu=8.0,
    memory=16384,
    volumes={VOL_PATH: vol},
    timeout=900,
    max_containers=1,
)
def export_reencoded_gguf(ckpt_name: str = "pilot_reencoded_muon_v1", outtype: str = "q4_0-exp-q8_0-mix") -> dict[str, Any]:
    import hashlib
    import os
    import shutil

    t0 = time.monotonic()
    ckpt_dir = pathlib.Path(VOL_PATH) / "checkpoints" / ckpt_name / "checkpoint"
    tok_src = pathlib.Path(VOL_PATH) / "zonos3_mini" / "lm" / "zonos3_mini" / "tokenizer"
    silence_frame = pathlib.Path(VOL_PATH) / "zonos3_mini" / "registries" / "silence_frame_opus_dual_3n_600k_sched600k_r4096_step600000.json"
    phoneme_rows = pathlib.Path(VOL_PATH) / "zonos3_mini" / "lm" / "zonos3_mini" / "text_rows" / "pause_tokens_s5000.pt"

    stage = pathlib.Path("/tmp/lm_export_reenc")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    os.symlink(str(ckpt_dir / "model.pth"), str(stage / "model.pth"))
    os.symlink(str(ckpt_dir / "params.json"), str(stage / "params.json"))
    os.symlink(str(tok_src), str(stage / "tokenizer"))

    out_gguf = pathlib.Path(VOL_PATH) / "gguf" / f"{ckpt_name}-{outtype}.gguf"
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [sys.executable, "/opt/ZONOS3-Mini/tools/convert_gguf.py", "lm", str(stage), "--outtype", outtype, "--silence-frame", str(silence_frame), "--phoneme-rows", str(phoneme_rows), "-o", str(out_gguf)],
        cwd="/opt/ZONOS3-Mini", capture_output=True, text=True,
    )
    if proc.returncode != 0 or not out_gguf.is_file():
        raise RuntimeError(f"convert_gguf.py failed (rc={proc.returncode}): {proc.stderr[-1500:]}")
    h = hashlib.sha256()
    with out_gguf.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    vol.commit()
    return {
        "gguf_vol_path": f"/gguf/{out_gguf.name}",
        "gguf_size_mb": round(out_gguf.stat().st_size / (1024 * 1024), 2),
        "sha256": h.hexdigest(),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


@app.local_entrypoint()
def main() -> None:
    toml_text = pathlib.Path("distill/configs/pilot_full_muon.toml").read_text(encoding="utf-8")
    agr = build_reencoded_pt.remote()
    trn = train_reencoded_muon.remote(toml_text=toml_text)
    exp = export_reencoded_gguf.remote()
    out = pathlib.Path("benchmarks/results/stage1_reencoded_control.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"agreement": agr, "train": trn, "export": exp}, indent=2) + "\n", encoding="utf-8")
    print(f"[local] wrote {out}")
