"""Modal A100-80GB (sm_80) Single-Stage Full-Muon Trainer + Dual GGUF Exporter for ZONOS3-Mini V1.5.

Kill-Switch #3: STRICTLY REFUSES Hopper (sm_90 H100/H200). Uses `gpu="A100-80GB"` (`sm_80`).

Combines:
  - `v15/v15_synth_balanced.pt` (from HF staging repo `${ZONOS3_STAGING_REPO}`)
  - `/vol/processed/v15_real_human_ccby.pt` (CC-BY-4.0 LibriTTS-R + HiFi-TTS on Modal Vol;
    automatically capped to <= 25% of total combined examples so raw teacher codes dominate)

Single-stage Full-Muon ONLY (NO Stage 2B polish — V1 proved tiny-subset annealing regresses babble!):
  - steps = 2400, bs = 16, ga = 1, warmup = 120, eval_every = 120, save_every = 600, keep_checkpoints = 3
  - lr_scale = 0.025, compile = false, MAX_REAL_SHARE = 0.12 (<= 12% CC-BY-4.0 real human speech)
  - p_embedding = 0.9, p_reference = 0.0, embedding_other_clip = 0.0
  - **condition_dropout = 0.85** (eliminates loudness/fmax shortcut on [whisper] & expressive cues!)
  - Grouped train/val split by `source.split("#dup", 1)[0]` (prevents upsampled dup leakage into val)
  - Saves & exports final `step_2400` (`safetensors`, `q4_0-exp-q8_0-mix.gguf`, `q8_0.gguf`) plus intermediate
    `step_1200` and `step_1800` (`safetensors`, `q4_0-exp-q8_0-mix.gguf`) to `/vol/checkpoints/v15/`

Persists `v15-model.safetensors`, `v15-q4_0-exp-q8_0-mix.gguf`, `v15-q8_0.gguf`, `params.json`,
`metrics.jsonl`, and `train_summary.json` to Modal Volume `/vol/checkpoints/v15/` AND uploads
them to `${ZONOS3_STAGING_REPO}/checkpoints/v15/` (if HF_TOKEN secret is set).

Usage:
    uvx --from modal modal run distill/modal_v15_train_export.py
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import time
from typing import Any

import modal

APP_NAME = "voiceai-zonos3-v15-train"
VOLUME_NAME = "zonos3-distill-vol"
VOL_PATH = "/vol"
STAGING_REPO = os.environ.get("ZONOS3_STAGING_REPO", "")
MINI_REPO = "Zyphra/ZONOS3-Mini"
A100_80GB_HOURLY_USD = 2.50

MAX_NAN_STREAK = 3
MAX_GRAD_NORM = 50.0
MAX_REAL_SHARE = 0.12
SEED = 20261227

V15_TOML = """\
finetune_method = "full"
steps = 2400
batch_size = 16
grad_accum = 1
warmup_steps = 120
lr_scale = 0.025
val_fraction = 0.04
eval_every = 120
save_every = 600
keep_checkpoints = 3
seed = 20261227
split_seed = 20261227
p_embedding = 0.9
p_reference = 0.0
embedding_other_clip = 0.0
condition_dropout = 0.85
qb_update = false
compile = false
export_merged = true
"""

vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

train_image = (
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
    .pip_install("gguf==0.19.0")
    .run_commands("git clone --depth 1 https://github.com/Zyphra/ZONOS3-Mini.git /opt/ZONOS3-Mini")
)

app = modal.App(APP_NAME)


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@app.function(
    image=train_image,
    gpu="A100-80GB",
    cpu=8,
    memory=65536,
    timeout=14400,
    volumes={VOL_PATH: vol},
)
def train_and_export_v15(hf_token: str = "", include_real_human: bool = True, max_real_share: float = MAX_REAL_SHARE) -> dict[str, Any]:
    import torch
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from safetensors.torch import save_file

    t0 = time.monotonic()
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    cap = torch.cuda.get_device_capability(0)
    gpu_name = torch.cuda.get_device_name(0)
    if cap[0] >= 9:
        raise RuntimeError(f"KILL-SWITCH #3: refusing Hopper GPU {gpu_name} (sm_{cap[0]}{cap[1]})!")
    print(f"[v15-train] GPU={gpu_name} (sm_{cap[0]}{cap[1]}) OK (non-Hopper)", flush=True)

    # 1. Stage base Mini model (include registries/* for silence_frame JSON!)
    mini_root = pathlib.Path("/tmp/zonos3_mini")
    base_model = mini_root / "lm" / "zonos3_mini"
    snapshot_download(
        repo_id=MINI_REPO,
        allow_patterns=["lm/zonos3_mini/*", "registries/*"],
        local_dir=str(mini_root),
    )
    silence_frame = mini_root / "registries" / "silence_frame_opus_dual_3n_600k_sched600k_r4096_step600000.json"
    phoneme_rows = base_model / "text_rows" / "pause_tokens_s5000.pt"
    assert silence_frame.is_file(), f"PREFLIGHT FAIL: missing silence_frame {silence_frame}"
    assert phoneme_rows.is_file(), f"PREFLIGHT FAIL: missing phoneme_rows {phoneme_rows}"
    print(f"[v15-train] preflight assets OK: silence_frame={silence_frame.name}, phoneme_rows={phoneme_rows.name}", flush=True)

    # 1b. P0-Train #3: Patch upstream split_dataset to group upsampled '#dupN' copies together
    ft_path = pathlib.Path("/opt/ZONOS3_finetuning/finetune.py")
    ft_src = ft_path.read_text(encoding="utf-8")
    old_split = """def split_dataset(dataset: EncodedDataset, val_fraction: float, seed: int) -> tuple[Subset, Subset | None]:
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    val_count = int(round(len(indices) * val_fraction))
    if val_fraction > 0.0:
        val_count = max(1, val_count)
    val_indices = sorted(indices[:val_count])
    train_indices = sorted(indices[val_count:])
    if not train_indices:
        raise ValueError("Validation split leaves no training examples")
    return Subset(dataset, train_indices), (Subset(dataset, val_indices) if val_indices else None)"""
    new_split = """def split_dataset(dataset: EncodedDataset, val_fraction: float, seed: int) -> tuple[Subset, Subset | None]:
    groups: dict[str, list[int]] = {}
    for idx, ex in enumerate(dataset.examples):
        base_key = str(ex.get("source", idx)).split("#dup", 1)[0]
        groups.setdefault(base_key, []).append(idx)
    keys = sorted(groups.keys())
    random.Random(seed).shuffle(keys)
    val_count = int(round(len(keys) * val_fraction))
    if val_fraction > 0.0:
        val_count = max(1, val_count)
    val_keys = keys[:val_count]
    train_keys = keys[val_count:]
    val_indices = sorted(groups[k][0] for k in val_keys)
    train_indices = sorted(idx for k in train_keys for idx in groups[k])
    print(f"[grouped-split] base_keys={len(keys)} train_keys={len(train_keys)} (rows={len(train_indices)}) val_keys={len(val_keys)} (rows={len(val_indices)})", flush=True)
    if not train_indices:
        raise ValueError("Validation split leaves no training examples")
    return Subset(dataset, train_indices), (Subset(dataset, val_indices) if val_indices else None)"""
    if "[grouped-split]" not in ft_src:
        if old_split not in ft_src:
            raise RuntimeError("PREFLIGHT FAIL: expected split_dataset signature not found in finetune.py!")
        ft_path.write_text(ft_src.replace(old_split, new_split, 1), encoding="utf-8")
        subprocess.run([sys.executable, "-m", "py_compile", str(ft_path)], check=True)
        print("[v15-train] patched finetune.py split_dataset for grouped deduped val!", flush=True)

    # 2. Load v15_synth_balanced.pt from Modal Vol if present, else download from HF staging
    tok = hf_token or os.environ.get("HF_TOKEN") or None
    vol_synth_p = pathlib.Path(VOL_PATH) / "processed" / "v15_synth_balanced.pt"
    if vol_synth_p.is_file():
        synth_src = str(vol_synth_p)
        print(f"[v15-train] using Modal Vol synth: {synth_src}", flush=True)
    else:
        synth_src = hf_hub_download(
            repo_id=STAGING_REPO,
            filename="v15/v15_synth_balanced.pt",
            repo_type="dataset",
            token=tok,
        )
    synth_payload = torch.load(synth_src, map_location="cpu", weights_only=False)
    synth_exs = synth_payload["examples"]
    n_synth = len(synth_exs)
    print(f"[v15-train] loaded synth_balanced: {n_synth} examples", flush=True)

    data_paths: list[pathlib.Path] = []
    synth_local = pathlib.Path("/tmp/v15_synth_balanced.pt")
    shutil.copy2(synth_src, synth_local)
    data_paths.append(synth_local)

    # 3. Optional CC-BY-4.0 real human speech (capped <= max_real_share of total)
    real_used = 0
    real_spks = 0
    if include_real_human:
        real_vol_p = pathlib.Path(VOL_PATH) / "processed" / "v15_real_human_ccby.pt"
        if not real_vol_p.is_file():
            raise FileNotFoundError(f"Missing real human dataset on volume: {real_vol_p}")
        real_payload = torch.load(real_vol_p, map_location="cpu", weights_only=False)
        real_exs = list(real_payload["examples"])
        max_real_cnt = int(n_synth * (max_real_share / max(1e-6, 1.0 - max_real_share)))
        if len(real_exs) > max_real_cnt:
            random.Random(SEED).shuffle(real_exs)
            real_exs = real_exs[:max_real_cnt]
        real_used = len(real_exs)
        real_spks = len({e["speaker"] for e in real_exs})
        real_local = pathlib.Path("/tmp/v15_real_capped.pt")
        torch.save({"examples": real_exs, "metadata": {**real_payload.get("metadata", {}), "capped_examples": real_used}}, real_local)
        data_paths.append(real_local)
        del real_payload, real_exs
        print(f"[v15-train] added real_human_ccby: {real_used} examples ({real_spks} spks, share={real_used/(n_synth+real_used)*100:.2f}%)", flush=True)

    del synth_payload, synth_exs

    # 4. Run single-stage Full-Muon
    run_dir = pathlib.Path("/tmp/v15_run")
    ckpt_dir = run_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    recipe_path = pathlib.Path("/tmp/v15.toml")
    recipe_path.write_text(V15_TOML, encoding="utf-8")

    cmd = [
        "torchrun",
        "--standalone",
        "--nproc-per-node=1",
        "/opt/ZONOS3_finetuning/finetune.py",
        "--config", str(recipe_path),
        "--base-model", str(base_model),
        "--data", *[str(p) for p in data_paths],
        "--output", str(ckpt_dir),
    ]
    print(f"[v15-train] cmd={' '.join(cmd)}", flush=True)
    t_tr = time.monotonic()
    proc = subprocess.Popen(cmd, cwd="/opt/ZONOS3_finetuning", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    nan_streak = 0
    grad_nonfinite = False
    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        tail.append(line.rstrip())
        if len(tail) > 100:
            tail.pop(0)
        m_loss = re.search(r"\bloss=([0-9eE.+\-naninf]+)", line)
        if m_loss:
            try:
                v = float(m_loss.group(1))
                nan_streak = (nan_streak + 1) if not math.isfinite(v) else 0
            except ValueError:
                nan_streak += 1
            if nan_streak >= MAX_NAN_STREAK:
                proc.terminate()
                raise RuntimeError(f"KILL-SWITCH #1: {nan_streak}x NaN/Inf loss in v15_train")
        m_gn = re.search(r"\bgrad_norm=([0-9eE.+\-naninf]+)", line)
        if m_gn:
            try:
                gn = float(m_gn.group(1))
                if not math.isfinite(gn):
                    grad_nonfinite = True
            except ValueError:
                grad_nonfinite = True
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"torchrun failed (rc={rc}); tail:\n" + "\n".join(tail[-25:]))
    train_elapsed = time.monotonic() - t_tr

    model_pth = ckpt_dir / "model.pth"
    params_json = ckpt_dir / "params.json"
    if not (model_pth.is_file() and params_json.is_file()):
        raise RuntimeError("Missing merged model.pth/params.json after v15 train!")

    # Parse metrics.jsonl
    metrics_rows = []
    metrics_p = run_dir / "metrics.jsonl"
    if not metrics_p.is_file():
        cands = list(ckpt_dir.rglob("metrics.jsonl")) + list(run_dir.rglob("metrics.jsonl"))
        if cands:
            metrics_p = cands[0]
    if metrics_p.is_file():
        for line in metrics_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                metrics_rows.append(json.loads(line))
    val_curve = [
        {"step": m.get("step"), "train": round(float(m["training_loss"]), 4) if m.get("training_loss") is not None else None, "val": round(float(m["validation_loss"]), 4)}
        for m in metrics_rows if m.get("validation_loss") is not None
    ]
    best_val = min(val_curve, key=lambda x: x["val"]) if val_curve else None

    # 5. Export safetensors + dual GGUFs (mix & q8_0)
    out_dir = pathlib.Path(VOL_PATH) / "checkpoints" / "v15"
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(params_json, out_dir / "params.json")
    if metrics_p.is_file():
        shutil.copy2(metrics_p, out_dir / "metrics.jsonl")

    raw = torch.load(model_pth, map_location="cpu", weights_only=False)
    sd = raw["state_dict"] if isinstance(raw, dict) and isinstance(raw.get("state_dict"), dict) else (raw["model"] if isinstance(raw, dict) and isinstance(raw.get("model"), dict) else raw)
    tensors: dict[str, torch.Tensor] = {}
    seen_ptrs: set[int] = set()
    cloned = 0
    for k, v in sd.items():
        if isinstance(v, torch.Tensor):
            t = v.detach().cpu().contiguous()
            if t.untyped_storage().data_ptr() in seen_ptrs:
                t = t.clone()
                cloned += 1
            seen_ptrs.add(t.untyped_storage().data_ptr())
            tensors[str(k)] = t
    st_path = out_dir / "v15-model.safetensors"
    save_file(tensors, str(st_path))
    final_keys = set(tensors.keys())
    del raw, sd, tensors
    vol.commit()
    print(f"[v15-export] committed {st_path.name} ({round(st_path.stat().st_size / (1024 * 1024), 2)} MB) BEFORE GGUF export", flush=True)

    # Export GGUFs using ZONOS3-Mini tools/convert_gguf.py (silence_frame & phoneme_rows pre-verified above)
    tok_src = base_model / "tokenizer"
    stage_dir = pathlib.Path("/tmp/lm_export_v15")
    stage_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(str(model_pth), str(stage_dir / "model.pth"))
    os.symlink(str(params_json), str(stage_dir / "params.json"))
    os.symlink(str(tok_src), str(stage_dir / "tokenizer"))

    exports: dict[str, Any] = {
        "safetensors": {"filename": st_path.name, "size_mb": round(st_path.stat().st_size / (1024 * 1024), 2), "sha256": _sha256(st_path), "cloned_aliases": cloned}
    }
    for outtype, key in (("q4_0-exp-q8_0-mix", "gguf_mix"), ("q8_0", "gguf_q8")):
        out_gguf = out_dir / f"v15-{outtype}.gguf"
        if out_gguf.exists():
            out_gguf.unlink()
        ecmd = [
            sys.executable, "/opt/ZONOS3-Mini/tools/convert_gguf.py", "lm", str(stage_dir),
            "--outtype", outtype, "--silence-frame", str(silence_frame),
            "--phoneme-rows", str(phoneme_rows), "-o", str(out_gguf),
        ]
        pr = subprocess.run(ecmd, cwd="/opt/ZONOS3-Mini", capture_output=True, text=True)
        if pr.returncode != 0 or not out_gguf.is_file():
            raise RuntimeError(f"convert_gguf failed for {outtype}: {pr.stderr[-1500:]}")
        exports[key] = {
            "filename": out_gguf.name,
            "outtype": outtype,
            "size_mb": round(out_gguf.stat().st_size / (1024 * 1024), 2),
            "sha256": _sha256(out_gguf),
        }
        print(f"[v15-export] {out_gguf.name} ({exports[key]['size_mb']} MB) sha256={exports[key]['sha256']}", flush=True)
    vol.commit()

    # 5b. P0-Train #2: Export intermediate DCP checkpoints (e.g. step_1200, step_1800)
    intermediate_exports: dict[str, Any] = {}
    try:
        from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

        dcp_dirs = sorted(
            p for p in run_dir.rglob("step-*")
            if p.is_dir() and (p / "meta.json").is_file()
        )
        print(f"[v15-export] found DCP train_state dirs: {[p.name for p in dcp_dirs]}", flush=True)
        for dcp_p in dcp_dirs:
            meta = json.loads((dcp_p / "meta.json").read_text(encoding="utf-8"))
            step_n = int(meta.get("step", -1))
            if step_n <= 0 or step_n == 2400:
                continue
            print(f"[v15-export] converting intermediate DCP step_{step_n}...", flush=True)
            tmp_dcp_pt = pathlib.Path(f"/tmp/dcp_step_{step_n}.pt")
            dcp_to_torch_save(str(dcp_p), str(tmp_dcp_pt))
            obj = torch.load(tmp_dcp_pt, map_location="cpu", weights_only=False)
            msd = obj["model"] if isinstance(obj, dict) and isinstance(obj.get("model"), dict) else obj
            if isinstance(msd, dict) and "state_dict" in msd and isinstance(msd["state_dict"], dict):
                msd = msd["state_dict"]
            rel_sd = {}
            for k, v in msd.items():
                if not isinstance(v, torch.Tensor):
                    continue
                kk = str(k)
                if kk.startswith("module."):
                    kk = kk[len("module."):]
                if kk.startswith("_orig_mod."):
                    kk = kk[len("_orig_mod."):]
                t = v.detach().cpu().contiguous()
                if kk.endswith("balancing_biases"):
                    t = t.to(torch.float32)
                elif t.is_floating_point():
                    t = t.to(torch.bfloat16)
                rel_sd[kk] = t
            del obj, msd
            tmp_dcp_pt.unlink(missing_ok=True)
            missing_k = final_keys - set(rel_sd.keys())
            if missing_k:
                print(f"[v15-export] WARN step_{step_n} missing {len(missing_k)} keys (sample={list(missing_k)[:5]}); skipping export", flush=True)
                continue
            sdir = out_dir / f"step_{step_n}"
            sdir.mkdir(parents=True, exist_ok=True)
            # Save release safetensors + temp model.pth for convert_gguf
            st_step = sdir / f"v15-step{step_n}-model.safetensors"
            seen_p: set[int] = set()
            st_dict = {}
            for k, t in rel_sd.items():
                if t.untyped_storage().data_ptr() in seen_p:
                    t = t.clone()
                seen_p.add(t.untyped_storage().data_ptr())
                st_dict[k] = t
            save_file(st_dict, str(st_step))
            del st_dict
            tmp_mp = pathlib.Path(f"/tmp/model_step_{step_n}.pth")
            torch.save(rel_sd, tmp_mp)
            del rel_sd
            st_stage = pathlib.Path(f"/tmp/lm_export_step_{step_n}")
            if st_stage.exists():
                shutil.rmtree(st_stage)
            st_stage.mkdir(parents=True)
            os.symlink(str(tmp_mp), str(st_stage / "model.pth"))
            os.symlink(str(params_json), str(st_stage / "params.json"))
            os.symlink(str(tok_src), str(st_stage / "tokenizer"))
            out_gguf_s = sdir / f"v15-step{step_n}-q4_0-exp-q8_0-mix.gguf"
            ecmd_s = [
                sys.executable, "/opt/ZONOS3-Mini/tools/convert_gguf.py", "lm", str(st_stage),
                "--outtype", "q4_0-exp-q8_0-mix", "--silence-frame", str(silence_frame),
                "--phoneme-rows", str(phoneme_rows), "-o", str(out_gguf_s),
            ]
            prs = subprocess.run(ecmd_s, cwd="/opt/ZONOS3-Mini", capture_output=True, text=True)
            tmp_mp.unlink(missing_ok=True)
            shutil.rmtree(st_stage, ignore_errors=True)
            if prs.returncode != 0 or not out_gguf_s.is_file():
                print(f"[v15-export] WARN step_{step_n} gguf failed: {prs.stderr[-800:]}", flush=True)
                continue
            intermediate_exports[f"step_{step_n}"] = {
                "safetensors": {"filename": f"step_{step_n}/{st_step.name}", "size_mb": round(st_step.stat().st_size / (1024 * 1024), 2), "sha256": _sha256(st_step)},
                "gguf_mix": {"filename": f"step_{step_n}/{out_gguf_s.name}", "size_mb": round(out_gguf_s.stat().st_size / (1024 * 1024), 2), "sha256": _sha256(out_gguf_s)},
            }
            print(f"[v15-export] DONE intermediate step_{step_n}: {out_gguf_s.name} ({intermediate_exports[f'step_{step_n}']['gguf_mix']['size_mb']} MB)", flush=True)
            vol.commit()
    except Exception as exc:
        print(f"[v15-export] WARN intermediate DCP export failed (final step_2400 is safe!): {exc}", flush=True)

    total_elapsed = time.monotonic() - t0
    summary = {
        "schema": "voiceai.v15_train_summary/2",
        "gpu": gpu_name,
        "compute_capability": list(cap),
        "steps": 2400,
        "grouped_deduped_val": True,
        "include_real_human": include_real_human,
        "synth_examples": n_synth,
        "real_examples": real_used,
        "real_speakers": real_spks,
        "real_share_pct": round(real_used / max(1, n_synth + real_used) * 100.0, 2),
        "condition_dropout": 0.85,
        "grad_nonfinite_seen": grad_nonfinite,
        "best_val": best_val,
        "val_curve": val_curve,
        "train_elapsed_s": round(train_elapsed, 1),
        "total_elapsed_s": round(total_elapsed, 1),
        "est_a100_usd": round((total_elapsed / 3600.0) * A100_80GB_HOURLY_USD, 3),
        "exports": exports,
        "intermediate_exports": intermediate_exports,
    }
    sum_p = out_dir / "train_summary.json"
    sum_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    vol.commit()

    # Best-effort mirror to HF staging
    if tok:
        try:
            api = HfApi(token=tok)
            for fname in (st_path.name, "v15-q4_0-exp-q8_0-mix.gguf", "v15-q8_0.gguf", "params.json", "metrics.jsonl", "train_summary.json"):
                lp = out_dir / fname
                if lp.is_file():
                    api.upload_file(path_or_fileobj=str(lp), path_in_repo=f"checkpoints/v15/{fname}", repo_id=STAGING_REPO, repo_type="dataset", commit_message=f"upload v15 {fname}")
                    print(f"[hf-mirror] uploaded checkpoints/v15/{fname}", flush=True)
        except Exception as exc:
            print(f"[hf-mirror] warning: {exc}", flush=True)

    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(no_real: bool = False) -> None:
    tok_p = pathlib.Path.home() / ".cache" / "huggingface" / "token"
    hf_tok = tok_p.read_text(encoding="utf-8").strip() if tok_p.is_file() else ""
    summary = train_and_export_v15.remote(hf_token=hf_tok, include_real_human=not no_real)
    out = pathlib.Path("benchmarks/results/v15_train_summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[local] wrote {out}")
