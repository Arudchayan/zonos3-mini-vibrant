"""Self-contained HF Jobs a100-large 2-Stage Full-Muon Trainer + Exporter for ZONOS3-Mini V1.

Kill-Switch #3: REFUSES Hopper (sm_90 H100/H200) because FLA Triton GDN backward has a known
Hopper issue. Runs strictly on non-Hopper GPUs (a100-large sm_80, l40sx1 sm_89, A100-40GB, L4).

Phases (resumable via HF repo `train_summary.json` sentinels):
  - Stage 2A (`v1_s2a_muon_2400`): Full-Muon on `stage1_pilot_v1.pt` + `v1_expansion.pt`,
    2400 steps, bs=16, ga=1, warmup=100, lr_scale=0.025, compile=false, seed=20261226.
    Saves `model.safetensors` + exports `v1_s2a-q4_0-exp-q8_0-mix.gguf` & `v1_s2a-q8_0.gguf`,
    uploads immediately to `checkpoints/v1_s2a/` before Stage 2B starts.
  - Stage 2B (`v1_s2b_eoa_anneal_350`): Full-Muon EOA/short_ack anneal initialized from Stage 2A
    on `v1_polish_eoa.pt`, 350 steps, bs=16, ga=1, warmup=30, lr_scale=0.005, compile=false,
    seed=20261227. Saves `model.safetensors` + exports `v1_s2b-q4_0-exp-q8_0-mix.gguf` &
    `v1_s2b-q8_0.gguf`, uploads to `checkpoints/v1_s2b/`.

Local validation (zero spend):
    python -m py_compile distill/hf_v1_train_export.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
from typing import Any

STAGING_REPO = os.environ.get("ZONOS3_STAGING_REPO", "")
MINI_REPO = "Zyphra/ZONOS3-Mini"
A100_LARGE_HOURLY_USD = 2.50

MAX_NAN_STREAK = 3
MAX_GRAD_NORM = 50.0

S2A_TOML = """\
finetune_method = "full"
steps = 2400
batch_size = 16
grad_accum = 1
warmup_steps = 100
lr_scale = 0.025
val_fraction = 0.04
eval_every = 100
save_every = 600
keep_checkpoints = 1
seed = 20261226
split_seed = 20261226
p_embedding = 0.9
p_reference = 0.0
embedding_other_clip = 0.0
condition_dropout = 0.2
qb_update = false
compile = false
export_merged = true
"""

S2B_TOML = """\
finetune_method = "full"
steps = 350
batch_size = 16
grad_accum = 1
warmup_steps = 30
lr_scale = 0.005
val_fraction = 0.05
eval_every = 50
save_every = 0
seed = 20261227
split_seed = 20261227
p_embedding = 0.9
p_reference = 0.0
embedding_other_clip = 0.0
condition_dropout = 0.2
qb_update = false
compile = false
export_merged = true
"""


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _upload_file(api: Any, local_path: pathlib.Path, remote_path: str, msg: str) -> None:
    for attempt in range(4):
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=remote_path,
                repo_id=STAGING_REPO,
                repo_type="dataset",
                commit_message=msg,
            )
            print(f"[upload] COMMITTED {remote_path} ({local_path.stat().st_size / (1024*1024):.2f} MB)", flush=True)
            return
        except Exception as exc:
            print(f"[upload] retry {attempt+1}/4 for {remote_path}: {exc}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Failed to upload {remote_path} after 4 attempts")


def _stage_file(staging: pathlib.Path, rel_path: str, dst_path: pathlib.Path, token: str) -> pathlib.Path:
    from huggingface_hub import hf_hub_download

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.is_file() and dst_path.stat().st_size > 0:
        return dst_path
    mounted = staging / rel_path
    if mounted.is_file():
        print(f"[data] copying mounted {rel_path} -> {dst_path}", flush=True)
        shutil.copy2(mounted, dst_path)
    else:
        print(f"[data] downloading {rel_path} via hf_hub_download...", flush=True)
        dl = hf_hub_download(repo_id=STAGING_REPO, filename=rel_path, repo_type="dataset", token=token)
        shutil.copy2(dl, dst_path)
    print(f"[data] ready {dst_path.name} ({dst_path.stat().st_size / (1024*1024):.2f} MB)", flush=True)
    return dst_path


def _save_safetensors(model_pth: pathlib.Path, out_path: pathlib.Path) -> dict[str, Any]:
    import torch
    from safetensors.torch import save_file

    t0 = time.monotonic()
    raw = torch.load(model_pth, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
        sd = raw["state_dict"]
    elif isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
        sd = raw["model"]
    elif isinstance(raw, dict):
        sd = raw
    else:
        raise RuntimeError(f"Unexpected checkpoint object type in {model_pth}: {type(raw)}")

    tensors: dict[str, torch.Tensor] = {}
    seen_ptrs: set[int] = set()
    cloned_aliases = 0
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        t = v.detach().cpu().contiguous()
        ptr = t.untyped_storage().data_ptr()
        if ptr in seen_ptrs:
            t = t.clone()
            cloned_aliases += 1
        seen_ptrs.add(t.untyped_storage().data_ptr())
        tensors[str(k)] = t

    if not tensors:
        raise RuntimeError(f"No tensor weights extracted from {model_pth}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path))
    del raw, sd, tensors
    size_mb = out_path.stat().st_size / (1024 * 1024)
    sha = _sha256(out_path)
    print(f"[safetensors] saved {out_path.name} ({size_mb:.2f} MB, cloned_aliases={cloned_aliases}) in {time.monotonic()-t0:.1f}s", flush=True)
    return {"filename": out_path.name, "size_mb": round(size_mb, 2), "sha256": sha, "cloned_aliases": cloned_aliases}


def _ensure_base_symlinks(target_dir: pathlib.Path, base_model: pathlib.Path) -> None:
    """Symlink tokenizer/ and auxiliary files from base Mini into a checkpoint dir."""
    for item in base_model.iterdir():
        if item.name in ("model.pth", "params.json"):
            continue
        dst = target_dir / item.name
        if not dst.exists() and not dst.is_symlink():
            os.symlink(str(item), str(dst))


def _export_gguf(
    ckpt_dir: pathlib.Path,
    base_model: pathlib.Path,
    mini_root: pathlib.Path,
    out_dir: pathlib.Path,
    prefix: str,
    outtype: str,
) -> dict[str, Any]:
    t0 = time.monotonic()
    silence_frame = (
        mini_root / "registries" / "silence_frame_opus_dual_3n_600k_sched600k_r4096_step600000.json"
    )
    phoneme_rows = base_model / "text_rows" / "pause_tokens_s5000.pt"
    tok_src = base_model / "tokenizer"
    model_pth = ckpt_dir / "model.pth"
    params_json = ckpt_dir / "params.json"
    for req in (model_pth, params_json, tok_src, silence_frame, phoneme_rows):
        if not req.exists():
            raise FileNotFoundError(f"Missing export input: {req}")

    stage_dir = pathlib.Path(f"/tmp/lm_export_{prefix}_{outtype}")
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(str(model_pth), str(stage_dir / "model.pth"))
    os.symlink(str(params_json), str(stage_dir / "params.json"))
    os.symlink(str(tok_src), str(stage_dir / "tokenizer"))

    out_dir.mkdir(parents=True, exist_ok=True)
    out_gguf = out_dir / f"{prefix}-{outtype}.gguf"
    if out_gguf.exists():
        out_gguf.unlink()

    cmd = [
        sys.executable,
        "/opt/ZONOS3-Mini/tools/convert_gguf.py",
        "lm",
        str(stage_dir),
        "--outtype",
        outtype,
        "--silence-frame",
        str(silence_frame),
        "--phoneme-rows",
        str(phoneme_rows),
        "-o",
        str(out_gguf),
    ]
    print(f"[export] cmd={' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd="/opt/ZONOS3-Mini", capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout[-2000:], flush=True)
    if proc.stderr:
        print(proc.stderr[-2000:], flush=True)
    shutil.rmtree(stage_dir, ignore_errors=True)
    if proc.returncode != 0 or not out_gguf.is_file():
        raise RuntimeError(f"convert_gguf.py failed (rc={proc.returncode}) for {prefix}-{outtype}")

    size_mb = out_gguf.stat().st_size / (1024 * 1024)
    sha = _sha256(out_gguf)
    print(f"[export] OK {out_gguf.name} ({size_mb:.2f} MB) sha256={sha} in {time.monotonic()-t0:.1f}s", flush=True)
    return {
        "filename": out_gguf.name,
        "outtype": outtype,
        "size_mb": round(size_mb, 2),
        "sha256": sha,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def _run_finetune(
    *,
    stage_tag: str,
    ckpt_name: str,
    toml_text: str,
    base_model: pathlib.Path,
    data_paths: list[pathlib.Path],
    run_dir: pathlib.Path,
    gpu_name: str,
    cap: tuple[int, int],
) -> dict[str, Any]:
    t0 = time.monotonic()
    recipe_path = pathlib.Path(f"/tmp/{stage_tag}.toml")
    recipe_path.write_text(toml_text, encoding="utf-8")
    ckpt_dir = run_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "torchrun",
        "--standalone",
        "--nproc-per-node=1",
        "/opt/ZONOS3_finetuning/finetune.py",
        "--config",
        str(recipe_path),
        "--base-model",
        str(base_model),
        "--data",
        *[str(p) for p in data_paths],
        "--output",
        str(ckpt_dir),
    ]
    print(f"[{stage_tag}] cmd={' '.join(cmd)}", flush=True)

    proc = subprocess.Popen(
        cmd,
        cwd="/opt/ZONOS3_finetuning",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    nan_streak = 0
    grad_nonfinite = False
    tail_lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        tail_lines.append(line.rstrip())
        if len(tail_lines) > 100:
            tail_lines.pop(0)
        m_loss = re.search(r"\bloss=([0-9eE.+\-naninf]+)", line)
        if m_loss:
            try:
                val = float(m_loss.group(1))
                nan_streak = (nan_streak + 1) if not math.isfinite(val) else 0
            except ValueError:
                nan_streak += 1
            if nan_streak >= MAX_NAN_STREAK:
                proc.terminate()
                raise RuntimeError(f"KILL-SWITCH: {nan_streak}x consecutive NaN/Inf loss in {ckpt_name}")
        m_gn = re.search(r"\bgrad_norm=([0-9eE.+\-naninf]+)", line)
        if m_gn:
            try:
                gn = float(m_gn.group(1))
                if not math.isfinite(gn):
                    grad_nonfinite = True
                    print(f"[{stage_tag}] WARNING non-finite grad_norm={gn}", flush=True)
                elif gn > MAX_GRAD_NORM:
                    print(f"[{stage_tag}] WARNING grad_norm={gn} > {MAX_GRAD_NORM}", flush=True)
            except ValueError:
                grad_nonfinite = True

    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(
            f"torchrun failed (rc={rc}) for {ckpt_name}; tail:\n" + "\n".join(tail_lines[-25:])
        )

    model_pth = ckpt_dir / "model.pth"
    params_json = ckpt_dir / "params.json"
    if not (model_pth.is_file() and params_json.is_file()):
        raise RuntimeError(f"Missing merged model.pth/params.json in {ckpt_dir}")

    metrics_rows: list[dict[str, Any]] = []
    metrics_path = run_dir / "metrics.jsonl"
    if metrics_path.is_file():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                metrics_rows.append(json.loads(line))
    val_points = [
        {
            "step": m.get("step"),
            "train": round(float(m["training_loss"]), 4) if m.get("training_loss") is not None else None,
            "val": round(float(m["validation_loss"]), 4),
        }
        for m in metrics_rows
        if "validation_loss" in m and m.get("validation_loss") is not None
    ]
    train_losses = [float(m["training_loss"]) for m in metrics_rows if m.get("training_loss") is not None]
    best_val = min(val_points, key=lambda x: x["val"]) if val_points else None
    step0_val = next((p["val"] for p in val_points if p.get("step") == 0), None)
    elapsed = time.monotonic() - t0
    return {
        "schema": "voiceai.train_report/2",
        "stage": stage_tag,
        "ckpt_name": ckpt_name,
        "base_model": str(base_model),
        "datasets": [p.name for p in data_paths],
        "gpu": gpu_name,
        "compute_capability": list(cap),
        "steps_logged": len(train_losses),
        "metrics_rows_total": len(metrics_rows),
        "step0_val_loss": step0_val,
        "first_train_loss": round(train_losses[0], 4) if train_losses else None,
        "last_train_loss": round(train_losses[-1], 4) if train_losses else None,
        "min_train_loss": round(min(train_losses), 4) if train_losses else None,
        "best_val": best_val,
        "val_curve": val_points,
        "grad_nonfinite_seen": grad_nonfinite,
        "model_pth_mb": round(model_pth.stat().st_size / (1024 * 1024), 2),
        "train_elapsed_s": round(elapsed, 1),
        "est_a100_usd": round((elapsed / 3600.0) * A100_LARGE_HOURLY_USD, 3),
    }


def _export_and_upload_stage(
    api: Any,
    *,
    prefix: str,
    run_dir: pathlib.Path,
    base_model: pathlib.Path,
    mini_root: pathlib.Path,
    exports_dir: pathlib.Path,
    summary: dict[str, Any],
) -> dict[str, Any]:
    ckpt_dir = run_dir / "checkpoint"
    model_pth = ckpt_dir / "model.pth"
    params_json = ckpt_dir / "params.json"
    metrics_jsonl = run_dir / "metrics.jsonl"

    st_path = exports_dir / f"{prefix}-model.safetensors"
    st_info = _save_safetensors(model_pth, st_path)
    gguf_mix = _export_gguf(ckpt_dir, base_model, mini_root, exports_dir, prefix, "q4_0-exp-q8_0-mix")
    gguf_q8 = _export_gguf(ckpt_dir, base_model, mini_root, exports_dir, prefix, "q8_0")

    summary["exports"] = {
        "safetensors": st_info,
        "gguf_mix": gguf_mix,
        "gguf_q8": gguf_q8,
    }
    summary_path = run_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    remote_base = f"checkpoints/{prefix}"
    _upload_file(api, st_path, f"{remote_base}/model.safetensors", f"upload {prefix} model.safetensors")
    _upload_file(api, params_json, f"{remote_base}/params.json", f"upload {prefix} params.json")
    if metrics_jsonl.is_file():
        _upload_file(api, metrics_jsonl, f"{remote_base}/metrics.jsonl", f"upload {prefix} metrics.jsonl")
    _upload_file(api, exports_dir / gguf_mix["filename"], f"{remote_base}/{gguf_mix['filename']}", f"upload {gguf_mix['filename']}")
    _upload_file(api, exports_dir / gguf_q8["filename"], f"{remote_base}/{gguf_q8['filename']}", f"upload {gguf_q8['filename']}")
    _upload_file(api, summary_path, f"{remote_base}/train_summary.json", f"mark {prefix} complete")

    # Clean large export files once safely uploaded
    for p in (st_path, exports_dir / gguf_mix["filename"], exports_dir / gguf_q8["filename"]):
        p.unlink(missing_ok=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--staging-dir", default="/staging")
    args = p.parse_args()

    import torch
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    t_boot = time.monotonic()
    cap = torch.cuda.get_device_capability(0)
    gpu_name = torch.cuda.get_device_name(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(
        f"[hf-train] gpu={gpu_name} compute_capability={cap} "
        f"vram_free={free_b/1024**3:.1f}/{total_b/1024**3:.1f} GiB",
        flush=True,
    )
    # Council Kill-Switch #3: block Hopper sm_90 FLA Triton GDN backward bug
    if cap == (9, 0):
        raise RuntimeError(
            f"KILL-SWITCH 3: Refusing to run ZONOS3_finetuning on Hopper {gpu_name} (sm_90)!"
        )

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    token = os.environ.get("HF_TOKEN") or None
    if not token:
        raise RuntimeError("HF_TOKEN secret is required to upload checkpoints to private repo.")
    api = HfApi(token=token)
    remote_files = set(api.list_repo_files(repo_id=STAGING_REPO, repo_type="dataset"))
    staging = pathlib.Path(args.staging_dir)

    # Download base Zyphra/ZONOS3-Mini (LM + registries)
    mini_root = pathlib.Path("/tmp/zonos3_mini")
    base_model = mini_root / "lm" / "zonos3_mini"
    if not (base_model / "model.pth").is_file() or not (base_model / "params.json").is_file():
        print("[hf-train] downloading Zyphra/ZONOS3-Mini lm + registries...", flush=True)
        snapshot_download(
            repo_id=MINI_REPO,
            allow_patterns=["lm/zonos3_mini/*", "registries/*"],
            local_dir=str(mini_root),
        )
    print(f"[hf-train] base Mini ready at {base_model}", flush=True)

    # Stage datasets onto local NVMe
    data_dir = pathlib.Path("/tmp/data")
    pt_s1 = _stage_file(staging, "stage1/stage1_pilot_v1.pt", data_dir / "stage1_pilot_v1.pt", token)
    pt_exp = _stage_file(staging, "v1/v1_expansion.pt", data_dir / "v1_expansion.pt", token)
    pt_pol = _stage_file(staging, "v1/v1_polish_eoa.pt", data_dir / "v1_polish_eoa.pt", token)

    exports_dir = pathlib.Path("/tmp/exports")
    s2a_run_dir = pathlib.Path("/tmp/ckpts/v1_s2a")
    s2a_ckpt_dir = s2a_run_dir / "checkpoint"
    s2b_run_dir = pathlib.Path("/tmp/ckpts/v1_s2b")

    # --- Stage 2A: v1_s2a_muon_2400 ---
    if "checkpoints/v1_s2a/train_summary.json" in remote_files:
        print("[s2a] checkpoints/v1_s2a/train_summary.json exists; resuming from uploaded safetensors", flush=True)
        s2a_ckpt_dir.mkdir(parents=True, exist_ok=True)
        if not (s2a_ckpt_dir / "model.pth").is_file():
            from safetensors.torch import load_file

            st_dl = hf_hub_download(repo_id=STAGING_REPO, filename="checkpoints/v1_s2a/model.safetensors", repo_type="dataset", token=token)
            params_dl = hf_hub_download(repo_id=STAGING_REPO, filename="checkpoints/v1_s2a/params.json", repo_type="dataset", token=token)
            shutil.copy2(params_dl, s2a_ckpt_dir / "params.json")
            torch.save(load_file(st_dl, device="cpu"), s2a_ckpt_dir / "model.pth")
        _ensure_base_symlinks(s2a_ckpt_dir, base_model)
    else:
        s2a_summary = _run_finetune(
            stage_tag="v1_s2a",
            ckpt_name="v1_s2a_muon_2400",
            toml_text=S2A_TOML,
            base_model=base_model,
            data_paths=[pt_s1, pt_exp],
            run_dir=s2a_run_dir,
            gpu_name=gpu_name,
            cap=cap,
        )
        _ensure_base_symlinks(s2a_ckpt_dir, base_model)
        _export_and_upload_stage(
            api,
            prefix="v1_s2a",
            run_dir=s2a_run_dir,
            base_model=base_model,
            mini_root=mini_root,
            exports_dir=exports_dir,
            summary=s2a_summary,
        )

    # --- Stage 2B: v1_s2b_eoa_anneal_350 ---
    if "checkpoints/v1_s2b/train_summary.json" in remote_files:
        print("[s2b] checkpoints/v1_s2b/train_summary.json already exists; skipping Stage 2B", flush=True)
    else:
        s2b_summary = _run_finetune(
            stage_tag="v1_s2b",
            ckpt_name="v1_s2b_eoa_anneal_350",
            toml_text=S2B_TOML,
            base_model=s2a_ckpt_dir,
            data_paths=[pt_pol],
            run_dir=s2b_run_dir,
            gpu_name=gpu_name,
            cap=cap,
        )
        _export_and_upload_stage(
            api,
            prefix="v1_s2b",
            run_dir=s2b_run_dir,
            base_model=base_model,
            mini_root=mini_root,
            exports_dir=exports_dir,
            summary=s2b_summary,
        )

    elapsed = time.monotonic() - t_boot
    print(f"[hf-train] ALL DONE in {elapsed:.1f}s (est A100-large ${(elapsed/3600.0)*A100_LARGE_HOURLY_USD:.2f})", flush=True)


if __name__ == "__main__":
    main()
