"""Thin Modal L40S runner for `distill/hf_v15_qc_pack.py`.

Used because the expiring HF Jobs coupon balance fell below the $1.65 safety floor for
running full 26,250-clip QC+Pack on HF L40S without risking a mid-job billing cutoff.
Downloads raw shards & anchors directly from `${ZONOS3_STAGING_REPO}`, runs the
exact `hf_v15_qc_pack.py` pipeline on Modal L40S (`~$1.40` from Modal grant), persists
`v15_synth_balanced.pt` to Modal Vol `/vol/processed/v15_synth_balanced.pt`, AND mirrors
`v15/{v15_qc_report.json, v15_pack_report.json, v15_synth_balanced.pt}` back to HF staging.

Usage:
    uvx --from modal modal run distill/modal_v15_qc_pack.py
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import time
from typing import Any

import modal

APP_NAME = "voiceai-zonos3-v15-qc-pack"
VOLUME_NAME = "zonos3-distill-vol"
VOL_PATH = "/vol"
STAGING_REPO = os.environ.get("ZONOS3_STAGING_REPO", "")

vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

qc_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libsndfile1", "ffmpeg", "build-essential")
    .run_commands(
        "pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 "
        "torch==2.9.1 torchaudio==2.9.1",
        "pip install --no-cache-dir "
        "faster-whisper==1.2.1 onnxruntime soundfile soxr 'numpy<2.5' 'scipy>=1.14' "
        "jiwer nvidia-cublas-cu12 nvidia-cudnn-cu12 'huggingface_hub>=0.36' hf-transfer "
        "'tokenizers>=0.21,<1.0' 'transformers>=4.48' 'safetensors' pyyaml omegaconf einops",
        "pip install --no-cache-dir --no-deps "
        "'zonos3 @ git+https://github.com/Zyphra/ZONOS3-Mini.git#subdirectory=model'",
        "git clone --depth 1 https://github.com/Zyphra/ZONOS3_finetuning.git /opt/ZONOS3_finetuning",
        "pip install --no-cache-dir 'tokenizers>=0.21,<1.0'",
    )
)

app = modal.App(APP_NAME)


@app.function(
    image=qc_image,
    gpu="L40S",
    cpu=8,
    memory=32768,
    timeout=5400,
    volumes={VOL_PATH: vol},
)
def run_v15_qc_pack(hf_token: str) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download, snapshot_download

    t0 = time.monotonic()
    os.environ["HF_TOKEN"] = hf_token
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    # Stage small metadata files (refs/, eval/wespeaker.onnx, script)
    staging = pathlib.Path("/tmp/staging")
    snapshot_download(
        repo_id=STAGING_REPO,
        repo_type="dataset",
        token=hf_token,
        local_dir=str(staging),
        allow_patterns=["refs/*", "eval/wespeaker.onnx", "scripts/hf_v15_qc_pack.py"],
    )
    script_p = staging / "scripts" / "hf_v15_qc_pack.py"
    if not script_p.is_file():
        script_p = pathlib.Path(
            hf_hub_download(repo_id=STAGING_REPO, filename="scripts/hf_v15_qc_pack.py", repo_type="dataset", token=hf_token)
        )

    print(f"[modal-v15-qc] executing {script_p}...", flush=True)
    proc = subprocess.run(
        ["python", "-u", str(script_p), "--staging-dir", str(staging), "--whisper-workers", "6"],
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"hf_v15_qc_pack.py failed with rc={proc.returncode}")

    out_dir = pathlib.Path("/tmp/v15_out")
    dst_pt = pathlib.Path(VOL_PATH) / "processed" / "v15_synth_balanced.pt"
    dst_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_dir / "v15_synth_balanced.pt", dst_pt)
    vol.commit()

    qc_rep = json.loads((out_dir / "v15_qc_report.json").read_text(encoding="utf-8"))
    pack_rep = json.loads((out_dir / "v15_pack_report.json").read_text(encoding="utf-8"))
    print(f"[modal-v15-qc] DONE in {time.monotonic()-t0:.1f}s -> persisted {dst_pt}", flush=True)
    return {"qc_report": qc_rep, "pack_report": pack_rep, "total_elapsed_s": round(time.monotonic() - t0, 1)}


@app.local_entrypoint()
def main() -> None:
    tok = (pathlib.Path.home() / ".cache" / "huggingface" / "token").read_text(encoding="utf-8").strip()
    res = run_v15_qc_pack.remote(hf_token=tok)
    pathlib.Path("benchmarks/results/v15_qc_report.json").write_text(json.dumps(res["qc_report"], indent=2) + "\n", encoding="utf-8")
    pathlib.Path("benchmarks/results/v15_pack_report.json").write_text(json.dumps(res["pack_report"], indent=2) + "\n", encoding="utf-8")
    print(f"[local] saved v15_qc_report.json & v15_pack_report.json (elapsed={res['total_elapsed_s']}s)")
