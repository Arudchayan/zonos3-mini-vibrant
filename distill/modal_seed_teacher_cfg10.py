"""Modal H100 Seed-TTS-eval EN 61B Teacher `reference_cfg=1.0` Ablation.

Reuses the cached `/vol/weights/ZONOS3-Small` q8 weights and `/vol/quack_cache` on
`zonos3-distill-vol` (zero HF coupon spent; runs on Modal grant).

Local preparation + launch:
    uv run python distill/modal_seed_teacher_cfg10.py --pack-only
    uvx --from modal modal volume put --force zonos3-distill-vol \
        <local_inputs_tar> /eval_v1_bundle/seed_cfg10_inputs.tar
    uvx --from modal modal run distill/modal_seed_teacher_cfg10.py
"""
from __future__ import annotations

import argparse
import json
import pathlib
import tarfile
import tempfile
import threading
import time
from typing import Any

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
SOTA_MANIFEST = ROOT_DIR / "data" / "voice_lab" / "eval_v1_runs" / "sota_public" / "manifest.json"
DEFAULT_INPUTS_TAR = ROOT_DIR / "data" / "voice_lab" / "eval_v1_runs" / "sota_public" / "seed_cfg10_inputs.tar"
LOCAL_OUT_DIR = ROOT_DIR / "data" / "voice_lab" / "eval_v1_runs" / "sota_public" / "teacher_61b_cfg10"
H100_HOURLY_USD = 3.95
EXPECTED_SEED_COUNT = 200


def pack_seed_inputs(out_tar: pathlib.Path = DEFAULT_INPUTS_TAR) -> dict[str, Any]:
    """Pack the exact 200 Seed-TTS-eval EN prompts + refs + transcripts."""
    from huggingface_hub import hf_hub_download

    meta_p = hf_hub_download("zhaochenyang20/seed-tts-eval", "en/meta.lst", repo_type="dataset")
    seed_transcripts: dict[str, str] = {}
    for line in pathlib.Path(meta_p).read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("|")
        if len(parts) >= 4:
            seed_transcripts[parts[0]] = parts[1].strip()

    manifest = json.loads(SOTA_MANIFEST.read_text(encoding="utf-8"))
    seed_rows = [e for e in manifest["entries"] if e["suite"] == "seed_tts_en" and e["engine"] == "stock"]
    if len(seed_rows) != EXPECTED_SEED_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_SEED_COUNT} seed_tts_en stock rows, got {len(seed_rows)}")

    prompts = []
    refs_manifest: dict[str, dict[str, Any]] = {}
    ref_files: list[tuple[pathlib.Path, str]] = []
    for e in seed_rows:
        ak = e["anchor_key"]
        wav_p = ROOT_DIR / e["ref_wav"]
        if not wav_p.is_file():
            raise FileNotFoundError(f"Missing Seed-TTS ref WAV: {wav_p}")
        tar_rel = f"refs/seed_en/{ak}.wav"
        if ak not in refs_manifest:
            refs_manifest[ak] = {
                "ref_key": ak,
                "tar_path": tar_rel,
                "transcript": seed_transcripts[ak],
            }
            ref_files.append((wav_p, tar_rel))
        prompts.append({
            "id": e["id"],
            "suite": "seed_tts_en",
            "category": e.get("category", "seed_en"),
            "ref_key": ak,
            "text": e["text"],
            "plain_text": e["plain_text"],
        })

    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tp = pathlib.Path(td)
        (tp / "prompts.json").write_text(json.dumps(prompts, indent=2) + "\n", encoding="utf-8")
        (tp / "refs_manifest.json").write_text(json.dumps(refs_manifest, indent=2) + "\n", encoding="utf-8")
        with tarfile.open(out_tar, "w") as tf:
            tf.add(tp / "prompts.json", arcname="prompts.json")
            tf.add(tp / "refs_manifest.json", arcname="refs_manifest.json")
            for wp, arc in ref_files:
                tf.add(wp, arcname=arc)
    info = {"prompts": len(prompts), "refs": len(ref_files), "tar_bytes": out_tar.stat().st_size, "path": str(out_tar)}
    print(f"[pack-seed-cfg10] {info}", flush=True)
    return info


try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

if modal is not None:
    VOL_NAME = "zonos3-distill-vol"
    vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
    app = modal.App("voiceai-zonos3-seed-cfg10")

    # Exact cached h100_image recipe from distill/modal_teacher.py
    h100_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git", "ffmpeg", "libsndfile1")
        .env({"QUACK_CACHE_DIR": "/vol/quack_cache", "HF_HOME": "/vol/hf_cache"})
        .pip_install(
            "torch==2.11.0",
            extra_index_url="https://download.pytorch.org/whl/cu128",
        )
        .pip_install(
            "soundfile",
            "numpy",
            "huggingface_hub>=0.28",
            "zonos3[server] @ git+https://github.com/Zyphra/ZONOS3-Small",
            extra_index_url="https://download.pytorch.org/whl/cu128",
        )
    )

    @app.function(
        image=h100_image,
        gpu="H100",
        cpu=8,
        memory=65536,
        timeout=600,
        retries=0,
        max_containers=1,
        scaledown_window=60,
        volumes={"/vol": vol},
    )
    def run_seed_cfg10(reference_cfg: float = 1.0, max_streams: int = 16) -> dict[str, Any]:
        import numpy as np
        import soundfile as sf
        import torch
        from zonos3.engine import Audio, Done, Engine

        t0 = time.monotonic()
        marker = pathlib.Path("/vol/weights/volume_ready.marker")
        if not marker.is_file():
            raise RuntimeError("Missing /vol/weights/volume_ready.marker on Modal volume!")
        base_w = pathlib.Path("/vol/weights/ZONOS3-Small")
        zdir = base_w / "zonos3" if (base_w / "zonos3" / "config.json").is_file() else base_w
        if not (zdir / "config.json").is_file():
            raise RuntimeError(f"Could not find config.json under {base_w}")

        inputs_tar = pathlib.Path("/vol/eval_v1_bundle/seed_cfg10_inputs.tar")
        if not inputs_tar.is_file():
            raise FileNotFoundError(f"Missing {inputs_tar} on Modal volume!")

        work = pathlib.Path("/tmp/seed_cfg10")
        in_dir = work / "inputs"
        wav_dir = work / "wavs"
        in_dir.mkdir(parents=True, exist_ok=True)
        wav_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(inputs_tar, "r") as tf:
            tf.extractall(in_dir)

        prompts = json.loads((in_dir / "prompts.json").read_text(encoding="utf-8"))
        refs_manifest = json.loads((in_dir / "refs_manifest.json").read_text(encoding="utf-8"))
        assert len(prompts) == EXPECTED_SEED_COUNT, f"Expected {EXPECTED_SEED_COUNT}, got {len(prompts)}"
        print(f"[seed-cfg10] GPU={torch.cuda.get_device_name(0)} zdir={zdir} prompts={len(prompts)} cfg={reference_cfg}", flush=True)

        t_load = time.monotonic()
        engine = Engine.load(str(zdir), devices=(0,), precision="q8", max_streams=max_streams, warmup=True)
        print(f"[seed-cfg10] Engine loaded in {time.monotonic()-t_load:.1f}s", flush=True)

        t_reg = time.monotonic()
        voices: dict[str, Any] = {}
        for rk, info in sorted(refs_manifest.items()):
            w, sr = sf.read(str(in_dir / info["tar_path"]), dtype="float32")
            if w.ndim == 2:
                w = w.mean(axis=1)
            v_obj = engine.voice(torch.from_numpy(w), int(sr), transcript=info.get("transcript") or None)
            engine.register_voice(rk, v_obj)
            voices[rk] = v_obj
        print(f"[seed-cfg10] registered {len(voices)} voices in {time.monotonic()-t_reg:.1f}s", flush=True)

        lock = threading.Lock()
        results: dict[str, dict[str, Any]] = {}
        empties = 0
        errors = 0
        audio_s_total = 0.0
        t_synth = time.monotonic()

        def _worker(row: dict[str, Any]) -> None:
            nonlocal empties, errors, audio_s_total
            pid = row["id"]
            rk = row["ref_key"]
            v_obj = voices[rk]
            last_err = None
            for attempt in range(3):
                try:
                    stream = engine.speak(
                        row["text"],
                        voices=[v_obj],
                        instructions=None,
                        pauses=True,
                        language="en",
                        reference_cfg=float(reference_cfg),
                    )
                    parts = []
                    finish_reason = "unknown"
                    for ev in stream:
                        if isinstance(ev, Audio):
                            parts.append(ev.pcm.detach().cpu().float().numpy().reshape(-1))
                        elif isinstance(ev, Done):
                            finish_reason = str(ev.finish_reason)
                    audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
                    dur_s = round(audio.size / 44100.0, 4)
                    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
                    is_empty = bool(audio.size == 0 or peak < 0.001)
                    if is_empty and attempt < 2:
                        last_err = f"empty(dur={dur_s},peak={peak:.6f})"
                        continue
                    sf.write(wav_dir / f"{pid}.wav", np.clip(audio, -1.0, 1.0), 44100, subtype="PCM_16")
                    with lock:
                        if is_empty:
                            empties += 1
                        audio_s_total += dur_s
                        results[pid] = {
                            "key": f"teacher_61b_cfg10::{pid}",
                            "arm": "teacher_61b_cfg10",
                            "item_id": pid,
                            "speaker_id": rk,
                            "plain_text": row["plain_text"],
                            "wav_tar": f"wavs/{pid}.wav",
                            "ref_tar": refs_manifest[rk]["tar_path"],
                            "dur_s": dur_s,
                            "peak": round(peak, 5),
                            "empty": is_empty,
                            "finish_reason": finish_reason,
                            "attempts": attempt + 1,
                        }
                    return
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
            with lock:
                errors += 1
                results[pid] = {
                    "key": f"teacher_61b_cfg10::{pid}",
                    "arm": "teacher_61b_cfg10",
                    "item_id": pid,
                    "speaker_id": rk,
                    "plain_text": row["plain_text"],
                    "wav_tar": f"wavs/{pid}.wav",
                    "ref_tar": refs_manifest[rk]["tar_path"],
                    "dur_s": 0.0,
                    "peak": 0.0,
                    "empty": True,
                    "error": last_err,
                }

        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=max_streams) as ex:
            list(ex.map(_worker, prompts))

        synth_s = time.monotonic() - t_synth
        entries = [results[r["id"]] for r in prompts]
        out_manifest = {
            "schema": "voiceai.seed_teacher_cfg10/1",
            "reference_cfg": float(reference_cfg),
            "n_expected": len(prompts),
            "n_completed": len(entries),
            "n_empty": empties,
            "n_errors": errors,
            "audio_s_total": round(audio_s_total, 2),
            "synth_s": round(synth_s, 2),
            "entries": entries,
        }
        (work / "manifest.json").write_text(json.dumps(out_manifest, indent=2) + "\n", encoding="utf-8")

        out_tar = pathlib.Path("/vol/eval_v1_bundle/seed_teacher_cfg10.tar")
        out_tar.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out_tar, "w") as tf:
            tf.add(work / "manifest.json", arcname="manifest.json")
            for wp in sorted(wav_dir.glob("*.wav")):
                tf.add(wp, arcname=f"wavs/{wp.name}")
            for rk, info in sorted(refs_manifest.items()):
                tf.add(in_dir / info["tar_path"], arcname=info["tar_path"])
        vol.commit()

        total_s = time.monotonic() - t0
        summary = {
            "schema": "voiceai.seed_teacher_cfg10_summary/1",
            "reference_cfg": float(reference_cfg),
            "n_completed": len(entries),
            "n_empty": empties,
            "n_errors": errors,
            "audio_s_total": round(audio_s_total, 2),
            "synth_s": round(synth_s, 2),
            "total_s": round(total_s, 2),
            "tar_bytes": out_tar.stat().st_size,
            "est_modal_h100_usd": round((total_s / 3600.0) * H100_HOURLY_USD, 4),
        }
        print(f"[seed-cfg10] DONE: {summary}", flush=True)
        return summary

    @app.local_entrypoint()
    def main(reference_cfg: float = 1.0, max_streams: int = 16) -> None:
        res = run_seed_cfg10.remote(reference_cfg=reference_cfg, max_streams=max_streams)
        out_p = ROOT_DIR / "benchmarks" / "results" / "seed_cfg10_synth_summary.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"[local] wrote {out_p}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack-only", action="store_true")
    p.add_argument("--out-tar", type=pathlib.Path, default=DEFAULT_INPUTS_TAR)
    args = p.parse_args()
    if args.pack_only:
        pack_seed_inputs(args.out_tar)
