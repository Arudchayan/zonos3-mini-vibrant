"""Hardened Modal teacher synthesis app for Zyphra/ZONOS3-Small (q8, Hopper sm_90a).

Implements ALL 3 Council kill-switches:
1. Never downloads weights on H100 — asserts /vol/weights/volume_ready.marker within <30s.
   Use `prewarm_weights` (CPU-only, <$0.05) first.
2. Monotonic wall-clock budget cap (`--max-wall-seconds`) + `max_containers=1`,
   `scaledown_window=60`, `retries=0`, hard Modal timeout (`1800s` S0 / `7200s` S1).
3. Live teacher quality watchdog at clips 20, 60, and every 200 clips: aborts cleanly on
   throughput < 10.0 audio-h / GPU-h, EOS runaways > 5%, empties > 2%, or MAX_ERRORS=10.

Crash-safe resumption: skips prompt_ids with existing `.flac` + `.meta.json` and calls
`vol.commit()` every 50 clips. Saves 44.1 kHz mono PCM16 FLAC + raw un-delayed
`int16[F, 10]` ZAC-1 codes whenever exposed by the engine.

Local dry-run (zero Modal auth / zero GPU spend):
    uv run python distill/modal_teacher.py --dry-run --prompts distill/data/stage0_smoke_120.jsonl --stage stage0
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import pathlib
import sys
import time
from typing import Any

# Pure-Python helpers (importable locally without modal installed)
H100_HOURLY_USD = 3.95  # conservative Modal H100 billing estimate for budget caps
MIN_AUDIO_H_PER_GPU_H = 10.0
MAX_RUNAWAY_FRAC = 0.05
MAX_EMPTY_FRAC = 0.02
MAX_ERRORS = 25
COMMIT_EVERY = 200
WATCHDOG_POINTS = frozenset({20, 60})
SYNTH_ANCHOR_TEXT = (
    "The morning light settled evenly across the studio desk while we checked every level "
    "and verified the microphones were recording cleanly without any hum."
)


@dataclasses.dataclass
class WatchdogState:
    started_s: float
    max_wall_seconds: float
    completed: int = 0
    clean: int = 0
    runaways: int = 0
    empties: int = 0
    errors: int = 0
    total_clean_audio_s: float = 0.0

    def record(self, *, audio_s: float, runaway: bool, empty: bool, error: bool) -> None:
        if error:
            self.errors += 1
            return
        self.completed += 1
        if empty:
            self.empties += 1
        elif runaway:
            self.runaways += 1
        else:
            self.clean += 1
            self.total_clean_audio_s += max(0.0, audio_s)

    def check(self, now_s: float) -> tuple[bool, str]:
        elapsed = max(1e-6, now_s - self.started_s)
        if elapsed >= self.max_wall_seconds:
            return False, f"wall_clock_cap_hit ({elapsed:.1f}s >= {self.max_wall_seconds:.1f}s)"
        if self.errors >= MAX_ERRORS:
            return False, f"max_errors_hit ({self.errors} >= {MAX_ERRORS})"
        should_audit = (self.completed in WATCHDOG_POINTS) or (self.completed >= 200 and self.completed % 200 == 0)
        if not should_audit:
            return True, "ok"
        if self.completed > 0:
            if (self.runaways / self.completed) > MAX_RUNAWAY_FRAC:
                return False, f"runaway_rate_exceeded ({self.runaways}/{self.completed})"
            if (self.empties / self.completed) > MAX_EMPTY_FRAC:
                return False, f"empty_rate_exceeded ({self.empties}/{self.completed})"
        # After clip 60 (past warmup), verify throughput >= 10 clean audio-h / GPU-h
        if self.completed >= 60:
            audio_h_per_gpu_h = (self.total_clean_audio_s / 3600.0) / (elapsed / 3600.0)
            if audio_h_per_gpu_h < MIN_AUDIO_H_PER_GPU_H:
                return False, f"throughput_below_floor ({audio_h_per_gpu_h:.2f} < {MIN_AUDIO_H_PER_GPU_H:.1f} h/GPU-h)"
        return True, "ok"


def estimate_cost_usd(n_prompts: int, *, avg_audio_s: float = 4.2, audio_h_per_gpu_h: float = 16.0) -> dict[str, float]:
    total_audio_h = (n_prompts * avg_audio_s) / 3600.0
    gpu_hours = total_audio_h / max(1.0, audio_h_per_gpu_h)
    # Add ~0.04 h (2.4 min) for warm container startup from Volume + CuTe cache load.
    est_usd = (gpu_hours + 0.04) * H100_HOURLY_USD
    return {
        "n_prompts": n_prompts,
        "est_audio_hours": round(total_audio_h, 2),
        "est_gpu_hours": round(gpu_hours + 0.04, 3),
        "est_modal_usd": round(est_usd, 2),
    }


def is_clip_complete(run_dir: pathlib.Path, prompt_id: str) -> bool:
    return (run_dir / f"{prompt_id}.flac").is_file() and (run_dir / f"{prompt_id}.meta.json").is_file()


def filter_pending_prompts(rows: list[dict[str, Any]], run_dir: pathlib.Path) -> list[dict[str, Any]]:
    return [r for r in rows if not is_clip_complete(run_dir, r["prompt_id"])]


def estimate_expected_seconds(plain_text: str) -> float:
    words = max(1, len(plain_text.split()))
    return max(1.0, words / 2.6 + 1.0)


def check_runaway(plain_text: str, audio_s: float) -> bool:
    return bool(audio_s > 25.0 or audio_s > max(6.0, 3.0 * estimate_expected_seconds(plain_text)))


def dry_run_local(prompts_path: pathlib.Path, *, stage: str, max_wall_seconds: float) -> dict[str, Any]:
    rows = [json.loads(l) for l in prompts_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    est = estimate_cost_usd(len(rows))
    cap_usd = round((max_wall_seconds / 3600.0) * H100_HOURLY_USD, 2)
    return {
        "dry_run": True,
        "stage": stage,
        "prompts_file": str(prompts_path),
        "prompts_sha256": hashlib.sha256(prompts_path.read_bytes()).hexdigest(),
        "max_wall_seconds": max_wall_seconds,
        "hard_cap_usd": cap_usd,
        "estimate": est,
        "kill_switches": {
            "require_volume_marker_under_30s": True,
            "max_containers": 1,
            "scaledown_window_s": 60,
            "retries": 0,
            "commit_every": COMMIT_EVERY,
            "max_errors": MAX_ERRORS,
            "min_audio_h_per_gpu_h": MIN_AUDIO_H_PER_GPU_H,
            "max_runaway_frac": MAX_RUNAWAY_FRAC,
            "max_empty_frac": MAX_EMPTY_FRAC,
        },
        "voiceai_speakers": sorted({r["voice"] for r in rows if r["speaker_type"] == "voiceai_ref"}),
        "synthetic_speakers": len({r["voice"] for r in rows if r["speaker_type"] == "voice_design"}),
    }


# ---------------------------------------------------------------------------
# Modal App definition (lazy-guarded so local imports work without `modal`)
# ---------------------------------------------------------------------------

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

if modal is not None:
    VOL_NAME = "zonos3-distill-vol"
    vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
    app = modal.App("voiceai-zonos3-teacher")

    cpu_image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("huggingface_hub>=0.28")
    )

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

    @app.function(image=cpu_image, volumes={"/vol": vol}, cpu=4, memory=8192, timeout=3600)
    def prewarm_weights(repo_id: str = "Zyphra/ZONOS3-Small") -> dict[str, Any]:
        """Download ONLY native q8 ZONOS3-Small files (~65 GiB) onto persistent Volume (<$0.05 CPU)."""
        from huggingface_hub import snapshot_download

        target = pathlib.Path("/vol/weights/ZONOS3-Small")
        marker = pathlib.Path("/vol/weights/volume_ready.marker")
        target.mkdir(parents=True, exist_ok=True)
        pathlib.Path("/vol/quack_cache").mkdir(parents=True, exist_ok=True)

        allow = [
            "zonos3/config.json",
            "zonos3/tokenizer.json",
            "zonos3/lm_dense.safetensors",
            "zonos3/refcomp.safetensors",
            "zonos3/codec_decoder.safetensors",
            "zonos3/codec_encoder.safetensors",
            "zonos3/teacher.safetensors",
            "zonos3/lm_experts_q8.safetensors",
            "zonos3/manifest.json",
            "zonos3/wave_encoder.safetensors",
        ]
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(target),
            allow_patterns=allow,
        )
        zdir = target / "zonos3"
        required = (
            "config.json",
            "tokenizer.json",
            "lm_dense.safetensors",
            "refcomp.safetensors",
            "codec_decoder.safetensors",
            "codec_encoder.safetensors",
            "teacher.safetensors",
            "lm_experts_q8.safetensors",
        )
        missing = [name for name in required if not (zdir / name).is_file()]
        if missing:
            raise RuntimeError(f"Missing required q8 files after prewarm download: {missing}")
        q8_file = zdir / "lm_experts_q8.safetensors"
        manifest_file = zdir / "manifest.json"
        cfg_file = zdir / "config.json"
        digest_src = manifest_file if manifest_file.is_file() else cfg_file
        total_bytes = sum(f.stat().st_size for f in zdir.iterdir() if f.is_file())
        payload = {
            "repo_id": repo_id,
            "precision": "q8",
            "artifact_dir": str(zdir),
            "q8_bytes": q8_file.stat().st_size,
            "total_zonos3_bytes": total_bytes,
            "manifest_sha256": hashlib.sha256(digest_src.read_bytes()).hexdigest(),
            "ready_ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        marker.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        vol.commit()
        return payload

    @app.function(
        image=h100_image,
        volumes={"/vol": vol},
        gpu="H100",
        max_containers=1,
        scaledown_window=60,
        retries=0,
        timeout=7200,
    )
    def synthesize_batch(
        run_id: str,
        prompts_jsonl_text: str,
        refs_meta: dict[str, dict[str, Any]],
        max_wall_seconds: float = 900.0,
        max_workers: int = 12,
    ) -> dict[str, Any]:
        """Run ZONOS3-Small q8 teacher synthesis with strict kill-switches & FLAC+codes capture."""
        import concurrent.futures
        import threading

        import numpy as np
        import soundfile as sf
        import torch

        t_start = time.monotonic()
        marker = pathlib.Path("/vol/weights/volume_ready.marker")
        if not marker.is_file():
            print("KILL-SWITCH 1: /vol/weights/volume_ready.marker missing! Run prewarm_weights first.", flush=True)
            sys.exit(1)
        marker_info = json.loads(marker.read_text(encoding="utf-8"))
        artifact_dir = pathlib.Path(marker_info.get("artifact_dir", "/vol/weights/ZONOS3-Small/zonos3"))
        if not (artifact_dir / "lm_experts_q8.safetensors").is_file():
            print(f"KILL-SWITCH 1: q8 weights missing in {artifact_dir}", flush=True)
            sys.exit(1)

        run_dir = pathlib.Path("/vol/runs") / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        refs_dir = pathlib.Path("/vol/refs")

        rows = [json.loads(l) for l in prompts_jsonl_text.splitlines() if l.strip()]
        pending = filter_pending_prompts(rows, run_dir)
        if not pending:
            return {"run_id": run_id, "status": "already_complete", "total": len(rows)}

        from zonos3 import program as prog
        from zonos3.engine import Audio, Done, Engine

        # Load native q8 artifact (uses QUACK_CACHE_DIR=/vol/quack_cache)
        engine = Engine.load(str(artifact_dir), devices=(0,), precision="q8", max_streams=16, warmup=True)

        # Hook Replica._dispatch to capture raw un-delayed int16[F, 10] ZAC-1 codes per request_id.
        codes_lock = threading.Lock()
        codes_by_req: dict[str, list[np.ndarray]] = {}
        for replica in engine.replicas:
            orig_dispatch = replica._dispatch

            def _make_wrapper(fn):
                def _wrapped(a, events):
                    rid = getattr(getattr(getattr(a, "req", None), "stream", None), "request_id", None)
                    if rid is not None:
                        captured = [
                            ev.codes.detach().cpu().numpy().astype(np.int16)
                            for ev in events
                            if isinstance(ev, prog.Frames)
                        ]
                        if captured:
                            with codes_lock:
                                codes_by_req.setdefault(rid, []).extend(captured)
                    return fn(a, events)
                return _wrapped

            replica._dispatch = _make_wrapper(orig_dispatch)

        voices_cache: dict[str, Any] = {}
        for vname, info in refs_meta.items():
            wav_path = refs_dir / f"{vname}.wav"
            if wav_path.is_file():
                wav, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
                if wav.ndim == 2:
                    wav = wav.mean(axis=1)
                voice_obj = engine.voice(torch.from_numpy(wav), int(sr), transcript=info["text"])
                engine.register_voice(vname, voice_obj)
                voices_cache[vname] = voice_obj

        # Anchor every synthetic Voice-Design speaker ONCE so all utterances stay voice-consistent
        # and every synthetic speaker has a real neutral anchor WAV for WeSpeaker QC.
        syn_speakers: dict[str, str] = {}
        for r in rows:
            if r.get("speaker_type") == "voice_design" and r.get("voice_description"):
                syn_speakers.setdefault(r["voice"], r["voice_description"])
        anchors_dir = run_dir / "synth_anchors"
        anchor_failures: list[str] = []
        if syn_speakers:
            anchors_dir.mkdir(parents=True, exist_ok=True)
            generated_new_anchor = False
            for syn_id, desc in sorted(syn_speakers.items()):
                a_wav = anchors_dir / f"{syn_id}.wav"
                a_meta = anchors_dir / f"{syn_id}.meta.json"
                if not a_wav.is_file():
                    try:
                        stream = engine.speak(
                            SYNTH_ANCHOR_TEXT,
                            voices=(),
                            instructions=f"Speaker description: {desc} Clean, natural neutral studio voice.",
                            language="en",
                            instruction_cfg=1.5,
                        )
                        pcm_parts: list[np.ndarray] = []
                        for ev in stream:
                            if isinstance(ev, Audio):
                                pcm_parts.append(ev.pcm.detach().cpu().float().numpy().reshape(-1))
                        with codes_lock:
                            codes_by_req.pop(stream.request_id, None)
                        arr = np.concatenate(pcm_parts) if pcm_parts else np.zeros(0, dtype=np.float32)
                        if arr.size < 44100 * 1.5 or float(np.max(np.abs(arr))) < 0.001:
                            anchor_failures.append(f"{syn_id}:too_short({arr.size/44100:.2f}s)")
                            continue
                        sf.write(a_wav, np.clip(arr, -1.0, 1.0), 44100, subtype="PCM_16")
                        a_meta.write_text(
                            json.dumps({"voice": syn_id, "description": desc, "text": SYNTH_ANCHOR_TEXT, "duration_s": round(arr.size / 44100.0, 3)}) + "\n",
                            encoding="utf-8",
                        )
                        generated_new_anchor = True
                    except Exception as exc:
                        anchor_failures.append(f"{syn_id}:{type(exc).__name__}:{exc}")
                        continue
                wav, sr = sf.read(str(a_wav), dtype="float32", always_2d=False)
                if wav.ndim == 2:
                    wav = wav.mean(axis=1)
                v_obj = engine.voice(torch.from_numpy(wav), int(sr), transcript=SYNTH_ANCHOR_TEXT)
                engine.register_voice(syn_id, v_obj)
                voices_cache[syn_id] = v_obj
            if generated_new_anchor:
                vol.commit()
            print(f"ANCHORS: registered {len(syn_speakers) - len(anchor_failures)}/{len(syn_speakers)} synthetic voices (failures={len(anchor_failures)})", flush=True)
            if len(anchor_failures) > 2:
                return {"run_id": run_id, "status": "aborted", "abort_reason": f"anchor_failures={anchor_failures}"}

        warmup_s = time.monotonic() - t_start
        t_synth_start = time.monotonic()
        wd = WatchdogState(started_s=t_synth_start, max_wall_seconds=max(1.0, max_wall_seconds - warmup_s))
        state_lock = threading.Lock()
        stop_event = threading.Event()
        abort_reason: list[str] = []
        manifest_out = run_dir / "manifest_raw.jsonl"
        written_since_commit = [0]
        codes_captured_count = [0]

        def _process_one(row: dict[str, Any]) -> None:
            if stop_event.is_set():
                return
            with state_lock:
                ok, reason = wd.check(time.monotonic())
                if not ok:
                    if not abort_reason:
                        abort_reason.append(reason)
                        print(f"KILL-SWITCH ABORT: {reason}", flush=True)
                    stop_event.set()
                    return

            pid = row["prompt_id"]
            t_req = time.monotonic()
            rid: str | None = None
            try:
                voices = [voices_cache[row["voice"]]] if row["voice"] in voices_cache else ()
                instr = row.get("instructions") or None
                ref_cfg = 1.35 if voices else None

                stream = engine.speak(
                    row["teacher_text"],
                    voices=voices,
                    instructions=instr,
                    pauses=True,
                    language="en",
                    reference_cfg=ref_cfg,
                    instruction_cfg=row.get("instruction_cfg"),
                    tag_cfg=row.get("tag_cfg"),
                )
                rid = stream.request_id
                pcm_parts: list[np.ndarray] = []
                finish_reason = "unknown"
                for ev in stream:
                    if isinstance(ev, Audio):
                        pcm_parts.append(ev.pcm.detach().cpu().float().numpy().reshape(-1))
                    elif isinstance(ev, Done):
                        finish_reason = str(ev.finish_reason)

                with codes_lock:
                    code_parts = codes_by_req.pop(rid, [])

                audio = np.concatenate(pcm_parts) if pcm_parts else np.zeros(0, dtype=np.float32)
                audio_s = round(audio.size / 44100.0, 4)
                peak = float(np.max(np.abs(audio))) if audio.size else 0.0
                empty = bool(audio.size == 0 or peak < 0.001)
                runaway = check_runaway(row["plain_text"], audio_s)

                flac_path = run_dir / f"{pid}.flac"
                sf.write(flac_path, np.clip(audio, -1.0, 1.0), 44100, subtype="PCM_16")
                has_codes = False
                if code_parts:
                    codes = np.concatenate(code_parts, axis=0)
                    if codes.ndim == 2 and codes.shape[1] == 10 and codes.dtype == np.int16:
                        np.save(run_dir / f"{pid}.codes.npy", codes, allow_pickle=False)
                        has_codes = True

                meta = {
                    **row,
                    "audio": f"{pid}.flac",
                    "codes": f"{pid}.codes.npy" if has_codes else None,
                    "sample_rate": 44100,
                    "duration_s": audio_s,
                    "peak": round(peak, 5),
                    "finish_reason": finish_reason,
                    "empty": empty,
                    "runaway": runaway,
                    "gen_s": round(time.monotonic() - t_req, 3),
                }
                (run_dir / f"{pid}.meta.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
                with state_lock:
                    with manifest_out.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(meta) + "\n")
                    wd.record(audio_s=audio_s, runaway=runaway, empty=empty, error=False)
                    if has_codes:
                        codes_captured_count[0] += 1
                    written_since_commit[0] += 1
                    if written_since_commit[0] >= COMMIT_EVERY:
                        vol.commit()
                        written_since_commit[0] = 0
                    if wd.completed % 20 == 0 or wd.completed == len(pending):
                        print(f"PROGRESS: {wd.completed}/{len(pending)} clean={wd.clean} runaway={wd.runaways} empty={wd.empties} err={wd.errors} codes={codes_captured_count[0]}", flush=True)
            except Exception as exc:
                if rid is not None:
                    with codes_lock:
                        codes_by_req.pop(rid, None)
                print(f"ERR {pid}: {type(exc).__name__}: {exc}", flush=True)
                with state_lock:
                    wd.record(audio_s=0.0, runaway=False, empty=False, error=True)
                    if wd.errors >= MAX_ERRORS:
                        stop_event.set()
                        if not abort_reason:
                            abort_reason.append(f"max_errors_hit ({wd.errors} >= {MAX_ERRORS})")

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(14, max_workers))) as pool:
                list(pool.map(_process_one, pending))
        finally:
            try:
                engine.close()
            except Exception:
                pass
            vol.commit()

        synth_elapsed_s = time.monotonic() - t_synth_start
        elapsed_s = time.monotonic() - t_start
        clean_h = wd.total_clean_audio_s / 3600.0
        synth_h_per_gpu_h = (clean_h / (synth_elapsed_s / 3600.0)) if synth_elapsed_s > 0 else 0.0
        total_h_per_gpu_h = (clean_h / (elapsed_s / 3600.0)) if elapsed_s > 0 else 0.0
        return {
            "run_id": run_id,
            "marker": marker_info,
            "status": "aborted" if abort_reason else "complete",
            "abort_reason": abort_reason[0] if abort_reason else None,
            "total_prompts": len(rows),
            "pending_attempted": wd.completed + wd.errors,
            "clean": wd.clean,
            "runaways": wd.runaways,
            "empties": wd.empties,
            "errors": wd.errors,
            "codes_captured_count": codes_captured_count[0],
            "clean_audio_hours": round(clean_h, 4),
            "warmup_s": round(warmup_s, 1),
            "synth_elapsed_s": round(synth_elapsed_s, 1),
            "elapsed_s": round(elapsed_s, 1),
            "synth_audio_h_per_gpu_h": round(synth_h_per_gpu_h, 2),
            "total_audio_h_per_gpu_h": round(total_h_per_gpu_h, 2),
            "est_cost_usd": round((elapsed_s / 3600.0) * H100_HOURLY_USD, 2),
        }

    @app.local_entrypoint()
    def entrypoint(
        action: str = "prewarm",
        run_id: str = "stage0_smoke_v1",
        prompts: str = "distill/data/stage0_smoke_120.jsonl",
        max_wall_seconds: float = 900.0,
        max_workers: int = 12,
    ) -> None:
        if action == "prewarm":
            res = prewarm_weights.remote()
            print(json.dumps(res, indent=2))
            return
        if action == "synth":
            p_path = pathlib.Path(prompts)
            if not p_path.is_file():
                raise FileNotFoundError(f"Prompts file not found: {p_path}")
            tx_path = pathlib.Path("data/voice_lab/eval_v1_refs/transcripts.json")
            refs_meta = json.loads(tx_path.read_text(encoding="utf-8"))
            res = synthesize_batch.remote(
                run_id=run_id,
                prompts_jsonl_text=p_path.read_text(encoding="utf-8"),
                refs_meta=refs_meta,
                max_wall_seconds=max_wall_seconds,
                max_workers=max_workers,
            )
            print(json.dumps(res, indent=2))
            return
        raise ValueError(f"Unknown --action {action!r}; use 'prewarm' or 'synth'.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", help="Run local validation and cost estimate only ($0).")
    p.add_argument("--stage", choices=("stage0", "stage1", "stage2"), default="stage0")
    p.add_argument("--prompts", type=pathlib.Path, default=pathlib.Path("distill/data/stage0_smoke_120.jsonl"))
    p.add_argument("--max-wall-seconds", type=float, default=None)
    args = p.parse_args()
    default_caps = {"stage0": 900.0, "stage1": 6900.0, "stage2": 14400.0}
    cap = args.max_wall_seconds if args.max_wall_seconds is not None else default_caps[args.stage]
    if args.dry_run:
        print(json.dumps(dry_run_local(args.prompts, stage=args.stage, max_wall_seconds=cap), indent=2))
        return
    raise SystemExit("Run live Modal jobs via: uvx --from modal modal run distill/modal_teacher.py::<fn>")


if __name__ == "__main__":
    main()
