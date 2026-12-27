"""Wave 3.5 local RTX 3050 GPU verification runner (`local-edge-runner`).

Modes:
  --mode c1 : Step C1 — `VOICEAI_NO_STREAM_REUSE=0` vs `VOICEAI_NO_STREAM_REUSE=1` A/B
              on `zonos3-lean` (`v15-q4_0-exp-q8_0-mix.gguf` + `steer_v15.gguf`) across
              `sweep36` (`36` clips). If `VOICEAI_NO_STREAM_REUSE=1` hits
              `peak_dedicated_mib < 400` AND `ttfa_raw_p50_ms <= 160` AND `rtf_p50 <= 0.30`,
              automatically runs full 120-clip `eval-v1` `s3` (`seed_offset=2000`) to confirm.
              Writes `benchmarks/results/wave35_vram_ab.json`.

  --mode c2 : Step C2 — Re-synthesizes ONLY the 4 affected blind cards
              (`savannah_11`, `jett_12`, `wyatt_10`, `cillian_09`) using the fixed
              `benchmarks/tag_steer_adapter.py` + `benchmarks/results/steer_v15_wave3_cal.json`
              (`--batch 1`), scores dual ASR / WeSpeaker / F0 IQR / LUFS / spectral tilt,
              compares against `v15_steer_s1`, and dry-runs all 180 EmergentTTS prompts in
              `data/voice_lab/eval_v1_runs/sota_public/manifest.json` confirming `0/180`
              bare-`!` steers.
              Writes `benchmarks/results/wave35_adapter_verify.json`.

Strictly offline/silent; MAX 1 `zonos3-server.exe` process at a time; `--batch 1`;
zero `speaker_cfg_scale` / `controls_cfg_scale`; zero bare unlabeled lists in JSON.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import subprocess
import sys
import time
from typing import Any

import numpy as np
import psutil
import soundfile as sf

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT_DIR / "benchmarks"
RESULTS_DIR = BENCH_DIR / "results"
RUNS_DIR = ROOT_DIR / "data" / "voice_lab" / "eval_v1_runs"

sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from bench_eval_v1 import SWEEP36_IDS, Zonos3LeanAdapter, _load_steer_calibration  # noqa: E402
from eval_v1_metrics import (  # noqa: E402
    WeSpeakerVerifier,
    WhisperLocalASR,
    compute_lufs,
    compute_prosody_features,
    cosine_similarity,
    resample_audio,
)
from eval_v1_spec import EVAL_MANIFEST, load_eval_v1  # noqa: E402
from run_wave3_dose_sanity import _parse_kv_receipt  # noqa: E402
from tag_steer_adapter import build_tag_steering  # noqa: E402
from utils import ResourceMonitor, compute_wer, percentile, query_wddm_gpu_mem  # noqa: E402
from voiceai.asr.parakeet import ParakeetTranscribeCppASR  # noqa: E402
from voiceai.config import DEFAULT_BENCH_MODELS, DEFAULT_HEX_PARAKEET  # noqa: E402

DEFAULT_BACKBONE = DEFAULT_BENCH_MODELS / "zonos3-mini" / "distill" / "v15-q4_0-exp-q8_0-mix.gguf"
DEFAULT_STEER = DEFAULT_BENCH_MODELS / "zonos3-mini" / "distill" / "steer_v15.gguf"
DEFAULT_CAL = RESULTS_DIR / "steer_v15_wave3_cal.json"
DEFAULT_C1_JSON = RESULTS_DIR / "wave35_vram_ab.json"
DEFAULT_C1_DIR = RUNS_DIR / "wave35_vram_ab"
DEFAULT_C2_JSON = RESULTS_DIR / "wave35_adapter_verify.json"
DEFAULT_C2_DIR = RUNS_DIR / "wave35_adapter_verify"
SOTA_MANIFEST = RUNS_DIR / "sota_public" / "manifest.json"
OLD_S1_RESULTS = RUNS_DIR / "v15_steer_s1" / "results.json"

C2_CARD_IDS = ("savannah_11", "jett_12", "wyatt_10", "cillian_09")


def _count_stray_zonos() -> int:
    count = 0
    for proc in psutil.process_iter(["name"]):
        try:
            name = str(proc.info.get("name") or "").lower()
            if "zonos3-server" in name:
                count += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return count


def _ensure_no_stray_zonos() -> None:
    n = _count_stray_zonos()
    if n > 0:
        raise RuntimeError(f"Refusing to start: {n} zonos3-server process(es) already running")


def _read_proc_env_flag(pid: int | None, key: str) -> str | None:
    if not pid:
        return None
    try:
        return psutil.Process(pid).environ().get(key)
    except Exception:
        return None


def _run_c1_arm(
    arm_name: str,
    rows: list[dict[str, Any]],
    *,
    no_stream_reuse: str,
    seed_offset: int,
    backbone_gguf: pathlib.Path,
    steer_gguf: pathlib.Path,
    cal_path: pathlib.Path,
    out_dir: pathlib.Path,
) -> dict[str, Any]:
    _ensure_no_stray_zonos()
    arm_dir = out_dir / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)

    prev_env = os.environ.get("VOICEAI_NO_STREAM_REUSE")
    os.environ["VOICEAI_NO_STREAM_REUSE"] = str(no_stream_reuse)

    adapter = Zonos3LeanAdapter(
        gpu_decoder=True,
        compressor="relaxed",
        temperature=0.25,
        expressive_temperature=None,
        silence_prefill_frames=3,
        use_steer=True,
        steer_gguf=steer_gguf,
        steer_mode="tag_v15",
        steer_dose_scale=1.0,
        steer_calibration=cal_path,
        backbone_gguf=backbone_gguf,
        text_mode="inline",
        seed_offset=seed_offset,
    )

    monitor = ResourceMonitor(interval_s=0.15)
    per_clip: dict[str, dict[str, Any]] = {}
    steady_rss_peak = 0.0
    manual_ded_peak = 0.0
    manual_shr_peak = 0.0
    manual_wddm_samples = 0
    env_flag_seen: str | None = None
    kv_receipt: dict[str, Any] = {}
    monitor_stats: dict[str, Any] = {}
    t_start = time.monotonic()
    wddm_every = 1 if len(rows) <= 36 else 4

    print(
        f"[C1:{arm_name}] Starting VOICEAI_NO_STREAM_REUSE={no_stream_reuse} "
        f"(n={len(rows)}, seed_offset={seed_offset}, batch=1, zac-gpu=True)",
        flush=True,
    )
    try:
        monitor.start()
        adapter.start()
        if adapter.pid:
            monitor.add_pid(adapter.pid)
        env_flag_seen = _read_proc_env_flag(adapter.pid, "VOICEAI_NO_STREAM_REUSE")
        print(
            f"[C1:{arm_name}] ready pid={adapter.pid} env VOICEAI_NO_STREAM_REUSE={env_flag_seen!r} "
            f"controls={adapter.available_controls}",
            flush=True,
        )

        # Sample WDDM immediately after warmup
        if adapter.pid:
            w0 = query_wddm_gpu_mem([adapter.pid])
            if w0 is not None:
                manual_wddm_samples += 1
                manual_ded_peak = max(manual_ded_peak, float(w0["dedicated_mib"]))
                manual_shr_peak = max(manual_shr_peak, float(w0["shared_mib"]))

        for idx, row in enumerate(rows, 1):
            pid_id = str(row["id"])
            res = adapter.synthesize(row)
            steady_rss_peak = max(steady_rss_peak, float(res.rss_mib))
            audio_s = round(res.audio.size / res.sample_rate, 3) if (res.sample_rate and res.audio.size) else 0.0
            rtf = round((res.gen_ms / 1000.0) / audio_s, 4) if audio_s > 0 else 0.0
            peak = float(np.max(np.abs(res.audio))) if res.audio.size else 0.0
            empty = bool(res.error or res.audio.size == 0 or peak < 0.001)
            if not empty:
                sf.write(arm_dir / f"{pid_id}.wav", np.clip(res.audio, -1.0, 1.0), res.sample_rate, subtype="PCM_16")

            clip_ded = None
            clip_shr = None
            if adapter.pid and (idx % wddm_every == 0 or idx == len(rows)):
                w = query_wddm_gpu_mem([adapter.pid])
                if w is not None:
                    manual_wddm_samples += 1
                    clip_ded = float(w["dedicated_mib"])
                    clip_shr = float(w["shared_mib"])
                    manual_ded_peak = max(manual_ded_peak, clip_ded)
                    manual_shr_peak = max(manual_shr_peak, clip_shr)

            per_clip[pid_id] = {
                "voice": str(row["voice"]),
                "bucket": str(row["bucket"]),
                "audio_s": audio_s,
                "ttfa_raw_ms": float(res.ttfa_raw_ms),
                "playable_120ms_ms": float(res.playable_120ms_ms),
                "playout_stalls": int(res.playout_stalls),
                "gen_ms": float(res.gen_ms),
                "rtf": rtf,
                "rss_mib": float(res.rss_mib),
                "private_mib": float(res.private_mib),
                "wddm_dedicated_mib": clip_ded,
                "wddm_shared_mib": clip_shr,
                "empty_or_silent": empty,
                "eos_runaway": bool(res.eos_runaway),
                "controls": dict(res.applied_controls or {}),
                "error": res.error,
            }
            if idx % 12 == 0 or idx == len(rows):
                print(
                    f"  [C1:{arm_name} {idx}/{len(rows)}] {pid_id}: "
                    f"dur={audio_s:.2f}s ttfa={res.ttfa_raw_ms:.1f}ms rtf={rtf:.2f} "
                    f"rss={res.rss_mib:.1f} ded={clip_ded}",
                    flush=True,
                )

        kv_receipt = _parse_kv_receipt(adapter._log_file)
    finally:
        monitor_stats = monitor.stop()
        adapter.close()
        if prev_env is None:
            os.environ.pop("VOICEAI_NO_STREAM_REUSE", None)
        else:
            os.environ["VOICEAI_NO_STREAM_REUSE"] = prev_env
        time.sleep(1.5)

    elapsed_s = round(time.monotonic() - t_start, 2)
    ok_clips = [v for v in per_clip.values() if not v["empty_or_silent"] and not v["error"]]
    ttfas = [v["ttfa_raw_ms"] for v in ok_clips]
    rtfs = [v["rtf"] for v in ok_clips]
    rss_vals = [v["rss_mib"] for v in per_clip.values()]
    ded_peak = round(max(float(monitor_stats.get("peak_dedicated_mib") or 0.0), manual_ded_peak), 1)
    shr_peak = round(max(float(monitor_stats.get("peak_shared_mib") or 0.0), manual_shr_peak), 1)
    mon_rss = round(float(monitor_stats.get("peak_rss_mb") or 0.0), 1)
    end_vram = monitor_stats.get("end_vram_mib")
    shared_spill = bool(monitor_stats.get("shared_vram_spill") or shr_peak > 128.0)

    arm_summary = {
        "arm": arm_name,
        "voiceai_no_stream_reuse": str(no_stream_reuse),
        "env_verified_in_child": env_flag_seen,
        "n_total": len(per_clip),
        "n_ok": len(ok_clips),
        "empty_or_silent": sum(bool(v["empty_or_silent"]) for v in per_clip.values()),
        "errors": sum(bool(v["error"]) for v in per_clip.values()),
        "eos_runaway": sum(bool(v["eos_runaway"]) for v in per_clip.values()),
        "playout_stalls_total": sum(int(v["playout_stalls"]) for v in ok_clips),
        "seed_offset": int(seed_offset),
        "elapsed_s": elapsed_s,
        "peak_dedicated_mib": ded_peak,
        "peak_dedicated_monitor_mib": round(float(monitor_stats.get("peak_dedicated_mib") or 0.0), 1),
        "peak_dedicated_per_clip_mib": round(manual_ded_peak, 1),
        "peak_shared_mib": shr_peak,
        "shared_vram_spill": shared_spill,
        "baseline_vram_mib": monitor_stats.get("baseline_vram_mib"),
        "peak_vram_mib": monitor_stats.get("peak_vram_mib"),
        "delta_vram_mib": monitor_stats.get("delta_vram_mib"),
        "min_free_vram_mib": monitor_stats.get("min_free_vram_mib"),
        "end_vram_mib": end_vram,
        "peak_rss_mib": round(steady_rss_peak, 1),
        "peak_rss_monitor_mib": mon_rss,
        "rss_p50_mib": round(float(percentile(rss_vals, 0.5)), 1),
        "ttfa_raw_p50_ms": round(float(percentile(ttfas, 0.5)), 2),
        "ttfa_raw_p95_ms": round(float(percentile(ttfas, 0.95)), 2),
        "rtf_p50": round(float(percentile(rtfs, 0.5)), 4),
        "rtf_p95": round(float(percentile(rtfs, 0.95)), 4),
        "wddm_samples_monitor": int(monitor_stats.get("wddm_samples") or 0),
        "wddm_samples_manual": int(manual_wddm_samples),
        "kv_receipt": kv_receipt,
        "available_controls": {c: True for c in adapter.available_controls},
        "stray_zonos_after_close": _count_stray_zonos(),
        "per_clip": per_clip,
    }
    print(
        f"[C1:{arm_name}] DONE elapsed={elapsed_s}s ok={len(ok_clips)}/{len(per_clip)} "
        f"ded_peak={ded_peak}MiB end_vram={end_vram}MiB spill={shared_spill} "
        f"rss_steady={arm_summary['peak_rss_mib']}MiB rss_mon={mon_rss}MiB "
        f"ttfa_p50={arm_summary['ttfa_raw_p50_ms']}ms rtf_p50={arm_summary['rtf_p50']} "
        f"kv_no_4608={kv_receipt.get('no_4608_fallback')}",
        flush=True,
    )
    return arm_summary


def run_c1(args: argparse.Namespace) -> None:
    all_rows = load_eval_v1()
    by_id = {str(r["id"]): r for r in all_rows}
    sweep_rows = [by_id[i] for i in SWEEP36_IDS]

    arms: dict[str, dict[str, Any]] = {}
    arms["no_stream_reuse_0"] = _run_c1_arm(
        "sweep36_reuse_on",
        sweep_rows,
        no_stream_reuse="0",
        seed_offset=0,
        backbone_gguf=args.backbone_gguf,
        steer_gguf=args.steer_gguf,
        cal_path=args.steer_calibration,
        out_dir=args.c1_out_dir,
    )
    arms["no_stream_reuse_1"] = _run_c1_arm(
        "sweep36_reuse_off",
        sweep_rows,
        no_stream_reuse="1",
        seed_offset=0,
        backbone_gguf=args.backbone_gguf,
        steer_gguf=args.steer_gguf,
        cal_path=args.steer_calibration,
        out_dir=args.c1_out_dir,
    )

    off = arms["no_stream_reuse_1"]
    on = arms["no_stream_reuse_0"]
    qualifies_s3 = bool(
        off["peak_dedicated_mib"] < 400.0
        and off["ttfa_raw_p50_ms"] <= 160.0
        and off["rtf_p50"] <= 0.30
    )
    delta = {
        "peak_dedicated_mib_diff": round(off["peak_dedicated_mib"] - on["peak_dedicated_mib"], 1),
        "peak_shared_mib_diff": round(off["peak_shared_mib"] - on["peak_shared_mib"], 1),
        "delta_vram_mib_diff": (
            round(float(off["delta_vram_mib"]) - float(on["delta_vram_mib"]), 1)
            if (off["delta_vram_mib"] is not None and on["delta_vram_mib"] is not None)
            else None
        ),
        "peak_rss_mib_diff": round(off["peak_rss_mib"] - on["peak_rss_mib"], 1),
        "ttfa_raw_p50_ms_diff": round(off["ttfa_raw_p50_ms"] - on["ttfa_raw_p50_ms"], 2),
        "rtf_p50_diff": round(off["rtf_p50"] - on["rtf_p50"], 4),
    }

    s3_confirm_triggered = False
    if qualifies_s3:
        s3_confirm_triggered = True
        print(
            "[C1] VOICEAI_NO_STREAM_REUSE=1 PASSED sweep36 gate "
            f"(ded={off['peak_dedicated_mib']} < 400, ttfa={off['ttfa_raw_p50_ms']} <= 160, "
            f"rtf={off['rtf_p50']} <= 0.30) -> running full 120-clip eval-v1 s3 (seed_offset=2000)!",
            flush=True,
        )
        arms["s3_confirm_no_stream_reuse_1"] = _run_c1_arm(
            "eval_v1_s3_reuse_off",
            all_rows,
            no_stream_reuse="1",
            seed_offset=2000,
            backbone_gguf=args.backbone_gguf,
            steer_gguf=args.steer_gguf,
            cal_path=args.steer_calibration,
            out_dir=args.c1_out_dir,
        )
    else:
        print(
            "[C1] VOICEAI_NO_STREAM_REUSE=1 did NOT pass sweep36 s3-trigger gate "
            f"(ded={off['peak_dedicated_mib']}, ttfa={off['ttfa_raw_p50_ms']}, rtf={off['rtf_p50']}); "
            "skipping s3 confirm and recording trade-off honestly.",
            flush=True,
        )

    payload = {
        "schema": "voiceai.wave35_vram_ab/1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "config": {
            "backbone_gguf": str(args.backbone_gguf.resolve()),
            "steer_gguf": str(args.steer_gguf.resolve()),
            "steer_calibration": str(args.steer_calibration.resolve()),
            "batch": 1,
            "voiceai_zonos3_short_kv": "1",
            "compressor": "relaxed",
            "silence_prefill_frames": 3,
            "gpu_decoder": True,
            "temperature": 0.25,
            "expressive_temperature": None,
            "steer_mode": "tag_v15",
            "steer_dose_scale": 1.0,
            "text_mode": "inline",
            "speaker_cfg_scale": None,
            "controls_cfg_scale": None,
        },
        "s3_gate_thresholds": {
            "peak_dedicated_mib_lt": 400.0,
            "ttfa_raw_p50_ms_lte": 160.0,
            "rtf_p50_lte": 0.30,
        },
        "qualifies_s3_confirm": qualifies_s3,
        "s3_confirm_triggered": s3_confirm_triggered,
        "delta_reuse_off_minus_on": delta,
        "reference_prior_peaks": {
            "tagdec_short_ack_unsteered_sweep36_mib": 593.0,
            "v15_steer_s3_eval_v1_mib": 582.1,
            "v15_steer_extra_delta_mib": 593.4,
        },
        "arms": arms,
        "stray_zonos_at_exit": _count_stray_zonos(),
    }
    args.c1_json.parent.mkdir(parents=True, exist_ok=True)
    args.c1_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[C1] Saved -> {args.c1_json}", flush=True)


def run_c2(args: argparse.Namespace) -> None:
    _ensure_no_stray_zonos()
    args.c2_out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dry-run fixed tag_steer_adapter over all 180 EmergentTTS prompts
    sota_man = json.loads(SOTA_MANIFEST.read_text(encoding="utf-8"))
    cal_data, cal_src = _load_steer_calibration(args.steer_calibration)
    em_entries = [
        e for e in sota_man["entries"]
        if e.get("suite") == "emergent_tts" and e.get("engine") == "v15_steer"
    ]
    if len(em_entries) != 180:
        em_entries = [
            e for e in sota_man["entries"]
            if e.get("suite") == "emergent_tts" and e.get("engine") == "v15_mix"
        ]
    if len(em_entries) != 180:
        raise RuntimeError(f"Expected 180 EmergentTTS entries in {SOTA_MANIFEST}, got {len(em_entries)}")

    em_dry_run: dict[str, dict[str, Any]] = {}
    bare_excl_steered_count = 0
    total_steered_count = 0
    urgent_shout_count = 0
    acting_stack_count = 0
    for e in em_entries:
        cid = str(e.get("clip_id") or e.get("id"))
        text = str(e.get("text") or "")
        speaker = e.get("voice") or e.get("speaker")
        res = build_tag_steering(text, speaker=speaker, calibration=cal_data, dose_scale=1.0)
        ctrls = dict(res.get("controls") or {})
        has_bracket_tag = "[" in text and "]" in text and "pause:" not in text.lower()
        has_excl = "!" in text
        if ctrls:
            total_steered_count += 1
        if "delivery.urgent_shout" in ctrls:
            urgent_shout_count += 1
        if "expressive.61b_acting" in ctrls and len(ctrls) > 1:
            acting_stack_count += 1
        is_bare_excl = bool(has_excl and not has_bracket_tag and ctrls)
        if is_bare_excl:
            bare_excl_steered_count += 1
        em_dry_run[cid] = {
            "has_exclamation": has_excl,
            "has_non_pause_tag": has_bracket_tag,
            "controls": ctrls,
            "bare_exclamation_steered": is_bare_excl,
            "old_controls": dict(e.get("controls") or {}),
        }

    print(
        f"[C2] EmergentTTS dry-run ({len(em_dry_run)} prompts): "
        f"bare_excl_steered={bare_excl_steered_count}/180, total_steered={total_steered_count}/180, "
        f"urgent_shout={urgent_shout_count}/180, acting_stack={acting_stack_count}/180",
        flush=True,
    )

    # 2. Load prior v15_steer_s1 numbers for exact comparison
    old_s1 = json.loads(OLD_S1_RESULTS.read_text(encoding="utf-8"))
    old_by_id = {str(r["id"]): r for r in old_s1["results"] if str(r["id"]) in C2_CARD_IDS}

    # 3. Synthesize ONLY the 4 affected blind cards
    all_rows = load_eval_v1()
    by_id = {str(r["id"]): r for r in all_rows}
    target_rows = [by_id[i] for i in C2_CARD_IDS]
    manifest = json.loads(EVAL_MANIFEST.read_text(encoding="utf-8"))

    adapter = Zonos3LeanAdapter(
        gpu_decoder=True,
        compressor="relaxed",
        temperature=0.25,
        expressive_temperature=None,
        silence_prefill_frames=3,
        use_steer=True,
        steer_gguf=args.steer_gguf,
        steer_mode="tag_v15",
        steer_dose_scale=1.0,
        steer_calibration=args.steer_calibration,
        backbone_gguf=args.backbone_gguf,
        text_mode="inline",
        seed_offset=0,
    )
    monitor = ResourceMonitor(interval_s=0.15)
    synth_outputs: dict[str, tuple[dict[str, Any], Any, pathlib.Path]] = {}
    kv_receipt: dict[str, Any] = {}
    monitor_stats: dict[str, Any] = {}
    try:
        monitor.start()
        adapter.start()
        if adapter.pid:
            monitor.add_pid(adapter.pid)
        for row in target_rows:
            cid = str(row["id"])
            res = adapter.synthesize(row)
            wav_path = args.c2_out_dir / f"{cid}.wav"
            if res.audio.size > 0:
                sf.write(wav_path, np.clip(res.audio, -1.0, 1.0), res.sample_rate, subtype="PCM_16")
            synth_outputs[cid] = (row, res, wav_path)
            print(
                f"[C2] synth {cid}: controls={res.applied_controls} "
                f"ttfa={res.ttfa_raw_ms:.1f}ms dur={res.audio.size / res.sample_rate if res.sample_rate else 0:.2f}s "
                f"err={res.error}",
                flush=True,
            )
        kv_receipt = _parse_kv_receipt(adapter._log_file)
    finally:
        monitor_stats = monitor.stop()
        adapter.close()

    # 4. Score dual ASR, WeSpeaker, F0 IQR, LUFS, spectral tilt
    parakeet = ParakeetTranscribeCppASR(model_path=DEFAULT_HEX_PARAKEET, backend="cpu", n_threads=4)
    whisper = WhisperLocalASR(cpu_threads=2)
    wespeaker = WeSpeakerVerifier()
    ref_wesp = {
        row["voice"]: wespeaker.embed_file(ROOT_DIR / manifest["voices"][row["voice"]]["ref_wav"])
        for row in target_rows
    }

    cards_out: dict[str, dict[str, Any]] = {}
    for cid in C2_CARD_IDS:
        row, res, wav_path = synth_outputs[cid]
        sr = res.sample_rate
        audio = res.audio
        audio_s = round(audio.size / sr, 3) if (sr and audio.size) else 0.0
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        empty = bool(res.error or audio.size == 0 or peak < 0.001)
        if not empty:
            hyp_p = parakeet._transcribe_blocking(resample_audio(audio, sr, 16000)).text
            hyp_w = whisper.transcribe(audio, sr)
            wer_p = compute_wer([row["plain_text"]], [hyp_p])
            wer_w = compute_wer([row["plain_text"]], [hyp_w])
            sim_w = round(cosine_similarity(wespeaker.embed(audio, sr), ref_wesp[row["voice"]]), 4)
            lufs = compute_lufs(audio, sr)
            pros = compute_prosody_features(audio, sr, row["plain_text"])
        else:
            hyp_p = hyp_w = ""
            wer_p = wer_w = 1.0
            sim_w = 0.0
            lufs = None
            pros = {
                "f0_iqr_semitones": None,
                "f0_median_hz": None,
                "spectral_tilt_db": None,
                "rms_dynamic_range_db": None,
            }

        prev = old_by_id.get(cid, {})
        new_f0 = pros.get("f0_iqr_semitones")
        old_f0 = prev.get("f0_iqr_semitones")
        f0_delta = (
            round(float(new_f0) - float(old_f0), 3)
            if (new_f0 is not None and old_f0 is not None)
            else None
        )
        cards_out[cid] = {
            "voice": str(row["voice"]),
            "bucket": str(row["bucket"]),
            "text": str(row["text"]),
            "plain_text": str(row["plain_text"]),
            "wav_path": str(wav_path.relative_to(ROOT_DIR)).replace("\\", "/"),
            "empty_or_silent": empty,
            "error": res.error,
            "audio_s": audio_s,
            "ttfa_raw_ms": float(res.ttfa_raw_ms),
            "applied_controls": dict(res.applied_controls or {}),
            "old_controls": dict(prev.get("controls") or {}),
            "wer_parakeet": wer_p,
            "wer_whisper": wer_w,
            "hyp_parakeet": hyp_p,
            "hyp_whisper": hyp_w,
            "sim_independent": sim_w,
            "old_sim_independent": prev.get("sim_independent"),
            "f0_iqr_st": new_f0,
            "old_f0_iqr_st": old_f0,
            "f0_iqr_st_delta": f0_delta,
            "lufs": lufs,
            "old_lufs": prev.get("lufs"),
            "spectral_tilt_db": pros.get("spectral_tilt_db"),
            "old_spectral_tilt_db": prev.get("spectral_tilt_db"),
            "rms_dynamic_range_db": pros.get("rms_dynamic_range_db"),
            "old_rms_dynamic_range_db": prev.get("rms_dynamic_range_db"),
        }

    payload = {
        "schema": "voiceai.wave35_adapter_verify/1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "config": {
            "backbone_gguf": str(args.backbone_gguf.resolve()),
            "steer_gguf": str(args.steer_gguf.resolve()),
            "steer_calibration": str(cal_src),
            "batch": 1,
            "voiceai_zonos3_short_kv": "1",
            "compressor": "relaxed",
            "silence_prefill_frames": 3,
            "gpu_decoder": True,
            "temperature": 0.25,
            "expressive_temperature": None,
            "seed_offset": 0,
            "speaker_cfg_scale": None,
            "controls_cfg_scale": None,
        },
        "emergent_tts_dry_run_summary": {
            "n_prompts": len(em_dry_run),
            "bare_exclamation_steered": bare_excl_steered_count,
            "total_steered": total_steered_count,
            "urgent_shout_steered": urgent_shout_count,
            "acting_co_injected": acting_stack_count,
            "pass_zero_bare_excl": bool(bare_excl_steered_count == 0),
        },
        "cards": cards_out,
        "emergent_tts_dry_run_by_id": em_dry_run,
        "kv_receipt": kv_receipt,
        "vram_monitor": monitor_stats,
        "stray_zonos_at_exit": _count_stray_zonos(),
    }
    args.c2_json.parent.mkdir(parents=True, exist_ok=True)
    args.c2_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[C2] Saved -> {args.c2_json}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("c1", "c2"), required=True)
    p.add_argument("--backbone-gguf", type=pathlib.Path, default=DEFAULT_BACKBONE)
    p.add_argument("--steer-gguf", type=pathlib.Path, default=DEFAULT_STEER)
    p.add_argument("--steer-calibration", type=pathlib.Path, default=DEFAULT_CAL)
    p.add_argument("--c1-json", type=pathlib.Path, default=DEFAULT_C1_JSON)
    p.add_argument("--c1-out-dir", type=pathlib.Path, default=DEFAULT_C1_DIR)
    p.add_argument("--c2-json", type=pathlib.Path, default=DEFAULT_C2_JSON)
    p.add_argument("--c2-out-dir", type=pathlib.Path, default=DEFAULT_C2_DIR)
    args = p.parse_args()
    if args.mode == "c1":
        run_c1(args)
    else:
        run_c2(args)


if __name__ == "__main__":
    main()
