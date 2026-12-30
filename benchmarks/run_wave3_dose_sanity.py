"""Step 3.1: Fast $0 local dose & calibration sanity for V1.5-mix + steer_v15.gguf (--batch 1).

Sweeps `dose_scale in {0.8, 1.0, 1.2}` at T=0.25 (text_mode="inline") across:
  - 5 [whisper] prompts (savannah_07, imogen_07, cillian_08, wyatt_07, rupert_08) x 3 seeds (0, 1000, 2000)
  - 5 non-whisper expressive prompts (savannah_06, imogen_09, cillian_06, wyatt_09, rupert_06) x 1 seed (0)
  - 5 neutral prompts (savannah_01, imogen_01, cillian_01, wyatt_01, rupert_01) x 1 seed (0) for matched LUFS

If any voice fails <2/3 majority whisper fire at 1.2x while others fire cleanly, runs ONE targeted
`by_speaker` calibration pass (e.g., Wyatt ~1.65-1.8, Cillian ~1.4) to target >=4/5 (goal 5/5).
Also compares T=0.25 uniform vs T=0.25 / expressive_temperature=0.35 on the 5 expressive prompts.

Writes:
  - benchmarks/results/wave3_dose_sanity.json (100% explicit ID-keyed JSON)
  - benchmarks/results/steer_v15_wave3_cal.json (chosen calibration JSON for Step 3.2)
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np
import soundfile as sf

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT_DIR / "benchmarks"
RESULTS_DIR = BENCH_DIR / "results"
RUNS_DIR = ROOT_DIR / "data" / "voice_lab" / "eval_v1_runs" / "wave3_dose_sanity"

sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from bench_eval_v1 import Zonos3LeanAdapter, _load_steer_calibration  # noqa: E402
from eval_v1_metrics import (  # noqa: E402
    WeSpeakerVerifier,
    WhisperLocalASR,
    compute_lufs,
    compute_prosody_features,
    cosine_similarity,
    resample_audio,
)
from eval_v1_spec import EVAL_MANIFEST, load_eval_v1  # noqa: E402
from utils import ResourceMonitor, compute_wer  # noqa: E402
from verify_v15_gate import is_whisper_fire  # noqa: E402
from voiceai.asr.parakeet import ParakeetTranscribeCppASR  # noqa: E402
from voiceai.config import DEFAULT_BENCH_MODELS, DEFAULT_HEX_PARAKEET  # noqa: E402
from voiceai.tts.zonos_server import _observe_kv  # noqa: E402

DEFAULT_V15_GGUF = DEFAULT_BENCH_MODELS / "zonos3-mini" / "distill" / "v15-q4_0-exp-q8_0-mix.gguf"
DEFAULT_STEER_V15_GGUF = DEFAULT_BENCH_MODELS / "zonos3-mini" / "distill" / "steer_v15.gguf"
DEFAULT_STEER_REPORT = RESULTS_DIR / "steer_v15_report.json"

WHISPER_IDS = ("savannah_07", "imogen_07", "cillian_08", "wyatt_07", "rupert_08")
EXPRESSIVE_IDS = ("savannah_06", "imogen_09", "cillian_06", "wyatt_09", "rupert_06")
NEUTRAL_IDS = ("savannah_01", "imogen_01", "cillian_01", "wyatt_01", "rupert_01")
SEED_OFFSETS = (0, 1000, 2000)
DOSE_SCALES = (0.8, 1.0, 1.2)


def _short_voice(voice: str) -> str:
    return str(voice).split("_", 1)[0]


def _parse_kv_receipt(log_file: Any) -> dict[str, Any]:
    receipt: dict[str, Any] = {
        "enabled": False,
        "initial_rows": None,
        "limit": None,
        "max_frames": None,
        "effective_rows": None,
        "fallback_count": 0,
        "fallback_reason": None,
    }
    if log_file is None:
        return receipt
    try:
        log_file.seek(0)
        raw_bytes = log_file.read()
        for raw in raw_bytes.splitlines(keepends=True):
            _observe_kv(raw, receipt)
    except Exception:
        pass
    receipt["no_4608_fallback"] = bool(
        receipt["enabled"] and receipt["effective_rows"] == 768 and receipt["fallback_count"] == 0
    )
    return receipt


def _score_clip(
    audio: np.ndarray,
    sr: int,
    row: dict[str, Any],
    *,
    parakeet: ParakeetTranscribeCppASR,
    whisper: WhisperLocalASR,
    wespeaker: WeSpeakerVerifier,
    ref_wesp: dict[str, np.ndarray],
) -> dict[str, Any]:
    audio_s = round(audio.size / sr, 3) if sr and audio.size else 0.0
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    empty = bool(audio.size == 0 or peak < 0.001)
    if empty:
        return {
            "empty_or_silent": True,
            "audio_s": audio_s,
            "lufs": None,
            "spectral_tilt_db": None,
            "rms_dynamic_range_db": None,
            "f0_iqr_semitones": None,
            "hyp_parakeet": "",
            "hyp_whisper": "",
            "wer_parakeet": 1.0,
            "wer_whisper": 1.0,
            "sim_independent": 0.0,
        }
    hyp_p = parakeet._transcribe_blocking(resample_audio(audio, sr, 16000)).text
    hyp_w = whisper.transcribe(audio, sr)
    wer_p = compute_wer([row["plain_text"]], [hyp_p])
    wer_w = compute_wer([row["plain_text"]], [hyp_w])
    sim_w = round(cosine_similarity(wespeaker.embed(audio, sr), ref_wesp[row["voice"]]), 4)
    lufs_val = compute_lufs(audio, sr)
    pros = compute_prosody_features(audio, sr, row["plain_text"])
    return {
        "empty_or_silent": False,
        "audio_s": audio_s,
        "lufs": lufs_val,
        "spectral_tilt_db": pros["spectral_tilt_db"],
        "rms_dynamic_range_db": pros["rms_dynamic_range_db"],
        "f0_iqr_semitones": pros["f0_iqr_semitones"],
        "hyp_parakeet": hyp_p,
        "hyp_whisper": hyp_w,
        "wer_parakeet": wer_p,
        "wer_whisper": wer_w,
        "sim_independent": sim_w,
    }


def _run_arm(
    arm_name: str,
    *,
    adapter: Zonos3LeanAdapter,
    rows_by_id: dict[str, dict[str, Any]],
    neutral_lufs_by_voice: dict[str, float],
    dose_scale: float,
    cal_data: dict[str, Any],
    temperature: float,
    expressive_temperature: float | None,
    include_whisper: bool,
    include_expressive: bool,
    parakeet: ParakeetTranscribeCppASR,
    whisper: WhisperLocalASR,
    wespeaker: WeSpeakerVerifier,
    ref_wesp: dict[str, np.ndarray],
    save_wavs: bool = False,
) -> dict[str, Any]:
    adapter.steer_dose_scale = float(dose_scale)
    adapter._steer_calibration_data = cal_data
    adapter.temperature = float(temperature)
    adapter.expressive_temperature = expressive_temperature

    arm_dir = RUNS_DIR / arm_name
    if save_wavs:
        arm_dir.mkdir(parents=True, exist_ok=True)

    whisper_by_id: dict[str, dict[str, Any]] = {}
    whisper_fired_by_voice: dict[str, dict[str, Any]] = {}
    expressive_by_id: dict[str, dict[str, Any]] = {}
    peak_rss_mib = 0.0

    if include_whisper:
        for pid in WHISPER_IDS:
            row = rows_by_id[pid]
            v_short = _short_voice(row["voice"])
            neu_lufs = neutral_lufs_by_voice.get(v_short)
            seed_map: dict[str, dict[str, Any]] = {}
            fires = 0
            for off in SEED_OFFSETS:
                adapter.seed_offset = int(off)
                res = adapter.synthesize(row)
                peak_rss_mib = max(peak_rss_mib, res.rss_mib)
                sc = _score_clip(
                    res.audio,
                    res.sample_rate,
                    row,
                    parakeet=parakeet,
                    whisper=whisper,
                    wespeaker=wespeaker,
                    ref_wesp=ref_wesp,
                )
                delta_lufs = (
                    round(float(sc["lufs"]) - float(neu_lufs), 3)
                    if (sc["lufs"] is not None and neu_lufs is not None)
                    else None
                )
                fired, reason = is_whisper_fire(
                    delta_lufs,
                    sc["spectral_tilt_db"],
                    sc["wer_whisper"],
                    empty_or_silent=bool(sc["empty_or_silent"] or res.error),
                )
                if fired:
                    fires += 1
                if save_wavs and res.audio.size > 0:
                    sf.write(arm_dir / f"{pid}_s{off}.wav", np.clip(res.audio, -1.0, 1.0), res.sample_rate, subtype="PCM_16")
                seed_map[f"s{off}"] = {
                    **sc,
                    "delta_lufs_vs_voice_neutral": delta_lufs,
                    "voice_neutral_lufs": neu_lufs,
                    "fired": fired,
                    "reason": reason,
                    "controls": dict(res.applied_controls or {}),
                    "ttfa_raw_ms": res.ttfa_raw_ms,
                    "rss_mib": res.rss_mib,
                    "error": res.error,
                }
            majority_fire = fires >= 2
            wer_w_mean = round(float(np.mean([v["wer_whisper"] for v in seed_map.values()])), 4)
            dl_vals = [v["delta_lufs_vs_voice_neutral"] for v in seed_map.values() if v["delta_lufs_vs_voice_neutral"] is not None]
            tilt_vals = [v["spectral_tilt_db"] for v in seed_map.values() if v["spectral_tilt_db"] is not None]
            wespk_vals = [v["sim_independent"] for v in seed_map.values() if not v["empty_or_silent"]]
            whisper_by_id[pid] = {
                "voice": v_short,
                "voice_id": row["voice"],
                "fires": fires,
                "n_seeds": len(SEED_OFFSETS),
                "majority_fire": majority_fire,
                "delta_lufs_mean": round(float(np.mean(dl_vals)), 3) if dl_vals else None,
                "spectral_tilt_mean": round(float(np.mean(tilt_vals)), 3) if tilt_vals else None,
                "wer_whisper_mean": wer_w_mean,
                "wespk_mean": round(float(np.mean(wespk_vals)), 4) if wespk_vals else None,
                "seeds": seed_map,
            }
            whisper_fired_by_voice[v_short] = {
                "prompt_id": pid,
                "fires": fires,
                "majority_fire": majority_fire,
                "delta_lufs_mean": whisper_by_id[pid]["delta_lufs_mean"],
                "wer_whisper_mean": wer_w_mean,
            }
            print(
                f"  [{arm_name}] whisper {pid} ({v_short}): fires={fires}/3 "
                f"dLUFS={whisper_by_id[pid]['delta_lufs_mean']} tilt={whisper_by_id[pid]['spectral_tilt_mean']} "
                f"wer_w={wer_w_mean:.4f} ctrl={seed_map['s0']['controls']}",
                flush=True,
            )

    if include_expressive:
        adapter.seed_offset = 0
        for pid in EXPRESSIVE_IDS:
            row = rows_by_id[pid]
            v_short = _short_voice(row["voice"])
            res = adapter.synthesize(row)
            peak_rss_mib = max(peak_rss_mib, res.rss_mib)
            sc = _score_clip(
                res.audio,
                res.sample_rate,
                row,
                parakeet=parakeet,
                whisper=whisper,
                wespeaker=wespeaker,
                ref_wesp=ref_wesp,
            )
            if save_wavs and res.audio.size > 0:
                sf.write(arm_dir / f"{pid}_s0.wav", np.clip(res.audio, -1.0, 1.0), res.sample_rate, subtype="PCM_16")
            expressive_by_id[pid] = {
                "voice": v_short,
                "voice_id": row["voice"],
                "text": row["text"],
                **sc,
                "controls": dict(res.applied_controls or {}),
                "ttfa_raw_ms": res.ttfa_raw_ms,
                "rss_mib": res.rss_mib,
                "error": res.error,
            }
            print(
                f"  [{arm_name}] expr {pid} ({v_short}): wespk={sc['sim_independent']:.4f} "
                f"wer_w={sc['wer_whisper']:.4f} dr={sc['rms_dynamic_range_db']} "
                f"f0_iqr={sc['f0_iqr_semitones']} ctrl={res.applied_controls}",
                flush=True,
            )

    whisper_majority_voices = sum(1 for v in whisper_fired_by_voice.values() if v["majority_fire"])
    wh_wers = [v["wer_whisper_mean"] for v in whisper_by_id.values()]
    ex_wesp = [v["sim_independent"] for v in expressive_by_id.values() if not v["empty_or_silent"]]
    ex_wer = [v["wer_whisper"] for v in expressive_by_id.values()]
    ex_dr = [v["rms_dynamic_range_db"] for v in expressive_by_id.values() if v["rms_dynamic_range_db"] is not None]
    ex_f0 = [v["f0_iqr_semitones"] for v in expressive_by_id.values() if v["f0_iqr_semitones"] is not None]
    return {
        "arm": arm_name,
        "dose_scale": float(dose_scale),
        "temperature": float(temperature),
        "expressive_temperature": expressive_temperature,
        "peak_rss_mib": round(peak_rss_mib, 1),
        "whisper_majority_voices": whisper_majority_voices,
        "whisper_total_voices": len(whisper_fired_by_voice),
        "whisper_wer_mean": round(float(np.mean(wh_wers)), 4) if wh_wers else None,
        "whisper_by_voice": whisper_fired_by_voice,
        "whisper_by_id": whisper_by_id,
        "expressive_wespk_mean": round(float(np.mean(ex_wesp)), 4) if ex_wesp else None,
        "expressive_wer_whisper_mean": round(float(np.mean(ex_wer)), 4) if ex_wer else None,
        "expressive_rms_dr_mean": round(float(np.mean(ex_dr)), 3) if ex_dr else None,
        "expressive_f0_iqr_mean": round(float(np.mean(ex_f0)), 3) if ex_f0 else None,
        "expressive_by_id": expressive_by_id,
    }


def _arm_score(arm: dict[str, Any]) -> tuple[int, int, float, float]:
    """Rank arms: majority voices (>=4/5), WER <= 0.12, lower WER, preserved expressive WeSpk."""
    maj = int(arm["whisper_majority_voices"])
    all_wer_ok = 1 if (arm["whisper_wer_mean"] is not None and arm["whisper_wer_mean"] <= 0.12) else 0
    total_fires = sum(int(v["fires"]) for v in arm["whisper_by_id"].values())
    wesp = float(arm["expressive_wespk_mean"] or 0.0)
    wer_pen = -float(arm["whisper_wer_mean"] if arm["whisper_wer_mean"] is not None else 1.0)
    return (maj, total_fires + all_wer_ok, round(wesp, 3), round(wer_pen, 3))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone-gguf", type=pathlib.Path, default=DEFAULT_V15_GGUF)
    p.add_argument("--steer-gguf", type=pathlib.Path, default=DEFAULT_STEER_V15_GGUF)
    p.add_argument("--base-calibration", type=pathlib.Path, default=DEFAULT_STEER_REPORT)
    p.add_argument("--out-json", type=pathlib.Path, default=RESULTS_DIR / "wave3_dose_sanity.json")
    p.add_argument("--out-cal", type=pathlib.Path, default=RESULTS_DIR / "steer_v15_wave3_cal.json")
    p.add_argument("--save-wavs", action="store_true")
    args = p.parse_args()

    t0 = time.monotonic()
    rows_by_id = {r["id"]: r for r in load_eval_v1()}
    manifest = json.loads(EVAL_MANIFEST.read_text(encoding="utf-8"))
    base_cal, base_cal_src = _load_steer_calibration(args.base_calibration)
    assert base_cal is not None, "Base calibration JSON missing"

    print("[wave3-3.1] Loading Parakeet CPU, Whisper, and WeSpeaker...", flush=True)
    parakeet = ParakeetTranscribeCppASR(model_path=DEFAULT_HEX_PARAKEET, backend="cpu", n_threads=4)
    whisper = WhisperLocalASR(cpu_threads=2)
    wespeaker = WeSpeakerVerifier()
    target_voices = {rows_by_id[pid]["voice"] for pid in (WHISPER_IDS + EXPRESSIVE_IDS + NEUTRAL_IDS)}
    ref_wesp = {v: wespeaker.embed_file(ROOT_DIR / manifest["voices"][v]["ref_wav"]) for v in target_voices}

    adapter = Zonos3LeanAdapter(
        gpu_decoder=True,
        compressor="relaxed",
        temperature=0.25,
        silence_prefill_frames=3,
        use_steer=True,
        steer_gguf=args.steer_gguf,
        steer_mode="tag_v15",
        steer_dose_scale=1.0,
        steer_calibration=args.base_calibration,
        backbone_gguf=args.backbone_gguf,
        text_mode="inline",
        seed_offset=0,
    )

    monitor = ResourceMonitor(interval_s=0.15)
    neutral_by_id: dict[str, dict[str, Any]] = {}
    neutral_lufs_by_voice: dict[str, float] = {}
    dose_arms: dict[str, dict[str, Any]] = {}
    targeted_arm: dict[str, Any] | None = None
    temp_ab_arms: dict[str, dict[str, Any]] = {}
    chosen_cal = copy.deepcopy(base_cal)
    chosen_cal_note = f"base_report:{base_cal_src}"
    kv_receipt: dict[str, Any] = {}
    monitor_stats: dict[str, Any] = {}

    try:
        monitor.start()
        adapter.start()
        if adapter.pid:
            monitor.add_pid(adapter.pid)
        print(f"[wave3-3.1] zonos3-lean ready (pid={adapter.pid}, controls={adapter.available_controls})", flush=True)

        # 1. Neutral prompts (1 seed, zero steering controls applied) for matched voice LUFS
        print("[wave3-3.1] Synthesizing 5 neutral baseline prompts for matched voice LUFS...", flush=True)
        for pid in NEUTRAL_IDS:
            row = rows_by_id[pid]
            v_short = _short_voice(row["voice"])
            res = adapter.synthesize(row)
            sc = _score_clip(
                res.audio,
                res.sample_rate,
                row,
                parakeet=parakeet,
                whisper=whisper,
                wespeaker=wespeaker,
                ref_wesp=ref_wesp,
            )
            neutral_by_id[pid] = {
                "voice": v_short,
                "voice_id": row["voice"],
                **sc,
                "controls": dict(res.applied_controls or {}),
                "ttfa_raw_ms": res.ttfa_raw_ms,
                "rss_mib": res.rss_mib,
                "error": res.error,
            }
            if sc["lufs"] is not None:
                neutral_lufs_by_voice[v_short] = float(sc["lufs"])
            print(f"  [neutral] {pid} ({v_short}): lufs={sc['lufs']} wespk={sc['sim_independent']:.4f} ctrl={res.applied_controls}", flush=True)

        # 2. Dose sweep: 0.8, 1.0, 1.2 at T=0.25
        for ds in DOSE_SCALES:
            aname = f"dose_{ds:.1f}"
            print(f"[wave3-3.1] Running arm {aname} (T=0.25 uniform)...", flush=True)
            dose_arms[aname] = _run_arm(
                aname,
                adapter=adapter,
                rows_by_id=rows_by_id,
                neutral_lufs_by_voice=neutral_lufs_by_voice,
                dose_scale=ds,
                cal_data=base_cal,
                temperature=0.25,
                expressive_temperature=None,
                include_whisper=True,
                include_expressive=True,
                parakeet=parakeet,
                whisper=whisper,
                wespeaker=wespeaker,
                ref_wesp=ref_wesp,
                save_wavs=args.save_wavs,
            )

        best_dose_arm = max(dose_arms.values(), key=_arm_score)
        best_arm = best_dose_arm
        chosen_dose_scale = float(best_dose_arm["dose_scale"])

        # 3. Targeted ONE by_speaker calibration pass if any voice failed <2/3 at 1.2x while >=1 voice fired
        arm_12 = dose_arms["dose_1.2"]
        failing_12 = {
            pid: info for pid, info in arm_12["whisper_by_id"].items() if not info["majority_fire"]
        }
        if failing_12 and arm_12["whisper_majority_voices"] >= 1:
            print(f"[wave3-3.1] Targeted by_speaker calibration pass for failing voices at 1.2x: {sorted(failing_12.keys())}", flush=True)
            tuned_cal = copy.deepcopy(base_cal)
            deliv_by_spk = tuned_cal.setdefault("delivery", {}).setdefault("by_speaker", {})
            # Scale up every voice to base*best_scale first? Keep other voices at best_dose_arm effective dose,
            # boost failing voices per empirical projection weakness (Wyatt 0.5245 -> ~1.70, Cillian 1.282 -> ~1.45, others +0.25).
            for pid_w in WHISPER_IDS:
                v_full = rows_by_id[pid_w]["voice"]
                v_short = _short_voice(v_full)
                base_d = float(deliv_by_spk.get(v_full, {}).get("whisper", 1.0))
                if pid_w in failing_12:
                    if v_short == "Wyatt":
                        new_d = round(max(1.70, base_d * 1.38), 3)
                    elif v_short == "Cillian":
                        new_d = round(max(1.45, base_d * 1.26), 3)
                    else:
                        new_d = round(max(base_d * 1.35, base_d + 0.25), 3)
                else:
                    # Preserve winning dose_scale for already-firing voices
                    new_d = round(base_d * chosen_dose_scale, 3)
                deliv_by_spk.setdefault(v_full, {})["whisper"] = new_d
            # Scale non-whisper delivery/expressive defaults cleanly to chosen_dose_scale so dose_scale=1.0 reproduces best arm
            for sec_name, keys in (("delivery", ("urgent_shout", "irony_warm", "paralinguistic")), ("expressive", ("61b_acting",))):
                sec = tuned_cal.get(sec_name)
                if isinstance(sec, dict):
                    if isinstance(sec.get("default"), dict):
                        for k in keys:
                            if k in sec["default"]:
                                sec["default"][k] = round(float(sec["default"][k]) * chosen_dose_scale, 3)
                    if isinstance(sec.get("by_speaker"), dict):
                        for spk_d in sec["by_speaker"].values():
                            for k in keys:
                                if k in spk_d:
                                    spk_d[k] = round(float(spk_d[k]) * chosen_dose_scale, 3)

            targeted_arm = _run_arm(
                "targeted_by_speaker",
                adapter=adapter,
                rows_by_id=rows_by_id,
                neutral_lufs_by_voice=neutral_lufs_by_voice,
                dose_scale=1.0,
                cal_data=tuned_cal,
                temperature=0.25,
                expressive_temperature=None,
                include_whisper=True,
                include_expressive=True,
                parakeet=parakeet,
                whisper=whisper,
                wespeaker=wespeaker,
                ref_wesp=ref_wesp,
                save_wavs=args.save_wavs,
            )
            if _arm_score(targeted_arm) > _arm_score(best_dose_arm):
                best_arm = targeted_arm
                chosen_cal = tuned_cal
                chosen_dose_scale = 1.0
                chosen_cal_note = f"targeted_by_speaker_from_{best_dose_arm['arm']}"
            else:
                # Still keep targeted_arm recorded; materialize chosen_dose_scale into chosen_cal? No, keep exact cal + dose_scale.
                pass

        # 4. Expressive temperature A/B: T=0.25 uniform vs T=0.25 / exp=0.35 on the 5 expressive prompts
        print("[wave3-3.1] Running expressive temp A/B (T=0.25 vs T=0.25/exp=0.35)...", flush=True)
        temp_ab_arms["t025_uniform"] = {
            "arm": "t025_uniform",
            "temperature": 0.25,
            "expressive_temperature": None,
            "expressive_wespk_mean": best_arm["expressive_wespk_mean"],
            "expressive_wer_whisper_mean": best_arm["expressive_wer_whisper_mean"],
            "expressive_rms_dr_mean": best_arm["expressive_rms_dr_mean"],
            "expressive_f0_iqr_mean": best_arm["expressive_f0_iqr_mean"],
            "expressive_by_id": best_arm["expressive_by_id"],
        }
        t_ab_35 = _run_arm(
            "t025_exp035",
            adapter=adapter,
            rows_by_id=rows_by_id,
            neutral_lufs_by_voice=neutral_lufs_by_voice,
            dose_scale=chosen_dose_scale,
            cal_data=chosen_cal,
            temperature=0.25,
            expressive_temperature=0.35,
            include_whisper=False,
            include_expressive=True,
            parakeet=parakeet,
            whisper=whisper,
            wespeaker=wespeaker,
            ref_wesp=ref_wesp,
            save_wavs=args.save_wavs,
        )
        temp_ab_arms["t025_exp035"] = {
            "arm": "t025_exp035",
            "temperature": 0.25,
            "expressive_temperature": 0.35,
            "expressive_wespk_mean": t_ab_35["expressive_wespk_mean"],
            "expressive_wer_whisper_mean": t_ab_35["expressive_wer_whisper_mean"],
            "expressive_rms_dr_mean": t_ab_35["expressive_rms_dr_mean"],
            "expressive_f0_iqr_mean": t_ab_35["expressive_f0_iqr_mean"],
            "expressive_by_id": t_ab_35["expressive_by_id"],
        }

        kv_receipt = _parse_kv_receipt(adapter._log_file)
    finally:
        monitor_stats = monitor.stop()
        adapter.close()

    # Pick winning expressive temp (prefer exp=0.35 only if WER <= 0.05 & WeSpk drop <= 0.02 & DR improves meaningfully)
    u25 = temp_ab_arms["t025_uniform"]
    e35 = temp_ab_arms["t025_exp035"]
    u25_wer = u25.get("expressive_wer_whisper_mean")
    e35_wer = e35.get("expressive_wer_whisper_mean")
    u25_wespk = u25.get("expressive_wespk_mean")
    e35_wespk = e35.get("expressive_wespk_mean")
    u25_dr = u25.get("expressive_rms_dr_mean")
    e35_dr = e35.get("expressive_rms_dr_mean")
    use_exp035 = bool(
        e35_wer is not None
        and float(e35_wer) <= max(0.05, (float(u25_wer) + 0.01) if u25_wer is not None else 0.05)
        and e35_wespk is not None
        and u25_wespk is not None
        and float(e35_wespk) >= float(u25_wespk) - 0.02
        and e35_dr is not None
        and u25_dr is not None
        and float(e35_dr) >= float(u25_dr) + 0.5
    )
    winning_exp_temp = 0.35 if use_exp035 else None

    # Save chosen calibration JSON (with embedded Wave 3 selection metadata)
    cal_payload = {
        "schema": "voiceai.steer_v15_cal/1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_report": str(args.base_calibration),
        "selection_note": chosen_cal_note,
        "recommended_dose_scale": chosen_dose_scale,
        "recommended_temperature": 0.25,
        "recommended_expressive_temperature": winning_exp_temp,
        "calibrations": chosen_cal,
    }
    args.out_cal.parent.mkdir(parents=True, exist_ok=True)
    args.out_cal.write_text(json.dumps(cal_payload, indent=2) + "\n", encoding="utf-8")

    all_rss = [a["peak_rss_mib"] for a in dose_arms.values()]
    if targeted_arm:
        all_rss.append(targeted_arm["peak_rss_mib"])
    peak_rss_mib = round(max(all_rss + [float(monitor_stats.get("peak_rss_mb") or 0.0)]), 1)
    peak_ded_mib = monitor_stats.get("peak_dedicated_mib")
    shared_spill = monitor_stats.get("shared_vram_spill")

    gate_pass = bool(
        best_arm["whisper_majority_voices"] >= 4
        and (best_arm["whisper_wer_mean"] is not None and best_arm["whisper_wer_mean"] <= 0.12)
        and peak_rss_mib <= 900.0
        and (peak_ded_mib is not None and float(peak_ded_mib) < 500.0)
        and shared_spill is False
    )

    report = {
        "schema": "voiceai.wave3_dose_sanity/1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "backbone_gguf": str(args.backbone_gguf),
        "steer_gguf": str(args.steer_gguf),
        "base_calibration": str(args.base_calibration),
        "available_controls": list(adapter.available_controls),
        "kv_receipt": kv_receipt,
        "vram_monitor": monitor_stats,
        "peak_rss_mib": peak_rss_mib,
        "gate_pass": gate_pass,
        "winning_config": {
            "arm": best_arm["arm"],
            "selection_note": chosen_cal_note,
            "dose_scale": chosen_dose_scale,
            "temperature": 0.25,
            "expressive_temperature": winning_exp_temp,
            "whisper_majority_voices": best_arm["whisper_majority_voices"],
            "whisper_total_voices": best_arm["whisper_total_voices"],
            "whisper_wer_mean": best_arm["whisper_wer_mean"],
            "expressive_wespk_mean": best_arm["expressive_wespk_mean"],
            "calibration_path": str(args.out_cal),
        },
        "neutral_by_id": neutral_by_id,
        "neutral_lufs_by_voice": neutral_lufs_by_voice,
        "dose_arms": dose_arms,
        "targeted_by_speaker_arm": targeted_arm,
        "expressive_temp_ab": temp_ab_arms,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n[wave3-3.1] DONE in {report['elapsed_s']}s | gate_pass={gate_pass} | "
        f"winner={best_arm['arm']} (dose={chosen_dose_scale}, exp_temp={winning_exp_temp}) | "
        f"whisper={best_arm['whisper_majority_voices']}/5 wer_w={best_arm['whisper_wer_mean']} | "
        f"expr_wespk={best_arm['expressive_wespk_mean']} | rss={peak_rss_mib} MiB | "
        f"vram_ded={peak_ded_mib} MiB spill={shared_spill} | kv_no_4608={kv_receipt.get('no_4608_fallback')}",
        flush=True,
    )
    print(f"[wave3-3.1] Wrote {args.out_json} and {args.out_cal}", flush=True)


if __name__ == "__main__":
    main()
