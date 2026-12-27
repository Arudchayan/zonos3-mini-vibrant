"""Automated Teacher-grounded PASS/FAIL gate verifier for ZONOS3-Mini V1.5.

Evaluates:
  1. `eval-v1` run(s) (`results.json`):
     - Whisper fire (n=5 voices: savannah_07, imogen_07, cillian_08, wyatt_07, rupert_08):
       >= 4/5 voices hitting ((delta_lufs_vs_voice_neutral <= -6.0 and spectral_tilt_db <= 0.0)
       or (delta_lufs_vs_voice_neutral <= -8.0)) with wer_whisper <= 0.12.
       Per-voice neutral LUFS mean is computed directly from each voice's `bucket == "neutral"` rows.
     - `short_ack`: eos_runaway <= 2/18 (re-checked via `eval_v1_metrics.compute_babble_or_runaway`
       on BOTH `hyp_parakeet` and `hyp_whisper`, plus audio post-gap rebound when WAV exists),
       `short_ack_wespk >= 0.55`, `short_ack_wer_whisper <= 0.05`.
     - `eval-v1` integrity: `empty_or_silent == 0`, `tag_read_aloud == 0`,
       `literal_retained == "18/18"`, dual micro-WER (`wer_parakeet` & `wer_whisper`) <= 0.040.
     - Edge perf: `peak_rss_mib <= 900.0`, `peak_dedicated_mib < 500.0` and
       `shared_vram_spill == False`, `rtf_p50 <= 0.30`, `ttfa_raw_p50_ms <= 160.0`.
  2. Optional Gate A JSON (`--gate-a-json`):
     - `real_human_20` WeSpk >= 0.667
     - `seed_tts_en` WER <= stock and WeSpk >= stock - 0.01
     - `emergent_tts` non-null `audiobox_ce >= stock` and `audiobox_pq >= stock - 0.05`
  3. Optional Wave 1 A/B JSON (`--wave1-json`):
     - Validates ID-keyed structure and summarizes Wave 1A / 1B / 1C checks.

STRICT ID-KEYED OUTPUT:
  Never prints or returns bare unlabeled lists of per-clip numbers. Every per-clip
  metric is explicitly keyed as `{prompt_id: {...}}`.

Usage:
    uv run python benchmarks/verify_v15_gate.py --eval-v1-run data/voice_lab/eval_v1_runs/v15_mix_t025_s1
    uv run python benchmarks/verify_v15_gate.py --eval-v1-run dir1 --eval-v1-run dir2 --gate-a-json benchmarks/results/v15_gate_a_eval.json
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any

import numpy as np
import soundfile as sf

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT_DIR / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from eval_v1_metrics import compute_babble_or_runaway, compute_tag_read_aloud  # noqa: E402
from eval_v1_spec import extract_tags  # noqa: E402
from utils import compute_wer, percentile  # noqa: E402

WHISPER_PROMPT_IDS: tuple[str, ...] = (
    "savannah_07",
    "imogen_07",
    "cillian_08",
    "wyatt_07",
    "rupert_08",
)

# Automated Teacher-grounded PASS/FAIL thresholds
WHISPER_MIN_FIRE_VOICES = 4
WHISPER_EXPECTED_VOICES = 5
WHISPER_DELTA_LUFS_WITH_TILT = -6.0
WHISPER_SPECTRAL_TILT_MAX = 0.0
WHISPER_DELTA_LUFS_STRONG = -8.0
WHISPER_ACOUSTIC_TILT_MAX = -4.0
WHISPER_ACOUSTIC_DELTA_TILT_MAX = -12.0
WHISPER_MAX_WER = 0.12

SHORT_ACK_MAX_EOS_RUNAWAY = 2
SHORT_ACK_EXPECTED_TOTAL = 18
SHORT_ACK_MIN_WESPK = 0.55
SHORT_ACK_MAX_WER_WHISPER = 0.05

INTEGRITY_MAX_DUAL_WER = 0.040
INTEGRITY_EXPECTED_LITERAL = "18/18"

EDGE_MAX_PEAK_RSS_MIB = 900.0
EDGE_MAX_DEDICATED_VRAM_MIB = 500.0  # strict < 500.0
EDGE_MAX_RTF_P50 = 0.30
EDGE_MAX_TTFA_RAW_P50_MS = 160.0

GATE_A_MIN_RH20_WESPK = 0.667
GATE_A_SEED_WESPK_TOL = 0.01
GATE_A_EMERGENT_PQ_TOL = 0.05


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _short_voice(voice: str) -> str:
    return str(voice or "").split("_", 1)[0]


def _resolve_results_file(path: pathlib.Path) -> pathlib.Path:
    if path.is_dir():
        cand = path / "results.json"
        if not cand.is_file():
            raise FileNotFoundError(f"Missing results.json in run directory: {path}")
        return cand
    if path.is_file():
        return path
    raise FileNotFoundError(f"Run path does not exist: {path}")


def _resolve_wav_path(raw_wav: Any, run_dir: pathlib.Path) -> pathlib.Path | None:
    if not raw_wav:
        return None
    p = pathlib.Path(str(raw_wav))
    if p.is_file():
        return p
    cand_root = ROOT_DIR / p
    if cand_root.is_file():
        return cand_root
    cand_local = run_dir / p.name
    if cand_local.is_file():
        return cand_local
    return None


def _is_row_ok(row: dict[str, Any]) -> bool:
    return not bool(row.get("error")) and not bool(row.get("empty_or_silent"))


def is_whisper_fire(
    delta_lufs_vs_voice_neutral: float | None,
    spectral_tilt_db: float | None,
    wer_whisper: float | None,
    *,
    empty_or_silent: bool = False,
) -> tuple[bool, str]:
    """Check Teacher-grounded whisper fire criterion for a single `[whisper]` prompt."""
    if empty_or_silent:
        return False, "empty_or_silent"
    if not _is_finite_num(delta_lufs_vs_voice_neutral):
        return False, "missing_delta_lufs"
    if not _is_finite_num(wer_whisper):
        return False, "missing_wer_whisper"
    dl = float(delta_lufs_vs_voice_neutral)
    ww = float(wer_whisper)
    if ww > WHISPER_MAX_WER + 1e-9:
        return False, f"wer_whisper={ww:.4f}>{WHISPER_MAX_WER}"
    if dl <= WHISPER_DELTA_LUFS_STRONG + 1e-9:
        return True, "delta_lufs<=-8.0"
    if (
        _is_finite_num(spectral_tilt_db)
        and dl <= WHISPER_DELTA_LUFS_WITH_TILT + 1e-9
        and float(spectral_tilt_db) <= WHISPER_SPECTRAL_TILT_MAX + 1e-9
    ):
        return True, "delta_lufs<=-6.0_and_tilt<=0.0"
    return False, "acoustic_threshold_not_met"


def is_whisper_fire_acoustic(
    delta_lufs_vs_voice_neutral: float | None,
    spectral_tilt_db: float | None,
    delta_tilt_vs_voice_neutral: float | None,
    wer_whisper: float | None,
    *,
    empty_or_silent: bool = False,
) -> tuple[bool, str]:
    """Co-reported acoustic whisper diagnostic accounting for close-mic unvoiced whispers.

    K-weighted ITU-R BS.1770 LUFS boosts 1-4 kHz energy by ~+4 dB, so close-mic unvoiced
    whispers (including 61B Teacher `wyatt_07`, dLUFS=+0.29) can miss LUFS-only thresholds.
    """
    fired_lufs, reason_lufs = is_whisper_fire(
        delta_lufs_vs_voice_neutral,
        spectral_tilt_db,
        wer_whisper,
        empty_or_silent=empty_or_silent,
    )
    if fired_lufs:
        return True, reason_lufs
    if empty_or_silent:
        return False, "empty_or_silent"
    if not _is_finite_num(wer_whisper):
        return False, "missing_wer_whisper"
    ww = float(wer_whisper)
    if ww > WHISPER_MAX_WER + 1e-9:
        return False, f"wer_whisper={ww:.4f}>{WHISPER_MAX_WER}"
    if (
        _is_finite_num(spectral_tilt_db)
        and _is_finite_num(delta_tilt_vs_voice_neutral)
        and float(spectral_tilt_db) <= WHISPER_ACOUSTIC_TILT_MAX + 1e-9
        and float(delta_tilt_vs_voice_neutral) <= WHISPER_ACOUSTIC_DELTA_TILT_MAX + 1e-9
    ):
        return True, "tilt<=-4.0_and_delta_tilt<=-12.0"
    return False, reason_lufs


def evaluate_eval_v1_run(run_path: pathlib.Path | str) -> dict[str, Any]:
    """Compute strict ID-keyed metrics and Teacher-grounded PASS/FAIL gates for one eval-v1 run."""
    res_file = _resolve_results_file(pathlib.Path(run_path))
    run_dir = res_file.parent
    payload = json.loads(res_file.read_text(encoding="utf-8"))
    meta = payload.get("meta") or {}
    summary = payload.get("summary") or {}
    results: list[dict[str, Any]] = list(payload.get("results") or [])
    run_id = str(meta.get("run_id") or run_dir.name)

    # 1. Per-voice neutral LUFS and spectral tilt means computed directly from `bucket == "neutral"` rows
    neutral_lufs_rows: dict[str, dict[str, float]] = {}
    neutral_tilt_rows: dict[str, dict[str, float]] = {}
    for row in results:
        if row.get("bucket") != "neutral" or not _is_row_ok(row):
            continue
        pid = str(row["id"])
        voice_full = str(row.get("voice") or "")
        if _is_finite_num(row.get("lufs")):
            neutral_lufs_rows.setdefault(voice_full, {})[pid] = round(float(row["lufs"]), 3)
        if _is_finite_num(row.get("spectral_tilt_db")):
            neutral_tilt_rows.setdefault(voice_full, {})[pid] = round(float(row["spectral_tilt_db"]), 3)

    voice_neutral_lufs: dict[str, dict[str, Any]] = {}
    for v_full, pid_map in sorted(neutral_lufs_rows.items()):
        vals = list(pid_map.values())
        tilt_map = neutral_tilt_rows.get(v_full, {})
        tilt_vals = list(tilt_map.values())
        voice_neutral_lufs[_short_voice(v_full)] = {
            "voice_id": v_full,
            "n_neutral": len(vals),
            "mean_lufs": round(float(np.mean(vals)), 3) if vals else None,
            "mean_spectral_tilt_db": round(float(np.mean(tilt_vals)), 3) if tilt_vals else None,
            "by_prompt_id": dict(sorted(pid_map.items())),
        }

    # 2. Whisper fire gate (n=5 voices, strictly keyed by prompt_id)
    rows_by_id = {str(r["id"]): r for r in results}
    whisper_ids_ordered: list[str] = [pid for pid in WHISPER_PROMPT_IDS if pid in rows_by_id]
    for row in results:
        pid = str(row["id"])
        if pid not in whisper_ids_ordered and "[whisper]" in str(row.get("text") or "").lower():
            whisper_ids_ordered.append(pid)

    whisper_by_id: dict[str, dict[str, Any]] = {}
    whisper_fired_by_voice: dict[str, bool] = {}
    whisper_acoustic_fired_by_voice: dict[str, bool] = {}
    for pid in whisper_ids_ordered:
        row = rows_by_id[pid]
        voice_full = str(row.get("voice") or "")
        v_short = _short_voice(voice_full)
        neu_info = voice_neutral_lufs.get(v_short)
        neu_mean = neu_info["mean_lufs"] if neu_info else None
        neu_tilt_mean = neu_info.get("mean_spectral_tilt_db") if neu_info else None
        lufs_val = round(float(row["lufs"]), 3) if _is_finite_num(row.get("lufs")) else None
        delta_lufs = (
            round(lufs_val - float(neu_mean), 3)
            if (lufs_val is not None and neu_mean is not None)
            else None
        )
        tilt_val = (
            round(float(row["spectral_tilt_db"]), 3)
            if _is_finite_num(row.get("spectral_tilt_db"))
            else None
        )
        delta_tilt = (
            round(tilt_val - float(neu_tilt_mean), 3)
            if (tilt_val is not None and neu_tilt_mean is not None)
            else None
        )
        if _is_finite_num(row.get("wer_whisper")):
            wer_w = round(float(row["wer_whisper"]), 4)
        else:
            wer_w = compute_wer(
                [str(row.get("plain_text") or "")],
                [str(row.get("hyp_whisper") or "") if _is_row_ok(row) else ""],
            )
        wer_p = (
            round(float(row["wer_parakeet"]), 4)
            if _is_finite_num(row.get("wer_parakeet"))
            else compute_wer(
                [str(row.get("plain_text") or "")],
                [str(row.get("hyp_parakeet") or "") if _is_row_ok(row) else ""],
            )
        )
        fired, reason = is_whisper_fire(
            delta_lufs,
            tilt_val,
            wer_w,
            empty_or_silent=not _is_row_ok(row),
        )
        fired_acoustic, reason_acoustic = is_whisper_fire_acoustic(
            delta_lufs,
            tilt_val,
            delta_tilt,
            wer_w,
            empty_or_silent=not _is_row_ok(row),
        )
        whisper_by_id[pid] = {
            "voice": v_short,
            "voice_id": voice_full,
            "lufs": lufs_val,
            "voice_neutral_lufs_mean": neu_mean,
            "delta_lufs_vs_voice_neutral": delta_lufs,
            "spectral_tilt_db": tilt_val,
            "voice_neutral_tilt_mean": neu_tilt_mean,
            "delta_tilt_vs_voice_neutral": delta_tilt,
            "wer_whisper": wer_w,
            "wer_parakeet": wer_p,
            "sim_independent": round(float(row["sim_independent"]), 4)
            if _is_finite_num(row.get("sim_independent"))
            else None,
            "empty_or_silent": not _is_row_ok(row),
            "fired": fired,
            "reason": reason,
            "fired_acoustic": fired_acoustic,
            "reason_acoustic": reason_acoustic,
        }
        whisper_fired_by_voice[v_short] = whisper_fired_by_voice.get(v_short, False) or fired
        whisper_acoustic_fired_by_voice[v_short] = (
            whisper_acoustic_fired_by_voice.get(v_short, False) or fired_acoustic
        )

    whisper_fired_voices = sum(1 for v in whisper_fired_by_voice.values() if v)
    whisper_acoustic_fired_voices = sum(1 for v in whisper_acoustic_fired_by_voice.values() if v)
    whisper_total_voices = len(whisper_fired_by_voice)
    missing_canonical_whisper = {
        pid: "missing_from_run" for pid in WHISPER_PROMPT_IDS if pid not in whisper_by_id
    }
    whisper_gate_pass = (
        whisper_total_voices >= WHISPER_EXPECTED_VOICES
        and whisper_fired_voices >= WHISPER_MIN_FIRE_VOICES
        and not missing_canonical_whisper
    )
    whisper_acoustic_pass = (
        whisper_total_voices >= WHISPER_EXPECTED_VOICES
        and whisper_acoustic_fired_voices >= WHISPER_MIN_FIRE_VOICES
        and not missing_canonical_whisper
    )

    # 3. short_ack gate (re-checked with compute_babble_or_runaway on BOTH hyp_parakeet & hyp_whisper)
    short_ack_rows = [r for r in results if r.get("bucket") == "short_ack"]
    short_ack_by_id: dict[str, dict[str, Any]] = {}
    for row in short_ack_rows:
        pid = str(row["id"])
        ok_row = _is_row_ok(row)
        plain = str(row.get("plain_text") or "")
        hyp_w = str(row.get("hyp_whisper") or "")
        hyp_p = str(row.get("hyp_parakeet") or "")
        audio_s = float(row.get("audio_s") or 0.0)
        hit_cap = bool(row.get("hit_cap", False))
        audio_arr = None
        sr = int(row.get("sample_rate") or 44100)
        wav_path = _resolve_wav_path(row.get("raw_wav"), run_dir)
        if ok_row and wav_path is not None:
            try:
                audio_arr, sr = sf.read(wav_path, dtype="float32", always_2d=False)
                if audio_arr.ndim == 2:
                    audio_arr = audio_arr.mean(axis=1)
            except Exception:
                audio_arr = None
        babble_text_dual = compute_babble_or_runaway(
            plain,
            hyp_w,
            audio_s,
            hit_cap,
            bucket="short_ack",
            hyp_p=hyp_p,
        )
        babble_full = compute_babble_or_runaway(
            plain,
            hyp_w,
            audio_s,
            hit_cap,
            bucket="short_ack",
            hyp_p=hyp_p,
            audio=audio_arr,
            sr=sr,
        )
        stored_eos = bool(row.get("eos_runaway"))
        eos_flag = stored_eos or babble_full
        sim_w = round(float(row["sim_independent"]), 4) if (ok_row and _is_finite_num(row.get("sim_independent"))) else 0.0
        wer_w = (
            round(float(row["wer_whisper"]), 4)
            if (ok_row and _is_finite_num(row.get("wer_whisper")))
            else compute_wer([plain], [hyp_w if ok_row else ""])
        )
        wer_p = (
            round(float(row["wer_parakeet"]), 4)
            if (ok_row and _is_finite_num(row.get("wer_parakeet")))
            else compute_wer([plain], [hyp_p if ok_row else ""])
        )
        short_ack_by_id[pid] = {
            "voice": _short_voice(str(row.get("voice") or "")),
            "plain_text": plain,
            "hyp_parakeet": hyp_p,
            "hyp_whisper": hyp_w,
            "audio_s": round(audio_s, 3),
            "eos_runaway": eos_flag,
            "stored_eos_runaway": stored_eos,
            "babble_dual_asr": babble_text_dual,
            "babble_with_audio": babble_full,
            "sim_independent": sim_w,
            "wer_whisper": wer_w,
            "wer_parakeet": wer_p,
            "empty_or_silent": not ok_row,
        }

    n_short_ack = len(short_ack_by_id)
    short_ack_eos = sum(1 for v in short_ack_by_id.values() if v["eos_runaway"])
    short_ack_eos_pass = (
        n_short_ack > 0
        and short_ack_eos <= SHORT_ACK_MAX_EOS_RUNAWAY
        and (short_ack_eos / n_short_ack) <= (SHORT_ACK_MAX_EOS_RUNAWAY / SHORT_ACK_EXPECTED_TOTAL + 1e-9)
    )
    short_ack_wespk = (
        round(float(np.mean([v["sim_independent"] for v in short_ack_by_id.values()])), 4)
        if n_short_ack > 0
        else None
    )
    short_ack_wespk_pass = short_ack_wespk is not None and short_ack_wespk >= SHORT_ACK_MIN_WESPK - 1e-9
    short_ack_wer_w = (
        compute_wer(
            [str(r.get("plain_text") or "") for r in short_ack_rows],
            [str(r.get("hyp_whisper") or "") if _is_row_ok(r) else "" for r in short_ack_rows],
        )
        if short_ack_rows
        else None
    )
    short_ack_wer_w_pass = (
        short_ack_wer_w is not None and short_ack_wer_w <= SHORT_ACK_MAX_WER_WHISPER + 1e-9
    )

    # 4. eval-v1 integrity gate
    empty_by_id: dict[str, dict[str, Any]] = {}
    tag_leak_by_id: dict[str, dict[str, Any]] = {}
    literal_by_id: dict[str, dict[str, Any]] = {}
    for row in results:
        pid = str(row["id"])
        ok_row = _is_row_ok(row)
        if not ok_row:
            empty_by_id[pid] = {
                "empty_or_silent": bool(row.get("empty_or_silent")),
                "error": row.get("error"),
            }
        tags = extract_tags(str(row.get("text") or ""))
        recomputed_leak = (
            compute_tag_read_aloud(
                tags,
                str(row.get("plain_text") or ""),
                str(row.get("hyp_parakeet") or ""),
                str(row.get("hyp_whisper") or ""),
            )
            if (ok_row and tags)
            else False
        )
        if bool(row.get("tag_read_aloud")) or recomputed_leak:
            tag_leak_by_id[pid] = {
                "stored": bool(row.get("tag_read_aloud")),
                "recomputed": recomputed_leak,
                "text": row.get("text"),
                "hyp_parakeet": row.get("hyp_parakeet"),
                "hyp_whisper": row.get("hyp_whisper"),
            }
        if row.get("bucket") == "literal_negative" or row.get("literal_word_retained") is not None:
            retained = bool(ok_row and row.get("literal_word_retained") is True)
            literal_by_id[pid] = {
                "retained": retained,
                "plain_text": row.get("plain_text"),
                "hyp_parakeet": row.get("hyp_parakeet"),
                "hyp_whisper": row.get("hyp_whisper"),
            }

    empty_or_silent_count = len(empty_by_id)
    tag_read_aloud_count = len(tag_leak_by_id)
    lit_ok = sum(1 for v in literal_by_id.values() if v["retained"])
    lit_tot = len(literal_by_id)
    literal_retained_str = f"{lit_ok}/{lit_tot}" if lit_tot > 0 else str(summary.get("literal_retained") or "0/0")

    all_refs = [str(r.get("plain_text") or "") for r in results]
    wer_parakeet = (
        compute_wer(all_refs, [str(r.get("hyp_parakeet") or "") if _is_row_ok(r) else "" for r in results])
        if results
        else None
    )
    wer_whisper = (
        compute_wer(all_refs, [str(r.get("hyp_whisper") or "") if _is_row_ok(r) else "" for r in results])
        if results
        else None
    )
    dual_wer_pass = (
        wer_parakeet is not None
        and wer_whisper is not None
        and wer_parakeet <= INTEGRITY_MAX_DUAL_WER + 1e-9
        and wer_whisper <= INTEGRITY_MAX_DUAL_WER + 1e-9
    )

    # 5. Edge performance gate
    ok_rows = [r for r in results if _is_row_ok(r)]
    vram_mon = summary.get("vram_monitor") or {}
    rss_candidates = [
        float(v)
        for v in (
            max((float(r["peak_rss_mib"]) for r in results if _is_finite_num(r.get("peak_rss_mib"))), default=None),
            summary.get("peak_rss_mib"),
            vram_mon.get("peak_rss_mb"),
        )
        if _is_finite_num(v)
    ]
    peak_rss_mib = round(max(rss_candidates), 1) if rss_candidates else None
    peak_rss_pass = peak_rss_mib is not None and peak_rss_mib <= EDGE_MAX_PEAK_RSS_MIB + 1e-9

    peak_dedicated_mib = (
        round(float(vram_mon["peak_dedicated_mib"]), 1)
        if _is_finite_num(vram_mon.get("peak_dedicated_mib"))
        else None
    )
    shared_vram_spill = vram_mon.get("shared_vram_spill")
    vram_pass = (
        peak_dedicated_mib is not None
        and peak_dedicated_mib < EDGE_MAX_DEDICATED_VRAM_MIB
        and shared_vram_spill is False
    )

    rtf_vals = [float(r["rtf"]) for r in ok_rows if _is_finite_num(r.get("rtf"))]
    rtf_p50 = (
        percentile(rtf_vals, 0.5)
        if rtf_vals
        else (round(float(summary["rtf_p50"]), 2) if _is_finite_num(summary.get("rtf_p50")) else None)
    )
    rtf_pass = rtf_p50 is not None and rtf_p50 <= EDGE_MAX_RTF_P50 + 1e-9

    ttfa_vals = [float(r["ttfa_raw_ms"]) for r in ok_rows if _is_finite_num(r.get("ttfa_raw_ms"))]
    ttfa_raw_p50_ms = (
        percentile(ttfa_vals, 0.5)
        if ttfa_vals
        else (
            round(float(summary["ttfa_raw_p50_ms"]), 2)
            if _is_finite_num(summary.get("ttfa_raw_p50_ms"))
            else None
        )
    )
    ttfa_pass = ttfa_raw_p50_ms is not None and ttfa_raw_p50_ms <= EDGE_MAX_TTFA_RAW_P50_MS + 1e-9

    gates: dict[str, dict[str, Any]] = {
        "whisper_fire": {
            "passed": whisper_gate_pass,
            "value": f"{whisper_fired_voices}/{whisper_total_voices}",
            "fired_voices": whisper_fired_voices,
            "total_voices": whisper_total_voices,
            "threshold": f">= {WHISPER_MIN_FIRE_VOICES}/{WHISPER_EXPECTED_VOICES} voices",
            "by_voice": whisper_fired_by_voice,
        },
        "short_ack_eos_runaway": {
            "passed": short_ack_eos_pass,
            "value": f"{short_ack_eos}/{n_short_ack}",
            "count": short_ack_eos,
            "total": n_short_ack,
            "threshold": f"<= {SHORT_ACK_MAX_EOS_RUNAWAY}/{SHORT_ACK_EXPECTED_TOTAL}",
            "flagged_by_id": {pid: v for pid, v in short_ack_by_id.items() if v["eos_runaway"]},
        },
        "short_ack_wespk": {
            "passed": short_ack_wespk_pass,
            "value": short_ack_wespk,
            "threshold": f">= {SHORT_ACK_MIN_WESPK:.2f}",
        },
        "short_ack_wer_whisper": {
            "passed": short_ack_wer_w_pass,
            "value": short_ack_wer_w,
            "threshold": f"<= {SHORT_ACK_MAX_WER_WHISPER:.2f}",
        },
        "integrity_empty_or_silent": {
            "passed": empty_or_silent_count == 0 and len(results) > 0,
            "value": empty_or_silent_count,
            "threshold": "== 0",
            "flagged_by_id": empty_by_id,
        },
        "integrity_tag_read_aloud": {
            "passed": tag_read_aloud_count == 0,
            "value": tag_read_aloud_count,
            "threshold": "== 0",
            "flagged_by_id": tag_leak_by_id,
        },
        "integrity_literal_retained": {
            "passed": literal_retained_str == INTEGRITY_EXPECTED_LITERAL,
            "value": literal_retained_str,
            "threshold": f"== {INTEGRITY_EXPECTED_LITERAL}",
            "failed_by_id": {pid: v for pid, v in literal_by_id.items() if not v["retained"]},
        },
        "integrity_dual_micro_wer": {
            "passed": dual_wer_pass,
            "value": {"wer_parakeet": wer_parakeet, "wer_whisper": wer_whisper},
            "threshold": f"both <= {INTEGRITY_MAX_DUAL_WER:.3f}",
        },
        "edge_peak_rss_mib": {
            "passed": peak_rss_pass,
            "value": peak_rss_mib,
            "summary_peak_rss_mib": summary.get("peak_rss_mib"),
            "monitor_peak_rss_mb": vram_mon.get("peak_rss_mb"),
            "threshold": f"<= {EDGE_MAX_PEAK_RSS_MIB:.1f}",
        },
        "edge_vram": {
            "passed": vram_pass,
            "value": {
                "peak_dedicated_mib": peak_dedicated_mib,
                "shared_vram_spill": shared_vram_spill,
            },
            "threshold": f"peak_dedicated_mib < {EDGE_MAX_DEDICATED_VRAM_MIB:.1f} and shared_vram_spill == False",
        },
        "edge_rtf_p50": {
            "passed": rtf_pass,
            "value": rtf_p50,
            "threshold": f"<= {EDGE_MAX_RTF_P50:.2f}",
        },
        "edge_ttfa_raw_p50_ms": {
            "passed": ttfa_pass,
            "value": ttfa_raw_p50_ms,
            "threshold": f"<= {EDGE_MAX_TTFA_RAW_P50_MS:.1f}",
        },
    }

    sections = {
        "whisper_fire": whisper_gate_pass,
        "short_ack": short_ack_eos_pass and short_ack_wespk_pass and short_ack_wer_w_pass,
        "eval_v1_integrity": (
            gates["integrity_empty_or_silent"]["passed"]
            and gates["integrity_tag_read_aloud"]["passed"]
            and gates["integrity_literal_retained"]["passed"]
            and gates["integrity_dual_micro_wer"]["passed"]
        ),
        "edge_perf": peak_rss_pass and vram_pass and rtf_pass and ttfa_pass,
    }

    return {
        "run_id": run_id,
        "results_path": str(res_file),
        "n_total": len(results),
        "n_ok": len(ok_rows),
        "overall_passed": all(sections.values()),
        "sections": sections,
        "gates": gates,
        "diagnostics": {
            "whisper_fire_acoustic": {
                "passed": whisper_acoustic_pass,
                "value": f"{whisper_acoustic_fired_voices}/{whisper_total_voices}",
                "fired_voices": whisper_acoustic_fired_voices,
                "total_voices": whisper_total_voices,
                "threshold": f">= {WHISPER_MIN_FIRE_VOICES}/{WHISPER_EXPECTED_VOICES} voices ((tilt <= -4.0 and dTilt <= -12.0) or dLUFS <= -8.0 or (dLUFS <= -6.0 and tilt <= 0.0)) with wer_whisper <= {WHISPER_MAX_WER}",
                "by_voice": whisper_acoustic_fired_by_voice,
            }
        },
        "voice_neutral_lufs": voice_neutral_lufs,
        "whisper_by_id": whisper_by_id,
        "missing_canonical_whisper": missing_canonical_whisper,
        "short_ack_by_id": short_ack_by_id,
    }


def _pick_metric(entry: dict[str, Any] | None, *keys: str) -> float | None:
    if not isinstance(entry, dict):
        return None
    for k in keys:
        if _is_finite_num(entry.get(k)):
            return round(float(entry[k]), 4)
    return None


def _detect_candidate_engine(payload: dict[str, Any], baseline_engine: str = "stock") -> str | None:
    sota = payload.get("sota_public") or {}
    seed = sota.get("seed_tts_en") or payload.get("seed_tts_en") or {}
    emergent = sota.get("emergent_tts") or payload.get("emergent_tts") or {}
    rh = payload.get("real_human_20") or {}

    for preferred in ("v15_mix", "v15_q8", "v15"):
        if preferred in rh or preferred in seed or preferred in emergent:
            return preferred
    for container in (seed, emergent, rh):
        if isinstance(container, dict):
            for eng in sorted(container.keys()):
                if eng != baseline_engine:
                    return eng
    return None


def evaluate_gate_a(
    gate_a_payload: dict[str, Any],
    *,
    candidate_engine: str | None = None,
    baseline_engine: str = "stock",
) -> dict[str, Any]:
    """Evaluate Gate A PASS/FAIL thresholds on `real_human_20`, `seed_tts_en`, and `emergent_tts`."""
    cand = candidate_engine or _detect_candidate_engine(gate_a_payload, baseline_engine=baseline_engine)
    rh = gate_a_payload.get("real_human_20") or {}
    sota = gate_a_payload.get("sota_public") or {}
    seed = sota.get("seed_tts_en") or gate_a_payload.get("seed_tts_en") or {}
    emergent = sota.get("emergent_tts") or gate_a_payload.get("emergent_tts") or {}

    rh_cand = rh.get(cand) if cand else None
    rh_stock = rh.get(baseline_engine)
    rh_wespk = _pick_metric(rh_cand, "wespk_mean", "wespk")
    rh_stock_wespk = _pick_metric(rh_stock, "wespk_mean", "wespk")
    rh_pass = rh_wespk is not None and round(rh_wespk - GATE_A_MIN_RH20_WESPK, 6) >= 0.0

    seed_cand = seed.get(cand) if cand else None
    seed_stock = seed.get(baseline_engine)
    seed_cand_wer = _pick_metric(seed_cand, "wer_whisper_turbo", "wer")
    seed_stock_wer = _pick_metric(seed_stock, "wer_whisper_turbo", "wer")
    seed_wer_pass = (
        seed_cand_wer is not None
        and seed_stock_wer is not None
        and round(seed_cand_wer - seed_stock_wer, 6) <= 0.0
    )
    seed_cand_wespk = _pick_metric(seed_cand, "wespk_mean", "wespk")
    seed_stock_wespk = _pick_metric(seed_stock, "wespk_mean", "wespk")
    seed_wespk_pass = (
        seed_cand_wespk is not None
        and seed_stock_wespk is not None
        and round(seed_cand_wespk - seed_stock_wespk, 6) >= -GATE_A_SEED_WESPK_TOL
    )

    em_cand = emergent.get(cand) if cand else None
    em_stock = emergent.get(baseline_engine)
    em_cand_ce = _pick_metric(em_cand, "audiobox_ce_mean", "audiobox_ce")
    em_stock_ce = _pick_metric(em_stock, "audiobox_ce_mean", "audiobox_ce")
    em_ce_pass = (
        em_cand_ce is not None
        and em_stock_ce is not None
        and round(em_cand_ce - em_stock_ce, 6) >= 0.0
    )
    em_cand_pq = _pick_metric(em_cand, "audiobox_pq_mean", "audiobox_pq")
    em_stock_pq = _pick_metric(em_stock, "audiobox_pq_mean", "audiobox_pq")
    em_pq_pass = (
        em_cand_pq is not None
        and em_stock_pq is not None
        and round(em_cand_pq - em_stock_pq, 6) >= -GATE_A_EMERGENT_PQ_TOL
    )

    gates: dict[str, dict[str, Any]] = {
        "real_human_20_wespk": {
            "passed": rh_pass,
            "value": rh_wespk,
            "stock": rh_stock_wespk,
            "threshold": f">= {GATE_A_MIN_RH20_WESPK:.3f}",
        },
        "seed_tts_en_wer": {
            "passed": seed_wer_pass,
            "value": seed_cand_wer,
            "stock": seed_stock_wer,
            "threshold": "<= stock",
        },
        "seed_tts_en_wespk": {
            "passed": seed_wespk_pass,
            "value": seed_cand_wespk,
            "stock": seed_stock_wespk,
            "delta_vs_stock": round(seed_cand_wespk - seed_stock_wespk, 4)
            if (seed_cand_wespk is not None and seed_stock_wespk is not None)
            else None,
            "threshold": f">= stock - {GATE_A_SEED_WESPK_TOL:.2f}",
        },
        "emergent_tts_audiobox_ce": {
            "passed": em_ce_pass,
            "value": em_cand_ce,
            "stock": em_stock_ce,
            "delta_vs_stock": round(em_cand_ce - em_stock_ce, 4)
            if (em_cand_ce is not None and em_stock_ce is not None)
            else None,
            "threshold": "non-null and >= stock",
        },
        "emergent_tts_audiobox_pq": {
            "passed": em_pq_pass,
            "value": em_cand_pq,
            "stock": em_stock_pq,
            "delta_vs_stock": round(em_cand_pq - em_stock_pq, 4)
            if (em_cand_pq is not None and em_stock_pq is not None)
            else None,
            "threshold": f"non-null and >= stock - {GATE_A_EMERGENT_PQ_TOL:.2f}",
        },
    }

    return {
        "candidate_engine": cand,
        "baseline_engine": baseline_engine,
        "overall_passed": all(g["passed"] for g in gates.values()),
        "gates": gates,
    }


_IGNORED_NUMERIC_LIST_KEYS = frozenset(
    {
        "ci95",
        "ci",
        "seeds",
        "seed_offsets",
        "speaker_cfg_scales",
        "controls_cfg_scales",
        "cfg_scales",
        "scales",
        "temperatures",
        "percentiles",
    }
)


def _find_bare_numeric_lists(obj: Any, prefix: str = "") -> dict[str, int]:
    """Audit a JSON payload for bare unlabeled lists of numbers (excluding known config/CI lists)."""
    found: dict[str, int] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub_key = f"{prefix}.{k}" if prefix else str(k)
            if k in _IGNORED_NUMERIC_LIST_KEYS:
                continue
            found.update(_find_bare_numeric_lists(v, sub_key))
    elif isinstance(obj, list):
        if len(obj) >= 3 and all(_is_finite_num(x) for x in obj):
            found[prefix or "<root>"] = len(obj)
        else:
            for idx, item in enumerate(obj):
                found.update(_find_bare_numeric_lists(item, f"{prefix}[{idx}]"))
    return found


def evaluate_wave1(wave1_payload: dict[str, Any]) -> dict[str, Any]:
    """Validate ID-keyed structure and summarize optional Wave 1 A/B results JSON."""
    bare_lists = _find_bare_numeric_lists(wave1_payload)
    sections_summary: dict[str, Any] = {}
    for key, val in wave1_payload.items():
        if isinstance(val, dict):
            sections_summary[key] = {
                "keys": sorted(str(k) for k in val.keys()),
                "n_entries": len(val),
            }
    return {
        "id_keyed_clean": len(bare_lists) == 0,
        "bare_numeric_lists": bare_lists,
        "sections": sections_summary,
    }


def verify_v15_gates(
    *,
    eval_v1_runs: list[pathlib.Path] | None = None,
    gate_a_json: pathlib.Path | None = None,
    wave1_json: pathlib.Path | None = None,
    candidate_engine: str | None = None,
) -> dict[str, Any]:
    """Run all requested V1.5 gates and return a strictly ID-keyed JSON-serializable report."""
    runs_out: dict[str, Any] = {}
    for rp in eval_v1_runs or []:
        ev = evaluate_eval_v1_run(rp)
        runs_out[ev["run_id"]] = ev

    gate_a_out: dict[str, Any] | None = None
    if gate_a_json is not None:
        gate_a_payload = json.loads(pathlib.Path(gate_a_json).read_text(encoding="utf-8"))
        gate_a_out = evaluate_gate_a(gate_a_payload, candidate_engine=candidate_engine)

    wave1_out: dict[str, Any] | None = None
    if wave1_json is not None:
        wave1_payload = json.loads(pathlib.Path(wave1_json).read_text(encoding="utf-8"))
        wave1_out = evaluate_wave1(wave1_payload)

    overall_flags: list[bool] = [r["overall_passed"] for r in runs_out.values()]
    if gate_a_out is not None:
        overall_flags.append(gate_a_out["overall_passed"])
    if wave1_out is not None:
        overall_flags.append(wave1_out["id_keyed_clean"])

    return {
        "schema": "voiceai.v15_gate_verify/1",
        "overall_passed": bool(overall_flags) and all(overall_flags),
        "eval_v1_runs": runs_out,
        "gate_a": gate_a_out,
        "wave1": wave1_out,
    }


def _tag(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def format_report(report: dict[str, Any]) -> str:
    """Format a clean human-readable scorecard with explicit prompt_id keys on every clip."""
    lines: list[str] = [
        f"=== ZONOS3-Mini V1.5 Gate Verification: {_tag(report['overall_passed'])} ===",
    ]
    for run_id, r in (report.get("eval_v1_runs") or {}).items():
        lines.append("")
        lines.append(f"[eval-v1] {run_id} ({r['n_ok']}/{r['n_total']} OK) -> {_tag(r['overall_passed'])}")
        for gname, g in r["gates"].items():
            lines.append(f"  {_tag(g['passed']):4s}  {gname:28s}  val={g['value']}  req=({g['threshold']})")
        for dname, diag in (r.get("diagnostics") or {}).items():
            lines.append(f"  DIAG  {dname:28s}  val={diag['value']}  ({'PASS' if diag['passed'] else 'FAIL'})  req=({diag['threshold']})")

        lines.append("  Whisper per-prompt attribution (ID-keyed):")
        for pid, w in r["whisper_by_id"].items():
            lines.append(
                f"    {pid:12s} ({w['voice']:8s}): "
                f"lufs={w['lufs']} neu_mean={w['voice_neutral_lufs_mean']} "
                f"dLUFS={w['delta_lufs_vs_voice_neutral']} tilt={w['spectral_tilt_db']} "
                f"dTilt={w.get('delta_tilt_vs_voice_neutral')} "
                f"wer_w={w['wer_whisper']} -> locked={'FIRE' if w['fired'] else 'MISS'} ({w['reason']}) | "
                f"acoustic={'FIRE' if w.get('fired_acoustic') else 'MISS'} ({w.get('reason_acoustic')})"
            )

        flagged_sa = r["gates"]["short_ack_eos_runaway"]["flagged_by_id"]
        if flagged_sa:
            lines.append("  short_ack EOS/babble flagged (ID-keyed):")
            for pid, sa in flagged_sa.items():
                lines.append(
                    f"    {pid:12s} ({sa['voice']:8s}): dur={sa['audio_s']}s "
                    f"wespk={sa['sim_independent']} wer_w={sa['wer_whisper']} "
                    f"stored={sa['stored_eos_runaway']} dual_asr={sa['babble_dual_asr']} "
                    f"with_aud={sa['babble_with_audio']} hp={sa['hyp_parakeet']!r} hw={sa['hyp_whisper']!r}"
                )

    ga = report.get("gate_a")
    if ga is not None:
        lines.append("")
        lines.append(
            f"[Gate A] candidate={ga['candidate_engine']} vs {ga['baseline_engine']} -> {_tag(ga['overall_passed'])}"
        )
        for gname, g in ga["gates"].items():
            lines.append(
                f"  {_tag(g['passed']):4s}  {gname:28s}  val={g['value']}  stock={g.get('stock')}  req=({g['threshold']})"
            )

    w1 = report.get("wave1")
    if w1 is not None:
        lines.append("")
        lines.append(f"[Wave 1] id_keyed_clean={w1['id_keyed_clean']} sections={sorted(w1['sections'].keys())}")
        if w1["bare_numeric_lists"]:
            lines.append(f"  WARN bare numeric lists: {w1['bare_numeric_lists']}")

    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--eval-v1-run",
        action="extend",
        nargs="+",
        type=pathlib.Path,
        default=[],
        help="Path(s) to eval-v1 run directory (or results.json). Repeatable.",
    )
    p.add_argument("--gate-a-json", type=pathlib.Path, default=None, help="Optional Gate A Modal eval JSON.")
    p.add_argument("--wave1-json", type=pathlib.Path, default=None, help="Optional Wave 1 A/B results JSON.")
    p.add_argument("--candidate-engine", type=str, default=None, help="Optional engine key inside Gate A JSON.")
    p.add_argument("--out", type=pathlib.Path, default=None, help="Optional output path for full JSON report.")
    p.add_argument("--json", action="store_true", help="Print full JSON report to stdout instead of text summary.")
    args = p.parse_args()

    if not args.eval_v1_run and args.gate_a_json is None and args.wave1_json is None:
        p.error("Provide at least one of --eval-v1-run, --gate-a-json, or --wave1-json.")

    report = verify_v15_gates(
        eval_v1_runs=args.eval_v1_run,
        gate_a_json=args.gate_a_json,
        wave1_json=args.wave1_json,
        candidate_engine=args.candidate_engine,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))


if __name__ == "__main__":
    main()
