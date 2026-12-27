"""Unit & integration tests for the distill/ pipeline (zero cloud spend)."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "distill"))
sys.path.insert(0, str(ROOT_DIR / "benchmarks"))

from build_prompts import HELD_OUT_CUSTOM_CUES, verify_datasets
from export_and_gate_gguf import evaluate_kill_gates
from modal_teacher import WatchdogState, check_runaway, estimate_cost_usd, filter_pending_prompts
from qc_corpus import evaluate_clip_keep
from train_mini_modal import assert_non_hopper, check_metrics_stability, validate_training_config
from verify_zac1_parity import ZAC_PAD_TOKEN, align_and_score_parity, preshear_to_delayed_f32, unshear_from_delayed


def test_curriculum_zero_overlap() -> None:
    res = verify_datasets()
    assert res["ok"] is True
    assert res["stages"]["stage0"]["count"] == 120
    assert res["stages"]["stage1"]["count"] == 6000
    assert res["stages"]["stage1"]["unique_speakers"] == 30
    assert len(HELD_OUT_CUSTOM_CUES) == 12


def test_modal_teacher_watchdog_and_resume(tmp_path: pathlib.Path) -> None:
    wd = WatchdogState(started_s=0.0, max_wall_seconds=900.0)
    for _ in range(18):
        wd.record(audio_s=4.0, runaway=False, empty=False, error=False)
    for _ in range(2):
        wd.record(audio_s=30.0, runaway=True, empty=False, error=False)
    ok, reason = wd.check(100.0)
    assert not ok and "runaway_rate_exceeded" in reason

    wd_cap = WatchdogState(started_s=0.0, max_wall_seconds=10.0)
    ok2, reason2 = wd_cap.check(10.5)
    assert not ok2 and "wall_clock_cap_hit" in reason2

    assert check_runaway("Okay, stop.", 12.0) is True
    assert check_runaway("The morning train arrives right on time.", 3.2) is False
    assert estimate_cost_usd(120)["est_modal_usd"] < 5.0

    (tmp_path / "p1.flac").write_bytes(b"ok")
    (tmp_path / "p1.meta.json").write_text("{}", encoding="utf-8")
    pending = filter_pending_prompts([{"prompt_id": "p1"}, {"prompt_id": "p2"}], tmp_path)
    assert [r["prompt_id"] for r in pending] == ["p2"]


def test_zac1_preshear_roundtrip_and_alignment() -> None:
    rng = np.random.default_rng(7)
    codes = rng.integers(0, 4096, size=(171, 10), dtype=np.int16)
    delayed = preshear_to_delayed_f32(codes)
    assert delayed.shape == (180, 10)
    assert delayed.dtype == np.float32
    assert float(delayed[0, 1]) == float(ZAC_PAD_TOKEN)
    assert float(delayed[179, 0]) == float(ZAC_PAD_TOKEN)
    recovered = unshear_from_delayed(delayed)
    assert np.array_equal(recovered, codes)

    sr = 44100
    t = np.arange(sr, dtype=np.float32) / sr
    ref = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    shifted = np.concatenate([np.zeros(120, dtype=np.float32), ref[:-120]]) * 0.5
    par = align_and_score_parity(ref, shifted, sr=sr)
    assert par["snr_db"] > 25.0


def test_qc_keep_reject_rules() -> None:
    base = {"bucket": "expressive", "speaker_type": "voiceai_ref"}
    ok, reasons = evaluate_clip_keep(
        base, duration_s=3.5, peak=0.5, dc_offset=0.0, wer_p=0.0, wer_w=0.0,
        tag_leak=False, drop=False, literal_ok=None, wespk=0.72,
    )
    assert ok and reasons == []

    bad, reasons = evaluate_clip_keep(
        base, duration_s=28.0, peak=0.9995, dc_offset=0.0, wer_p=0.1, wer_w=0.0,
        tag_leak=True, drop=True, literal_ok=False, wespk=0.50,
    )
    assert not bad
    for expected in ("too_long_runaway", "clipped", "tag_read_aloud", "clause_or_repeat_drop", "literal_word_missing"):
        assert expected in reasons


def test_training_configs_and_hopper_guard() -> None:
    for name in ("pilot_lora_all.toml", "pilot_full_muon.toml", "v1_full_muon.toml"):
        cfg = validate_training_config(ROOT_DIR / "distill" / "configs" / name)
        assert cfg["qb_update"] is False
    try:
        assert_non_hopper((9, 0))
        raise AssertionError("Expected Hopper kill-switch")
    except RuntimeError as exc:
        assert "KILL-SWITCH 3" in str(exc)
    assert_non_hopper((8, 0))
    ok, reason = check_metrics_stability([{"loss": float("nan")}] * 3)
    assert not ok and "nan_inf_loss_streak" in reason


def test_gguf_gate_evaluator() -> None:
    r4_path = ROOT_DIR / "data" / "voice_lab" / "eval_v1_runs" / "r4_tuned_gpu" / "results.json"
    if not r4_path.is_file():
        return
    payload = json.loads(r4_path.read_text(encoding="utf-8"))
    out = evaluate_kill_gates(payload, stage="pilot")
    assert out["checks"]["zero_wyatt_empty"] is True
    assert out["checks"]["zero_tag_read_aloud"] is True
    assert out["checks"]["rtf_p50_ok"] is True
    assert out["checks"]["wer_parakeet_and_whisper_ok"] is False  # stock tuned WER ~4.4-5.1% > 3.0%
