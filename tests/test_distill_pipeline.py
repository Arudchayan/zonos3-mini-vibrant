"""Unit & integration tests for the distill/ pipeline (zero cloud spend)."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "distill"))
sys.path.insert(0, str(ROOT_DIR / "benchmarks"))

from export_and_gate_gguf import evaluate_kill_gates
from modal_teacher import WatchdogState, check_runaway, estimate_cost_usd, filter_pending_prompts
from qc_corpus import evaluate_clip_keep
from train_mini_modal import assert_non_hopper, check_metrics_stability, validate_training_config
from verify_zac1_parity import ZAC_PAD_TOKEN, align_and_score_parity, preshear_to_delayed_f32, unshear_from_delayed


def test_curriculum_zero_overlap() -> None:
    required = [
        ROOT_DIR / "distill" / "data" / "curriculum_manifest.json",
        ROOT_DIR / "distill" / "data" / "stage0_smoke_120.jsonl",
        ROOT_DIR / "distill" / "data" / "stage1_pilot_prompts.jsonl",
        ROOT_DIR / "benchmarks" / "data" / "eval_v1.jsonl",
    ]
    if not all(p.is_file() for p in required):
        pytest.skip("private curriculum/eval prompt manifests are not shipped in the public checkout")
    pytest.importorskip("voice_lab.voices", reason="private voice_lab module is not in the public checkout")
    pytest.importorskip("bench_voice_quality", reason="private bench_voice_quality module is not in the public checkout")
    from build_prompts import HELD_OUT_CUSTOM_CUES, verify_datasets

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

    short_ref = ref[:2048]
    for n in (1024, 2048):
        short_par = align_and_score_parity(short_ref[:n], short_ref[:n], sr=sr)
        assert short_par["lag_samples"] == 0
        assert short_par["snr_db"] > 60.0
    too_short = align_and_score_parity(ref[:512], ref[:512], sr=sr)
    assert too_short["ok"] is False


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

    missing_wespk, reasons = evaluate_clip_keep(
        base, duration_s=3.5, peak=0.5, dc_offset=0.0, wer_p=0.0, wer_w=0.0,
        tag_leak=False, drop=False, literal_ok=None, wespk=None,
    )
    assert not missing_wespk and "missing_wespk" in reasons

    literal_none, reasons = evaluate_clip_keep(
        {"bucket": "literal_negative", "speaker_type": "voice_design"},
        duration_s=3.5, peak=0.5, dc_offset=0.0, wer_p=0.0, wer_w=0.0,
        tag_leak=False, drop=False, literal_ok=None, wespk=None,
    )
    assert not literal_none and "literal_word_missing" in reasons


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


def test_reference_cfg_contract() -> None:
    from hf_v1_teacher import resolve_reference_cfg as v1_resolve
    from hf_v15_teacher import resolve_reference_cfg as v15_resolve

    for resolve in (v1_resolve, v15_resolve):
        assert resolve({"reference_cfg": 1.0, "speaker_type": "voice_design"}) == 1.0
        assert resolve({"reference_cfg": 1.35, "speaker_type": "voiceai_ref"}) == 1.35
        assert resolve({"speaker_type": "voice_design"}) == 1.0
        assert resolve({"speaker_type": "voiceai_ref"}) == 1.35


def test_itn_spoken_numbers_and_digit_recall() -> None:
    from hf_v15_qc_pack import _digit_recall, _normalize_for_itn_qc

    assert _normalize_for_itn_qc("forty four point one") == "44 1"
    assert _normalize_for_itn_qc("twenty six") == "26"
    assert _normalize_for_itn_qc("one hundred and twenty six") == "126"
    assert _normalize_for_itn_qc("one thousand four hundred seventy five") == "1475"
    assert _normalize_for_itn_qc("two thousand forty eight") == "2048"
    assert _normalize_for_itn_qc("zero point three five") == "0 35"
    assert _normalize_for_itn_qc("six forty five") == "6 45"
    assert _normalize_for_itn_qc("thirteen thirty") == "13 30"
    assert _normalize_for_itn_qc("five five five zero one four eight") == "5 5 5 0 1 4 8"
    assert _normalize_for_itn_qc("one zero four") == "1 0 4"
    assert _normalize_for_itn_qc("twenty twenty six") == "20 26"
    assert _digit_recall("44.1 kHz", "forty four point one kilohertz") == 1.0
    assert _digit_recall("$418.75", "four hundred eighteen dollars seventy five cents") == 1.0
    assert _digit_recall("0.35x RTF ... 2,048 MiB", "zero point three five x R T F ... two thousand forty eight mebibytes") == 1.0
    assert _digit_recall("555-0148", "five five five zero one four eight") == 1.0
    assert _digit_recall("SKU-104A", "S K U one zero four A") == 1.0
    assert _digit_recall("06:45 AM", "six forty five am") == 1.0
    assert _digit_recall("13:30", "thirteen thirty") == 1.0
    assert _digit_recall("2026", "twenty twenty six") == 1.0
    assert _digit_recall("1 1", "1 and 1") == 1.0
    assert _digit_recall("2", "twenty six") == 0.0
    assert _digit_recall("P1 to P2 at 13:20", "P1 at 13:20") == 0.75
    assert _digit_recall("0.35x RTF ... 2,048 MiB", "point three five x R T F ... two thousand forty eight mebibytes") < 0.95


def test_done_sentinel_validators() -> None:
    from hf_v15_sota_teacher import mp_done_ok, sota_done_ok
    from hf_v15_teacher import anchors_done_ok as v15_anchor_ok
    from hf_v15_teacher import rows_done_ok as v15_rows_ok
    from hf_v1_teacher import anchors_done_ok as v1_anchor_ok
    from hf_v1_teacher import rows_done_ok as v1_rows_ok

    for rows_ok in (v1_rows_ok, v15_rows_ok):
        good = {"total": 2500, "completed": 2500, "errors": 0, "tar_bytes": 100}
        assert rows_ok(good, 2500) is True
        assert rows_ok({**good, "errors": 1}, 2500) is False
        assert rows_ok({**good, "completed": 2499}, 2500) is False
        assert rows_ok({**good, "total": 2499}, 2500) is False
        assert rows_ok({**good, "tar_bytes": 0}, 2500) is False
        assert rows_ok({**good, "anchor_failures": ["x"]}, 2500) is False
        assert rows_ok(None, 2500) is False

    for anchor_ok in (v1_anchor_ok, v15_anchor_ok):
        good = {"total": 120, "failures": [], "wav_count": 120, "tar_bytes": 1}
        assert anchor_ok(good, 120) is True
        assert anchor_ok({**good, "failures": ["x"]}, 120) is False
        assert anchor_ok({**good, "wav_count": 119}, 120) is False
        assert anchor_ok({"total": 120, "failures": []}, 120) is True  # legacy sentinel without wav_count
        assert anchor_ok(None, 120) is False

    sota_good = {"expected": 380, "completed": 380, "nonempty_wavs": 380, "errors": 0, "failed_ids": [], "tar_bytes": 10}
    assert sota_done_ok(sota_good) is True
    assert sota_done_ok({**sota_good, "errors": 1}) is False
    assert sota_done_ok({**sota_good, "failed_ids": ["x"]}) is False
    assert sota_done_ok({**sota_good, "nonempty_wavs": 379}) is False
    mp_good = {"pairs_expected": 40, "clips_expected": 80, "completed": 80, "codes": 80, "errors": 0, "stopped_early_cap": False, "tar_bytes": 10}
    assert mp_done_ok(mp_good) is True
    assert mp_done_ok({**mp_good, "codes": 79}) is False
    assert mp_done_ok({**mp_good, "stopped_early_cap": True}) is False
    assert mp_done_ok({**mp_good, "errors": 1}) is False


def test_v1_qc_prefailed_not_counted_as_wer() -> None:
    from hf_v1_qc_pack import _evaluate_keep

    kwargs = dict(
        duration_s=3.5,
        peak=0.5,
        dc_offset=0.0,
        codes_ok=True,
        codes_err=None,
        wer_w=1.0,
        tag_leak=False,
        drop=False,
        literal_ok=None,
        wespk=0.70,
    )
    ok, reasons = _evaluate_keep({"bucket": "neutral"}, missing_anchor=True, asr_checked=False, **kwargs)
    assert not ok and "missing_anchor" in reasons
    assert not any(r.startswith("wer_exceeded") for r in reasons)
    ok_checked, reasons_checked = _evaluate_keep({"bucket": "neutral"}, missing_anchor=False, asr_checked=True, **kwargs)
    assert not ok_checked and any(r.startswith("wer_exceeded") for r in reasons_checked)


def test_gguf_gate_evaluator() -> None:
    rows = []
    for voice in ("Savannah", "Imogen", "Jett", "Cillian", "Wyatt", "Rupert"):
        rows.append(
            {
                "voice": f"{voice}_en-Test_1",
                "literal_word_retained": True,
                "empty_or_silent": False,
                "sim_independent": 0.99,
            }
        )
    payload = {
        "meta": {"run_id": "synthetic_pass"},
        "summary": {
            "empty_or_silent": 0,
            "errors": 0,
            "eos_runaway": 0,
            "tag_read_aloud": 0,
            "wer_parakeet": 0.01,
            "wer_whisper": 0.01,
            "rtf_p50": 0.2,
            "peak_rss_mib": 500.0,
        },
        "results": rows,
    }
    out = evaluate_kill_gates(payload, stage="pilot")
    assert out["all_pass"] is True
    assert all(out["checks"].values())

    empty = {**payload, "results": []}
    out_empty = evaluate_kill_gates(empty, stage="pilot")
    assert out_empty["all_pass"] is False
    assert out_empty["checks"]["literal_retained_ge_95pct"] is False
    assert out_empty["checks"]["per_voice_wespk_ok"] is False
    assert out_empty["checks"]["zero_wyatt_empty"] is False
