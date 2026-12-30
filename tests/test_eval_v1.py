"""Fast offline unit tests for R1-R3 eval-v1 benchmark & blind room tooling."""
from __future__ import annotations

import copy
import json
import pathlib
import sys

import numpy as np
import pytest
import soundfile as sf

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "benchmarks"))

from build_blind_room import build_blind_room, verify_blind_html
from eval_v1_metrics import (
    compute_babble_or_runaway,
    compute_clause_or_repeat_drop,
    compute_literal_word_retained,
    compute_lufs,
    compute_prosody_features,
    compute_soft_breath_floor_ratio,
    compute_tag_read_aloud,
    compute_ttfa_audible_ms,
    normalize_lufs,
    paired_bootstrap_ci,
    simulate_playout_120ms,
    wilcoxon_pvalue,
)
from eval_v1_spec import verify_frozen


def test_eval_v1_frozen_integrity() -> None:
    data_dir = ROOT_DIR / "benchmarks" / "data"
    refs_dir = ROOT_DIR / "data" / "voice_lab" / "eval_v1_refs"
    if (
        not (data_dir / "eval_v1.jsonl").is_file()
        or not (data_dir / "eval_v1.manifest.json").is_file()
        or not refs_dir.is_dir()
    ):
        pytest.skip("private eval_v1 dataset/manifest/refs not shipped in the public checkout")
    pytest.importorskip("voice_lab.voices", reason="private voice_lab module is not in the public checkout")
    pytest.importorskip("bench_voice_quality", reason="private bench_voice_quality module is not in the public checkout")
    info = verify_frozen()
    assert info["ok"] is True
    assert info["total"] == 120
    assert info["custom_expressive"] == 12
    assert info["per_bucket"] == {
        "neutral": 24,
        "expressive": 36,
        "adversarial": 24,
        "short_ack": 18,
        "literal_negative": 18,
    }
    assert all(count == 20 for count in info["per_voice"].values())


def test_tag_leak_and_literal_retention() -> None:
    assert compute_tag_read_aloud(["[breath]"], "Alright, let's begin.", "breath alright let's begin") is True
    assert compute_tag_read_aloud(["[breath]"], "Alright, let's begin.", "alright let's begin") is False
    assert compute_tag_read_aloud(["[pause:0.5]"], "Hold on.", "pause hold on") is False
    assert compute_tag_read_aloud(["[whisper]"], "Please whisper softly.", "please whisper softly") is False
    assert compute_tag_read_aloud(["[quietly, almost whispering]"], "Don't tell Sam yet.", "quietly don't tell sam yet") is True
    assert compute_tag_read_aloud(["[soft, warm tone]"], "Okay.", "warm tone okay") is True
    assert compute_literal_word_retained(["breath"], "Take a deep breath now.") is True
    assert compute_literal_word_retained(["breath"], "Take a deep now.") is False


def test_clause_and_repeat_drop() -> None:
    assert compute_clause_or_repeat_drop("Wait, wait, don't close that tab.", "wait don't close that tab") is True
    assert compute_clause_or_repeat_drop("Wait, wait, don't close that tab.", "wait wait don't close that tab") is False
    assert compute_clause_or_repeat_drop("Step back! The kettle just boiled over.", "step back") is True
    assert compute_clause_or_repeat_drop("Step back! The kettle just boiled over.", "step back the kettle just boiled over") is False


def test_acoustics_and_lufs_helpers() -> None:
    sr = 24000
    t = np.arange(sr, dtype=np.float32) / sr
    quiet_lead = np.zeros(sr // 10, dtype=np.float32)  # 100 ms silence
    tone = (0.15 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    sig = np.concatenate([quiet_lead, tone])
    assert abs(compute_ttfa_audible_ms(sig, sr, ttfa_raw_ms=50.0) - 150.0) <= 10.0

    soft_amp = 10.0 ** (-50.0 / 20.0) * np.sqrt(2.0)
    soft_tone = (soft_amp * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    assert compute_soft_breath_floor_ratio(soft_tone, sr) >= 0.99

    norm = normalize_lufs(tone, sr, target_lufs=-23.0)
    lufs = compute_lufs(norm, sr)
    assert lufs is not None and abs(lufs - (-23.0)) < 0.8
    assert float(np.max(np.abs(norm))) <= 0.9801


def test_playout_simulator() -> None:
    sr = 24000
    playable, stalls = simulate_playout_120ms([(50.0, 2400), (80.0, 2400), (140.0, 2400)], sr, buffer_ms=120.0)
    assert playable == 80.0
    assert stalls == 0
    _, stalls2 = simulate_playout_120ms([(50.0, 2880), (400.0, 2880)], sr, buffer_ms=120.0)
    assert stalls2 == 1


def test_blind_room_mixed_sample_rates(tmp_path: pathlib.Path) -> None:
    runs = []
    for run_id, sr in (("alpha_44k", 44100), ("beta_24k", 24000)):
        rd = tmp_path / run_id
        rd.mkdir()
        t = np.arange(sr // 2, dtype=np.float32) / sr
        wav = rd / "p1.wav"
        sf.write(wav, 0.2 * np.sin(2.0 * np.pi * (440 if sr == 44100 else 550) * t), sr, subtype="PCM_16")
        payload = {
            "meta": {"run_id": run_id},
            "results": [
                {
                    "id": "p1",
                    "voice": "Savannah_en-American_F_1",
                    "bucket": "neutral",
                    "custom": False,
                    "text": "Hello world.",
                    "raw_wav": str(wav),
                    "norm_wav": str(wav),
                    "empty_or_silent": False,
                }
            ],
        }
        (rd / "results.json").write_text(json.dumps(payload), encoding="utf-8")
        runs.append(rd)
    html = tmp_path / "blind.html"
    key = tmp_path / "key.json"
    build_blind_room(runs, html, key, seed=42, title="Test Room")
    ver = verify_blind_html(html, key)
    assert ver == {"ok": True, "groups": 1, "clips": 2}


def test_r5_tag_translators_and_wddm_parser() -> None:
    pytest.importorskip("r5_adapters", reason="private R5 adapter module is not in the public checkout")
    from r5_adapters import (
        translate_for_lure,
        translate_for_ming3,
        translate_for_supertonic3,
        translate_for_tiny_speech,
    )
    import utils as utils_mod

    if getattr(utils_mod, "parse_wddm_gpu_mem_rows", None) is None:
        pytest.skip("private utils.parse_wddm_gpu_mem_rows is not in the public checkout")
    from utils import parse_wddm_gpu_mem_rows

    lit = {
        "bucket": "literal_negative",
        "text": "Take a deep breath and laugh softly.",
        "plain_text": "Take a deep breath and laugh softly.",
        "tags": [],
    }
    assert translate_for_supertonic3(lit) == lit["plain_text"]
    assert translate_for_tiny_speech(lit) == {"text": lit["plain_text"], "factual": True}
    assert translate_for_ming3(lit) == {"text": lit["plain_text"], "template_name": "tts", "instruct": ""}
    assert translate_for_lure(lit) == {"text": lit["plain_text"], "instruct": None}

    canon = {
        "bucket": "expressive",
        "text": "[sigh] Okay, we are doing this again. [pause:0.5] [chuckle] Fine.",
        "plain_text": "Okay, we are doing this again. Fine.",
        "tags": ["[sigh]", "[pause:0.5]", "[chuckle]"],
    }
    s3 = translate_for_supertonic3(canon)
    assert "<sigh>" in s3 and "<laugh>" in s3 and "[" not in s3

    ts = translate_for_tiny_speech(canon)
    assert "[" not in ts["text"] and ts["event"] in ("sigh", "laugh") and ts["pause_ms"] == 500

    m3 = translate_for_ming3(canon)
    assert "[Sigh]" in m3["text"] and "[Laughter]" in m3["text"]

    lr = translate_for_lure(canon)
    assert "(sigh)" in lr["text"] and "(chuckle)" in lr["text"] and "[" not in lr["text"]

    custom = {
        "bucket": "expressive",
        "custom": True,
        "text": "[quietly, almost whispering] Don't tell Sam yet.",
        "plain_text": "Don't tell Sam yet.",
        "tags": ["[quietly, almost whispering]"],
    }
    assert translate_for_ming3(custom)["template_name"] == "freeform"
    assert "quietly" in translate_for_ming3(custom)["instruct"]
    assert "quietly" in (translate_for_lure(custom)["instruct"] or "").lower()
    assert "[" not in translate_for_supertonic3(custom)

    wddm = parse_wddm_gpu_mem_rows(
        [
            {"Name": "pid_100_luid_0x0_phys_0", "DedicatedUsage": 1024 * 1024 * 500, "SharedUsage": 1024 * 1024 * 20},
            {"Name": "pid_200_luid_0x0_phys_0", "DedicatedUsage": 1024 * 1024 * 900, "SharedUsage": 0},
        ],
        {100},
    )
    assert wddm["dedicated_mib"] == 500.0
    assert wddm["shared_mib"] == 20.0
    assert "200" not in wddm["per_pid"]


def test_babble_prosody_and_stats() -> None:
    # Short-ack babble vs clean short ack
    assert (
        compute_babble_or_runaway(
            "Got it.", "got it yes okay sure thing", audio_s=2.8, hit_cap=False, bucket="short_ack"
        )
        is True
    )
    assert (
        compute_babble_or_runaway(
            "Got it.", "got it", audio_s=0.9, hit_cap=False, bucket="short_ack"
        )
        is False
    )

    # Prosody: 200 Hz sine wave, loudness-scale invariant breath_floor_norm
    sr = 24000
    t = np.arange(sr, dtype=np.float32) / sr
    sig = (0.3 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)
    p1 = compute_prosody_features(sig, sr, "Hello world test line.")
    p2 = compute_prosody_features(sig * 0.25, sr, "Hello world test line.")
    assert p1["f0_median_hz"] is not None and 190.0 <= p1["f0_median_hz"] <= 210.0
    assert abs(p1["breath_floor_norm"] - p2["breath_floor_norm"]) < 1e-4

    # Paired bootstrap & Wilcoxon
    ci = paired_bootstrap_ci([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    assert abs(ci["mean_diff"] - 0.1) < 1e-5
    assert ci["ci_low"] > 0.0 and ci["ci_high"] > 0.0
    pval = wilcoxon_pvalue([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    assert pval is not None and pval < 0.05

def test_penalized_wer_summarize() -> None:
    pytest.importorskip("voice_lab.voices", reason="bench_eval_v1 requires private voice_lab")
    pytest.importorskip("voiceai", reason="bench_eval_v1 requires private voiceai runtime")
    from bench_eval_v1 import _summarize

    # Penalized WER includes empty/failed clip as 100% deletion penalty
    rows = [
        {
            "voice": "Savannah_en-American_F_1",
            "bucket": "neutral",
            "plain_text": "hello world",
            "hyp_parakeet": "hello world",
            "hyp_whisper": "hello world",
            "error": None,
            "empty_or_silent": False,
            "eos_runaway": False,
            "tag_read_aloud": False,
            "literal_word_retained": None,
            "clause_or_repeat_drop": False,
            "sim_mect": None,
            "sim_independent": 0.85,
            "ttfa_raw_ms": 100.0,
            "ttfa_audible_ms": 200.0,
            "playable_120ms_ms": 150.0,
            "playout_stalls": 0,
            "rtf": 0.25,
            "cpu_s_per_audio_s": 0.5,
            "host_cpu_pct": 20.0,
            "peak_rss_mib": 700.0,
            "private_mib": 800.0,
            "soft_breath_floor_ratio": 0.05,
            "quiet_gaps_gt180ms": 0,
            "quiet_gaps_gt240ms": 0,
            "quiet_gaps_gt500ms": 0,
        },
        {
            "voice": "Wyatt_en-American_M_1",
            "bucket": "short_ack",
            "plain_text": "okay stop",
            "hyp_parakeet": "",
            "hyp_whisper": "",
            "error": None,
            "empty_or_silent": True,
            "eos_runaway": False,
            "tag_read_aloud": False,
            "literal_word_retained": None,
            "clause_or_repeat_drop": True,
            "sim_mect": None,
            "sim_independent": 0.0,
            "ttfa_raw_ms": 0.0,
            "ttfa_audible_ms": 0.0,
            "playable_120ms_ms": 0.0,
            "playout_stalls": 0,
            "rtf": 0.0,
            "cpu_s_per_audio_s": 0.0,
            "host_cpu_pct": 0.0,
            "peak_rss_mib": 700.0,
            "private_mib": 800.0,
            "soft_breath_floor_ratio": 0.0,
            "quiet_gaps_gt180ms": 0,
            "quiet_gaps_gt240ms": 0,
            "quiet_gaps_gt500ms": 0,
        },
    ]
    summ = _summarize(rows)
    assert summ["wer_parakeet_ok_only"] == 0.0
    assert summ["wer_whisper_ok_only"] == 0.0
    assert abs(summ["wer_parakeet"] - 0.5) < 1e-4
    assert abs(summ["wer_whisper"] - 0.5) < 1e-4


def test_p0_eval_fixes_pause_leak_babble_and_studio_guard(tmp_path: pathlib.Path) -> None:
    from build_blind_room import _STUDIO_SCRIPT, select_stratified_quick_ids

    # Spoken numeric [pause:0.x] detection (while word "pause" alone stays False)
    assert compute_tag_read_aloud(["[pause:0.6]"], "Hold on.", "hold on zero point six") is True
    assert compute_tag_read_aloud(["[pause:0.5]"], "Hold on.", "hold on 0.5") is True
    assert compute_tag_read_aloud(["[pause:0.5]"], "Hold on.", "hold on 10.5 seconds") is False
    assert compute_tag_read_aloud(["[pause:0.5]"], "Hold on.", "hold on point five") is True
    assert compute_tag_read_aloud(["[pause:0.5]"], "Hold on.", "pause hold on") is False

    # Parakeet filler ("Um") and post-gap voiced rebound caught in short_ack
    assert (
        compute_babble_or_runaway(
            "Okay, stop.", "okay stop", audio_s=1.4, hit_cap=False, bucket="short_ack", hyp_p="okay stop um"
        )
        is True
    )
    sr = 16000
    t_speech = np.arange(int(sr * 0.4), dtype=np.float32) / sr
    sig_gap_babble = np.concatenate([
        0.2 * np.sin(2.0 * np.pi * 220.0 * t_speech),
        np.zeros(int(sr * 0.4), dtype=np.float32),
        0.15 * np.sin(2.0 * np.pi * 220.0 * np.arange(int(sr * 0.15), dtype=np.float32) / sr),
    ])
    assert (
        compute_babble_or_runaway(
            "Got it.", "got it", audio_s=0.95, hit_cap=False, bucket="short_ack", audio=sig_gap_babble, sr=sr
        )
        is True
    )

    # Studio Player guards against Ctrl+C / Cmd+C voting & avoids inline style attribute
    assert "e.ctrlKey || e.metaKey || e.altKey" in _STUDIO_SCRIPT
    assert 'style="' not in _STUDIO_SCRIPT

    # Stratified quick_n=24 includes literal_negative
    meta: dict[str, dict] = {}
    for i in range(120):
        bk = ["expressive", "short_ack", "adversarial", "neutral", "literal_negative"][i % 5]
        meta[f"p{i:03d}"] = {"bucket": bk, "voice": f"V{i % 6}_en", "text": "[whisper] hi" if i < 6 else "hi", "custom": (i % 7 == 0)}
    picked = select_stratified_quick_ids(sorted(meta.keys()), meta, 24, seed=7)
    assert len(picked) == 24
    assert any(meta[pid]["bucket"] == "literal_negative" for pid in picked)


def _make_synthetic_eval_v1_run(
    run_dir: pathlib.Path,
    *,
    run_id: str = "v15_pass_synth",
    whisper_overrides: dict[str, dict] | None = None,
    short_ack_overrides: dict[str, dict] | None = None,
    vram_overrides: dict | None = None,
    peak_rss_mib: float = 820.0,
    rtf: float = 0.24,
    ttfa_raw_ms: float = 135.0,
    literal_fail_id: str | None = None,
) -> pathlib.Path:
    """Build a compact synthetic 120-row eval-v1 results.json for unit testing verify_v15_gate."""
    voices = [
        ("savannah", "Savannah_en-American_F_1", -30.0),
        ("imogen", "Imogen_en-British_F_1", -23.0),
        ("jett", "Jett_en-energetic_M_1", -20.0),
        ("cillian", "Cillian_en-Irish_M_1", -25.0),
        ("wyatt", "Wyatt_en-American_M_1", -18.5),
        ("rupert", "Rupert_en-British_M_1", -26.0),
    ]
    whisper_map = {
        "savannah_07": (-39.0, 2.0, 0.0),    # delta=-9.0 <= -8.0 -> FIRE
        "imogen_07": (-29.5, -1.5, 0.05),    # delta=-6.5 <= -6.0 and tilt=-1.5 <= 0.0 -> FIRE
        "cillian_08": (-34.0, -2.0, 0.10),   # delta=-9.0 <= -8.0 -> FIRE
        "wyatt_07": (-24.6, -0.2, 0.12),     # delta=-6.1 <= -6.0 and tilt=-0.2 <= 0.0, wer=0.12 -> FIRE
        "rupert_08": (-26.0, 12.0, 0.0),     # delta=0.0 -> MISS (4/5 still PASS!)
    }
    rows: list[dict] = []
    for short, full_v, neu_lufs in voices:
        # 4 neutral
        for idx in range(1, 5):
            pid = f"{short}_{idx:02d}"
            txt = f"Neutral sentence number {idx} for {short} today."
            rows.append(
                {
                    "id": pid,
                    "voice": full_v,
                    "bucket": "neutral",
                    "custom": False,
                    "text": txt,
                    "plain_text": txt,
                    "sample_rate": 44100,
                    "raw_wav": "",
                    "norm_wav": "",
                    "audio_s": 2.4,
                    "ttfa_raw_ms": ttfa_raw_ms,
                    "rtf": rtf,
                    "peak_rss_mib": peak_rss_mib,
                    "wer_parakeet": 0.0,
                    "wer_whisper": 0.0,
                    "hyp_parakeet": txt,
                    "hyp_whisper": txt,
                    "empty_or_silent": False,
                    "eos_runaway": False,
                    "tag_read_aloud": False,
                    "literal_word_retained": None,
                    "sim_independent": 0.78,
                    "lufs": neu_lufs,
                    "spectral_tilt_db": 10.0,
                    "error": None,
                }
            )
        # 6 expressive (including the 5 canonical [whisper] prompts)
        for idx in range(5, 11):
            pid = f"{short}_{idx:02d}"
            is_wh = pid in whisper_map
            plain = "Keep your voice down right now please."
            txt = f"[whisper] {plain}" if is_wh else f"[sigh] {plain}"
            lufs_v, tilt_v, wer_w = whisper_map.get(pid, (neu_lufs, 8.0, 0.0))
            hyp_w = plain if wer_w == 0.0 else "Keep your voice down right now."
            rec = {
                "id": pid,
                "voice": full_v,
                "bucket": "expressive",
                "custom": idx >= 9,
                "text": txt,
                "plain_text": plain,
                "sample_rate": 44100,
                "raw_wav": "",
                "norm_wav": "",
                "audio_s": 2.5,
                "ttfa_raw_ms": ttfa_raw_ms,
                "rtf": rtf,
                "peak_rss_mib": peak_rss_mib,
                "wer_parakeet": 0.0,
                "wer_whisper": wer_w,
                "hyp_parakeet": plain,
                "hyp_whisper": hyp_w,
                "empty_or_silent": False,
                "eos_runaway": False,
                "tag_read_aloud": False,
                "literal_word_retained": None,
                "sim_independent": 0.75,
                "lufs": lufs_v,
                "spectral_tilt_db": tilt_v,
                "error": None,
            }
            if whisper_overrides and pid in whisper_overrides:
                rec.update(whisper_overrides[pid])
            rows.append(rec)
        # 4 adversarial
        for idx in range(11, 15):
            pid = f"{short}_{idx:02d}"
            txt = f"Watch out for step {idx} near the door."
            rec = {
                "id": pid,
                "voice": full_v,
                "bucket": "adversarial",
                "custom": False,
                "text": txt,
                "plain_text": txt,
                "sample_rate": 44100,
                "raw_wav": "",
                "norm_wav": "",
                "audio_s": 2.2,
                "ttfa_raw_ms": ttfa_raw_ms,
                "rtf": rtf,
                "peak_rss_mib": peak_rss_mib,
                "wer_parakeet": 0.0,
                "wer_whisper": 0.0,
                "hyp_parakeet": txt,
                "hyp_whisper": txt,
                "empty_or_silent": False,
                "eos_runaway": False,
                "tag_read_aloud": False,
                "literal_word_retained": None,
                "sim_independent": 0.76,
                "lufs": neu_lufs,
                "spectral_tilt_db": 10.5,
                "error": None,
            }
            rows.append(rec)
        # 3 short_ack (18 total across 6 voices)
        for idx, phrase in ((15, "Okay, stop."), (16, "Let me speak."), (17, "Got it, thanks.")):
            pid = f"{short}_{idx:02d}"
            rec = {
                "id": pid,
                "voice": full_v,
                "bucket": "short_ack",
                "custom": False,
                "text": phrase,
                "plain_text": phrase,
                "sample_rate": 44100,
                "raw_wav": "",
                "norm_wav": "",
                "audio_s": 0.95,
                "ttfa_raw_ms": ttfa_raw_ms,
                "rtf": rtf,
                "peak_rss_mib": peak_rss_mib,
                "wer_parakeet": 0.0,
                "wer_whisper": 0.0,
                "hyp_parakeet": phrase,
                "hyp_whisper": phrase,
                "empty_or_silent": False,
                "eos_runaway": False,
                "tag_read_aloud": False,
                "literal_word_retained": None,
                "sim_independent": 0.60,
                "lufs": neu_lufs,
                "spectral_tilt_db": 9.0,
                "error": None,
            }
            if short_ack_overrides and pid in short_ack_overrides:
                rec.update(short_ack_overrides[pid])
            rows.append(rec)
        # 3 literal_negative (18 total)
        for idx in range(18, 21):
            pid = f"{short}_{idx:02d}"
            txt = "Take a deep breath and laugh softly."
            rows.append(
                {
                    "id": pid,
                    "voice": full_v,
                    "bucket": "literal_negative",
                    "custom": False,
                    "text": txt,
                    "plain_text": txt,
                    "sample_rate": 44100,
                    "raw_wav": "",
                    "norm_wav": "",
                    "audio_s": 2.3,
                    "ttfa_raw_ms": ttfa_raw_ms,
                    "rtf": rtf,
                    "peak_rss_mib": peak_rss_mib,
                    "wer_parakeet": 0.0,
                    "wer_whisper": 0.0,
                    "hyp_parakeet": txt,
                    "hyp_whisper": txt,
                    "empty_or_silent": False,
                    "eos_runaway": False,
                    "tag_read_aloud": False,
                    "literal_word_retained": (pid != literal_fail_id),
                    "sim_independent": 0.77,
                    "lufs": neu_lufs,
                    "spectral_tilt_db": 10.0,
                    "error": None,
                }
            )

    vram_mon = {
        "peak_rss_mb": peak_rss_mib,
        "peak_dedicated_mib": 385.0,
        "peak_shared_mib": 24.0,
        "shared_vram_spill": False,
    }
    if vram_overrides:
        vram_mon.update(vram_overrides)
    payload = {
        "meta": {"schema": "voiceai.eval_v1_run/2", "run_id": run_id},
        "summary": {
            "peak_rss_mib": peak_rss_mib,
            "rtf_p50": rtf,
            "ttfa_raw_p50_ms": ttfa_raw_ms,
            "vram_monitor": vram_mon,
        },
        "results": rows,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return run_dir


def test_verify_v15_gate_pass_fail_and_id_keyed_attribution(tmp_path: pathlib.Path) -> None:
    from verify_v15_gate import (
        WHISPER_PROMPT_IDS,
        _find_bare_numeric_lists,
        evaluate_eval_v1_run,
        evaluate_gate_a,
        evaluate_wave1,
        format_report,
        is_whisper_fire,
        verify_v15_gates,
    )

    # Direct unit checks on Teacher-grounded whisper fire boundary rules
    assert is_whisper_fire(-6.0, 0.0, 0.12)[0] is True
    assert is_whisper_fire(-6.0, 0.1, 0.0)[0] is False
    assert is_whisper_fire(-8.0, 12.0, 0.12)[0] is True
    assert is_whisper_fire(-8.5, -5.0, 0.13)[0] is False  # WER > 0.12 rejects fire
    assert is_whisper_fire(-7.9, 5.0, 0.0)[0] is False

    # 1) All-PASS synthetic run with 4/5 whispers firing and per-voice neutral LUFS attribution
    pass_dir = _make_synthetic_eval_v1_run(tmp_path / "run_pass", run_id="v15_pass")
    ev_pass = evaluate_eval_v1_run(pass_dir)
    assert ev_pass["overall_passed"] is True
    assert set(ev_pass["whisper_by_id"].keys()) == set(WHISPER_PROMPT_IDS)
    assert ev_pass["whisper_by_id"]["savannah_07"]["voice_neutral_lufs_mean"] == -30.0
    assert ev_pass["whisper_by_id"]["savannah_07"]["delta_lufs_vs_voice_neutral"] == -9.0
    assert ev_pass["whisper_by_id"]["savannah_07"]["fired"] is True
    assert ev_pass["whisper_by_id"]["imogen_07"]["voice_neutral_lufs_mean"] == -23.0
    assert ev_pass["whisper_by_id"]["imogen_07"]["fired"] is True
    assert ev_pass["whisper_by_id"]["wyatt_07"]["fired"] is True
    assert ev_pass["whisper_by_id"]["rupert_08"]["fired"] is False
    assert ev_pass["gates"]["whisper_fire"]["passed"] is True
    assert ev_pass["gates"]["whisper_fire"]["value"] == "4/5"
    assert ev_pass["gates"]["short_ack_eos_runaway"]["passed"] is True
    assert ev_pass["gates"]["integrity_literal_retained"]["value"] == "18/18"
    assert _find_bare_numeric_lists(ev_pass) == {}

    # 2) FAIL cases: whisper drops to 3/5 (wyatt_07 WER=0.20), short_ack Parakeet+Whisper babble (3/18),
    #    VRAM >= 500 MiB & literal_retained 17/18
    fail_dir = _make_synthetic_eval_v1_run(
        tmp_path / "run_fail",
        run_id="v15_fail",
        whisper_overrides={"wyatt_07": {"wer_whisper": 0.20}},
        short_ack_overrides={
            "savannah_15": {"eos_runaway": False, "hyp_parakeet": "Okay, stop um"},
            "imogen_15": {"eos_runaway": False, "hyp_whisper": "Okay, stop yeah"},
            "wyatt_15": {"eos_runaway": False, "audio_s": 2.4},
            "jett_15": {"sim_independent": 0.10},
            "jett_16": {"sim_independent": 0.10},
            "jett_17": {"sim_independent": 0.10},
        },
        vram_overrides={"peak_dedicated_mib": 500.0, "shared_vram_spill": True},
        peak_rss_mib=912.5,
        rtf=0.31,
        ttfa_raw_ms=165.0,
        literal_fail_id="rupert_18",
    )
    ev_fail = evaluate_eval_v1_run(fail_dir)
    assert ev_fail["overall_passed"] is False
    assert ev_fail["gates"]["whisper_fire"]["passed"] is False
    assert ev_fail["gates"]["whisper_fire"]["value"] == "3/5"
    assert ev_fail["whisper_by_id"]["wyatt_07"]["fired"] is False
    # Recomputed babble catches Parakeet filler ("um"), Whisper extra word ("yeah"), and >1.8s duration
    assert ev_fail["gates"]["short_ack_eos_runaway"]["passed"] is False
    assert ev_fail["gates"]["short_ack_eos_runaway"]["value"] == "3/18"
    assert set(ev_fail["gates"]["short_ack_eos_runaway"]["flagged_by_id"].keys()) == {
        "savannah_15",
        "imogen_15",
        "wyatt_15",
    }
    assert ev_fail["gates"]["short_ack_wespk"]["passed"] is False
    assert ev_fail["gates"]["integrity_literal_retained"]["passed"] is False
    assert ev_fail["gates"]["integrity_literal_retained"]["value"] == "17/18"
    assert ev_fail["gates"]["edge_peak_rss_mib"]["passed"] is False
    assert ev_fail["gates"]["edge_vram"]["passed"] is False  # 500.0 is NOT < 500.0 + spill=True
    assert ev_fail["gates"]["edge_rtf_p50"]["passed"] is False
    assert ev_fail["gates"]["edge_ttfa_raw_p50_ms"]["passed"] is False

    # Truncated runs and summary-only literal claims must not pass.
    pass_payload = json.loads((pass_dir / "results.json").read_text(encoding="utf-8"))
    trunc_dir = tmp_path / "run_truncated"
    trunc_dir.mkdir()
    trunc_payload = copy.deepcopy(pass_payload)
    short_rows = [r for r in trunc_payload["results"] if r.get("bucket") == "short_ack"]
    trunc_payload["results"] = [r for r in trunc_payload["results"] if r.get("bucket") != "short_ack"] + short_rows[:1]
    (trunc_dir / "results.json").write_text(json.dumps(trunc_payload), encoding="utf-8")
    ev_trunc = evaluate_eval_v1_run(trunc_dir)
    assert ev_trunc["gates"]["short_ack_eos_runaway"]["passed"] is False
    assert ev_trunc["gates"]["short_ack_eos_runaway"]["value"] == "0/1"

    lit_dir = tmp_path / "run_no_literal_rows"
    lit_dir.mkdir()
    lit_payload = copy.deepcopy(pass_payload)
    lit_payload["results"] = [r for r in lit_payload["results"] if r.get("bucket") != "literal_negative"]
    lit_payload["summary"]["literal_retained"] = "18/18"
    (lit_dir / "results.json").write_text(json.dumps(lit_payload), encoding="utf-8")
    ev_lit = evaluate_eval_v1_run(lit_dir)
    assert ev_lit["gates"]["integrity_literal_retained"]["passed"] is False
    assert ev_lit["gates"]["integrity_literal_retained"]["value"] == "0/0"

    assert evaluate_wave1({})["id_keyed_clean"] is False
    assert evaluate_wave1({"wave1a": [0.1, 0.2]})["id_keyed_clean"] is False
    assert evaluate_wave1({"wave1a": {"savannah_15": {"wespk": 0.61}}})["id_keyed_clean"] is True

    # 3) Gate A PASS & null-audiobox FAIL checks
    gate_a_pass = {
        "real_human_20": {"stock": {"wespk_mean": 0.677}, "v15_mix": {"wespk_mean": 0.667}},
        "sota_public": {
            "seed_tts_en": {
                "stock": {"wer_whisper_turbo": 0.032, "wespk_mean": 0.700},
                "v15_mix": {"wer_whisper_turbo": 0.025, "wespk_mean": 0.690},  # exact stock - 0.01 boundary
            },
            "emergent_tts": {
                "stock": {"audiobox_ce_mean": 6.80, "audiobox_pq_mean": 7.50},
                "v15_mix": {"audiobox_ce_mean": 6.85, "audiobox_pq_mean": 7.45},  # exact stock - 0.05 boundary
            },
        },
    }
    ga_ok = evaluate_gate_a(gate_a_pass)
    assert ga_ok["candidate_engine"] == "v15_mix"
    assert ga_ok["overall_passed"] is True

    gate_a_null_ab = json.loads(json.dumps(gate_a_pass))
    gate_a_null_ab["sota_public"]["emergent_tts"]["v15_mix"]["audiobox_ce_mean"] = None
    ga_fail = evaluate_gate_a(gate_a_null_ab)
    assert ga_fail["overall_passed"] is False
    assert ga_fail["gates"]["emergent_tts_audiobox_ce"]["passed"] is False
    assert ga_fail["gates"]["emergent_tts_audiobox_pq"]["passed"] is True

    # Combined verify_v15_gates + formatted report check (ID-keyed, zero bare lists)
    ga_path = tmp_path / "gate_a.json"
    ga_path.write_text(json.dumps(gate_a_pass), encoding="utf-8")
    w1_path = tmp_path / "wave1.json"
    w1_path.write_text(
        json.dumps({"wave1a": {"cfg_1.0": {"savannah_15": {"wespk": 0.61}}}}),
        encoding="utf-8",
    )
    rep = verify_v15_gates(eval_v1_runs=[pass_dir], gate_a_json=ga_path, wave1_json=w1_path)
    assert rep["overall_passed"] is True
    assert _find_bare_numeric_lists(rep) == {}
    txt = format_report(rep)
    for pid in WHISPER_PROMPT_IDS:
        assert pid in txt

    # Co-reported acoustic whisper diagnostic keeps locked LUFS gate untouched
    from verify_v15_gate import is_whisper_fire, is_whisper_fire_acoustic
    assert is_whisper_fire(-2.1, -7.2, 0.0)[0] is False
    assert is_whisper_fire_acoustic(-2.1, -7.2, -24.8, 0.0) == (True, "tilt<=-4.0_and_delta_tilt<=-12.0")
    assert is_whisper_fire_acoustic(-2.1, -7.2, -8.0, 0.0)[0] is False
    assert is_whisper_fire_acoustic(-2.1, -7.2, -24.8, 0.20)[0] is False


def test_podium_mode_blind_room_and_unblind_answers(tmp_path: pathlib.Path) -> None:
    from build_blind_room import _STUDIO_PAGE, _STUDIO_SCRIPT, unblind_podium_answers

    # Create 3 runs across expressive, neutral, and short_ack prompts
    prompts = [
        ("savannah_07", "Savannah_en-American_F_1", "expressive", False, "[whisper] Wait a second."),
        ("imogen_07", "Imogen_en-British_F_1", "expressive", False, "[whisper] Keep your voice down."),
        ("cillian_09", "Cillian_en-Irish_M_1", "expressive", True, "[tired exhale] Long shift today."),
        ("savannah_01", "Savannah_en-American_F_1", "neutral", False, "Sure thing, agenda notes ready."),
        ("wyatt_15", "Wyatt_en-American_M_1", "short_ack", False, "Okay, stop."),
        ("rupert_01", "Rupert_en-British_M_1", "neutral", False, "Quarterly invoice is filed."),
        ("jett_01", "Jett_en-energetic_M_1", "neutral", False, "Morning timer is set."),
    ]
    run_ids = ("eng_stock", "eng_v15", "eng_teacher")
    run_dirs: list[pathlib.Path] = []
    sr = 24000
    t = np.arange(sr // 4, dtype=np.float32) / sr
    for r_i, rid in enumerate(run_ids):
        rd = tmp_path / rid
        rd.mkdir()
        recs = []
        for p_i, (pid, voice, bucket, custom, text) in enumerate(prompts):
            wav = rd / f"{pid}.wav"
            freq = 300.0 + r_i * 110.0 + p_i * 15.0
            sf.write(wav, 0.2 * np.sin(2.0 * np.pi * freq * t), sr, subtype="PCM_16")
            recs.append(
                {
                    "id": pid,
                    "voice": voice,
                    "bucket": bucket,
                    "custom": custom,
                    "text": text,
                    "raw_wav": str(wav),
                    "norm_wav": str(wav),
                    "empty_or_silent": False,
                }
            )
        (rd / "results.json").write_text(json.dumps({"meta": {"run_id": rid}, "results": recs}), encoding="utf-8")
        run_dirs.append(rd)

    # 1) Build & verify podium mode HTML
    html_p = tmp_path / "podium.html"
    key_p = tmp_path / "podium_key.json"
    key_meta = build_blind_room(run_dirs, html_p, key_p, seed=12345, title="Podium Test", podium_mode=True)
    assert key_meta["podium"] is True
    assert key_meta["studio"] is True
    ver = verify_blind_html(html_p, key_p)
    assert ver == {"ok": True, "groups": len(prompts), "clips": len(prompts) * 3}

    html_txt = html_p.read_text(encoding="utf-8")
    assert '"podium":true' in html_txt
    assert 'style="' not in html_txt
    assert 'style="' not in _STUDIO_SCRIPT
    assert 'style="' not in _STUDIO_PAGE
    assert "e.ctrlKey || e.metaKey || e.altKey" in _STUDIO_SCRIPT
    assert "All Tied [T]" in _STUDIO_SCRIPT
    assert "Cue Hit?:" in _STUDIO_SCRIPT

    # Preserve existing Studio co-winner mode (backwards-compatible)
    html_s = tmp_path / "studio.html"
    key_s = tmp_path / "studio_key.json"
    key_studio = build_blind_room(run_dirs, html_s, key_s, seed=12345, title="Studio Test", studio_mode=True)
    assert key_studio["podium"] is False
    assert key_studio["studio"] is True
    assert verify_blind_html(html_s, key_s)["ok"] is True

    # 2) Test unblind_podium_answers with explicit A=1,B=1,C=3 and A=1,C=2,B=3 rank patterns
    key_data = json.loads(key_p.read_text(encoding="utf-8"))
    by_pid_key = {g["prompt_id"]: g for g in key_data["groups"]}

    def _lbl_for(pid: str, target_run: str) -> str:
        for lbl, meta in by_pid_key[pid]["mapping"].items():
            if meta["run_id"] == target_run:
                return lbl
        raise KeyError(target_run)

    # Map desired engine ranks back to the shuffled A/B/C labels so we verify unmasking too!
    # Also test exact A=1,B=1,C=3 and A=1,C=2,B=3 rank schemas on the first two cards:
    answers_by_pid: dict[str, dict] = {}
    # Card 1 (savannah_07, expressive): v15=1, teacher=1, stock=3 (tie for 1st, 3rd loses to both), cue_hit="yes"
    answers_by_pid["savannah_07"] = {
        "ranks": {
            _lbl_for("savannah_07", "eng_v15"): 1,
            _lbl_for("savannah_07", "eng_teacher"): 1,
            _lbl_for("savannah_07", "eng_stock"): 3,
        },
        "best": "+".join(sorted([_lbl_for("savannah_07", "eng_v15"), _lbl_for("savannah_07", "eng_teacher")])),
        "cue_hit": "yes",
    }
    # Card 2 (imogen_07, expressive): teacher=1, v15=2, stock=3 (strict podium), cue_hit="partial"
    answers_by_pid["imogen_07"] = {
        "ranks": {
            _lbl_for("imogen_07", "eng_teacher"): 1,
            _lbl_for("imogen_07", "eng_v15"): 2,
            _lbl_for("imogen_07", "eng_stock"): 3,
        },
        "best": _lbl_for("imogen_07", "eng_teacher"),
        "cue_hit": "partial",
    }
    # Card 3 (cillian_09, expressive): All Tied (1, 1, 1), cue_hit="no"
    answers_by_pid["cillian_09"] = {
        "ranks": {"A": 1, "B": 1, "C": 1},
        "best": "Tie",
        "cue_hit": "no",
    }
    # Cards 4-7 (neutral & short_ack): v15=1, teacher=2, stock=3 -> v15 beats stock on 6/6 decisive cards!
    for pid in ("savannah_01", "wyatt_15", "rupert_01", "jett_01"):
        answers_by_pid[pid] = {
            "ranks": {
                _lbl_for(pid, "eng_v15"): 1,
                _lbl_for(pid, "eng_teacher"): 2,
                _lbl_for(pid, "eng_stock"): 3,
            },
            "best": _lbl_for(pid, "eng_v15"),
            "cue_hit": None,
        }

    ans_p = tmp_path / "podium_answers.json"
    ans_p.write_text(
        json.dumps({"version": key_data["bank_version"], "seed": 12345, "answers": answers_by_pid}),
        encoding="utf-8",
    )
    unb = unblind_podium_answers(key_p, ans_p)
    assert unb["n_groups"] == 7
    assert unb["n_answered"] == 7
    assert unb["n_unanswered"] == 0

    # Mean podium ranks:
    # eng_v15:     [1, 2, 1, 1, 1, 1, 1] -> 8/7 = 1.1429
    # eng_teacher: [1, 1, 1, 2, 2, 2, 2] -> 11/7 = 1.5714
    # eng_stock:   [3, 3, 1, 3, 3, 3, 3] -> 19/7 = 2.7143
    assert abs(unb["mean_rank"]["eng_v15"] - (8.0 / 7.0)) < 1e-4
    assert abs(unb["mean_rank"]["eng_teacher"] - (11.0 / 7.0)) < 1e-4
    assert abs(unb["mean_rank"]["eng_stock"] - (19.0 / 7.0)) < 1e-4

    # Pairwise checks:
    # eng_stock vs eng_v15: stock wins 0, v15 wins 6, ties 1 -> binom_p = 2 / 2^6 = 0.03125
    pw_sv = unb["pairwise"]["eng_stock_vs_eng_v15"]
    assert (pw_sv["wins_a"], pw_sv["wins_b"], pw_sv["ties"], pw_sv["n_decisive"]) == (0, 6, 1, 6)
    assert abs(pw_sv["binom_p"] - 0.03125) < 1e-6

    # eng_v15 vs eng_teacher: v15 wins 4 (cards 4-7), teacher wins 1 (card 2), ties 2 (cards 1 & 3)
    # binom_p(4, 5) = 2 * (1 + 5) / 32 = 12/32 = 0.375
    pw_vt = unb["pairwise"]["eng_v15_vs_eng_teacher"]
    assert (pw_vt["wins_a"], pw_vt["wins_b"], pw_vt["ties"], pw_vt["n_decisive"]) == (4, 1, 2, 5)
    assert abs(pw_vt["binom_p"] - 0.375) < 1e-6

    # Per-bucket breakdown
    assert set(unb["by_bucket"].keys()) == {"expressive", "neutral", "short_ack"}
    assert unb["by_bucket"]["neutral"]["n_answered"] == 3
    assert unb["by_bucket"]["neutral"]["mean_rank"]["eng_v15"] == 1.0
    assert unb["by_bucket"]["short_ack"]["n_answered"] == 1
    assert unb["by_bucket"]["expressive"]["n_answered"] == 3

    # Cue hit breakdown
    ch = unb["cue_hit"]
    assert ch["n_expressive_total"] == 3
    assert ch["n_expressive_rated"] == 3
    assert ch["counts"] == {"yes": 1, "partial": 1, "no": 1, "unrated": 0}
    assert abs(ch["hit_rate_yes"] - (1.0 / 3.0)) < 1e-4
    assert abs(ch["hit_rate_yes_or_partial"] - (2.0 / 3.0)) < 1e-4
    assert ch["by_top_engine"]["eng_v15"]["yes"] == 1
    assert ch["by_top_engine"]["eng_teacher"]["partial"] == 1
    assert set(ch["by_prompt_id"].keys()) == {"savannah_07", "imogen_07", "cillian_09"}

    # Explicit A=1, B=1, C=3 and A=1, C=2, B=3 direct literal-letter verification
    lit_key = {
        "schema": "voiceai.blind_room_key/1",
        "title": "Literal Podium",
        "seed": 1,
        "bank_version": "ver_lit",
        "runs": ["e1", "e2", "e3"],
        "groups": [
            {
                "group": 1,
                "prompt_id": "p_tie",
                "bucket": "expressive",
                "mapping": {"A": {"run_id": "e1"}, "B": {"run_id": "e2"}, "C": {"run_id": "e3"}},
            },
            {
                "group": 2,
                "prompt_id": "p_strict",
                "bucket": "neutral",
                "mapping": {"A": {"run_id": "e1"}, "B": {"run_id": "e2"}, "C": {"run_id": "e3"}},
            },
        ],
    }
    lit_ans = {
        "version": "ver_lit",
        "answers": {
            "p_tie": {"ranks": {"A": 1, "B": 1, "C": 3}, "best": "A+B", "cue_hit": "yes"},
            "p_strict": {"ranks": {"A": 1, "C": 2, "B": 3}, "best": "A", "cue_hit": None},
        },
    }
    lk_p, la_p = tmp_path / "lit_k.json", tmp_path / "lit_a.json"
    lk_p.write_text(json.dumps(lit_key), encoding="utf-8")
    la_p.write_text(json.dumps(lit_ans), encoding="utf-8")
    lit_unb = unblind_podium_answers(lk_p, la_p)
    assert lit_unb["mean_rank"] == {"e1": 1.0, "e2": 2.0, "e3": 2.5}
    assert lit_unb["pairwise"]["e1_vs_e2"]["wins_a"] == 1
    assert lit_unb["pairwise"]["e1_vs_e2"]["wins_b"] == 0
    assert lit_unb["pairwise"]["e1_vs_e2"]["ties"] == 1
    assert lit_unb["pairwise"]["e1_vs_e3"]["wins_a"] == 2
    assert lit_unb["pairwise"]["e1_vs_e3"]["binom_p"] == 0.5
    assert lit_unb["pairwise"]["e2_vs_e3"]["wins_a"] == 1
    assert lit_unb["pairwise"]["e2_vs_e3"]["wins_b"] == 1
    assert lit_unb["pairwise"]["e2_vs_e3"]["binom_p"] == 1.0


def test_tag_steer_adapter_bug_fixes() -> None:
    from tag_steer_adapter import _classify_tag, apply_tag_steering, build_tag_steering

    # 1) Bare-'!' auto-steering is gated behind steer_exclamations=False (and enable_urgent_shout=False)
    assert build_tag_steering("Back away!") == {}
    assert build_tag_steering("Step back! The kettle just boiled over.") == {}
    assert build_tag_steering("Back away!", steer_exclamations=True) == {}
    assert build_tag_steering("Back away!", enable_urgent_shout=True) == {}
    assert build_tag_steering("Back away!", steer_exclamations=True, enable_urgent_shout=True)["controls"] == {
        "delivery.urgent_shout": 1.0
    }
    assert apply_tag_steering({"text": "Back away!"}).get("controls") is None

    # 2) _IRONY_WARM_KW (including tired/weary/exhausted) takes priority over 'exhale' in _PARALING_KW
    for cue in ("tired exhale", "weary exhale", "exhausted sigh", "fatigued exhale", "drained breath"):
        assert _classify_tag(cue) == "delivery.irony_warm", cue
    assert build_tag_steering("[tired exhale] Long shift today.")["controls"] == {"delivery.irony_warm": 0.9}
    assert build_tag_steering("[sigh] Dear me.")["controls"] == {"delivery.paralinguistic": 0.9}
    assert build_tag_steering("[chuckle] Fine.")["controls"] == {"delivery.paralinguistic": 0.9}
    assert build_tag_steering("[whisper] Easy now.")["controls"] == {"delivery.whisper": 1.0}

    # 3) No collinear 0.35 * expressive.61b_acting co-injection on non-whisper/non-acting directions
    for prompt, expected_dir in (
        ("[sigh] Dear me.", "delivery.paralinguistic"),
        ("[tired exhale] Long shift today.", "delivery.irony_warm"),
        ("[measured dry irony] Naturally.", "delivery.irony_warm"),
    ):
        res = build_tag_steering(prompt)
        assert list(res["controls"].keys()) == [expected_dir], (prompt, res)
        assert "expressive.61b_acting" not in res["controls"]
    res_shout = build_tag_steering("[firm urgent shout] Back away!", enable_urgent_shout=True)
    assert res_shout["controls"] == {"delivery.urgent_shout": 1.0}
    assert "expressive.61b_acting" not in res_shout["controls"]

    # 4) Contaminated delivery.urgent_shout is gated behind enable_urgent_shout=False
    assert build_tag_steering("[firm urgent shout] Back away!") == {}
    assert build_tag_steering("[urgent, breathless] Move now!") == {}
    assert apply_tag_steering({"text": "[firm urgent shout] Back away!"}).get("controls") is None
    assert (
        apply_tag_steering({"text": "[firm urgent shout] Back away!"}, enable_urgent_shout=True)["controls"]
        == {"delivery.urgent_shout": 1.0}
    )
    # Multi-tag span skips disabled urgent_shout without turning it into another direction
    sp_skip = build_tag_steering("[firm urgent shout] Back! [sigh] Okay.", use_spans=True)
    assert sp_skip["controls"] == {"delivery.paralinguistic": 0.9}
    assert "control_spans" not in sp_skip
    sp_opt = build_tag_steering("[firm urgent shout] Back! [sigh] Okay.", use_spans=True, enable_urgent_shout=True)
    assert [next(iter(s["controls"])) for s in sp_opt["control_spans"]] == [
        "delivery.urgent_shout",
        "delivery.paralinguistic",
    ]
    # Unflagged controls_cfg_scale is not emitted when urgent_shout is gated to empty
    assert "controls_cfg_scale" not in build_tag_steering(
        "[firm urgent shout] Back away!", controls_cfg_scale=1.5
    )
    assert build_tag_steering(
        "[firm urgent shout] Back away!", controls_cfg_scale=1.5, enable_urgent_shout=True
    )["controls_cfg_scale"] == 1.5

    # 5) IPv6 URLs, bracket indexing, dates, and [pause:] must not trigger steering
    for non_tag in (
        "Check https://user:pass@[2001:0db8:85a3::8a2e:0370:7334]:8443/reports now.",
        "Open http://[::1]:8080/health please.",
        "Check [::1]:8080 directly.",
        "Set items[0] and config[env] on [2026-12-27] tag [1].",
        "[pause:0.6] Next clause.",
    ):
        assert build_tag_steering(non_tag) == {}, non_tag
        assert apply_tag_steering({"text": non_tag}).get("controls") is None, non_tag
    sp_url = build_tag_steering(
        "[sigh] See https://example.com/[not-a-tag] then [chuckle] okay.",
        use_spans=True,
    )
    assert [next(iter(s["controls"])) for s in sp_url["control_spans"]] == [
        "delivery.paralinguistic",
        "delivery.paralinguistic",
    ]
    assert sp_url["control_spans"][0]["start"] == len("[sigh]")


