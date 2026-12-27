"""Finalize V1 evaluation outputs from Modal L4 GPU scoring JSON.

Writes:
  1. `data/voice_lab/eval_v1_runs/v1_teacher_61b_ceiling/results.json`
  2. `docs/V1_EVAL_DIAGNOSTICS.md`
  3. `data/voice_lab/eval_v1_runs/v1_eval_blind.html` + `v1_eval_key.json` (verified)

Usage:
    uv run python benchmarks/finalize_v1_report.py
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import sys
from typing import Any

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT_DIR / "benchmarks"
RUNS_DIR = ROOT_DIR / "data" / "voice_lab" / "eval_v1_runs"
COMP_JSON = ROOT_DIR / "benchmarks" / "results" / "v1_full_comparison.json"
OUT_MD = ROOT_DIR / "docs" / "V1_EVAL_DIAGNOSTICS.md"

sys.path.insert(0, str(BENCH_DIR))

from build_blind_room import build_blind_room, verify_blind_html  # noqa: E402
from eval_v1_spec import load_eval_v1  # noqa: E402


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def main() -> None:
    data = json.loads(COMP_JSON.read_text(encoding="utf-8"))
    eval_rows = {r["id"]: r for r in load_eval_v1()}

    # 1) Write Teacher results.json matching build_blind_room schema
    t_dir = RUNS_DIR / "v1_teacher_61b_ceiling"
    t_records = []
    for r in data["teacher_records"]:
        er = eval_rows[r["id"]]
        raw_wav = t_dir / "raw" / f"{r['id']}.wav"
        norm_wav = t_dir / "norm" / f"{r['id']}.wav"
        t_records.append({
            **r,
            "text": er["text"],
            "raw_wav": str(raw_wav.relative_to(ROOT_DIR)).replace("\\", "/"),
            "norm_wav": str(norm_wav.relative_to(ROOT_DIR)).replace("\\", "/"),
        })
    t_summary = data["eval_summaries"]["v1_teacher_61b_ceiling"]["summary"]
    t_payload = {
        "meta": {
            "schema": "voiceai.eval_v1_run/2",
            "run_id": "v1_teacher_61b_ceiling",
            "engine": "zonos3-small-61b-q8",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "asr_model": data["asr_model"],
            "mos_model": data["mos_model"],
        },
        "summary": t_summary,
        "results": t_records,
    }
    (t_dir / "results.json").write_text(json.dumps(t_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[finalize] wrote {t_dir / 'results.json'}", flush=True)

    # 2) Build comprehensive Markdown report
    order = [
        "v1_teacher_61b_ceiling",
        "v1_base_stock_p3",
        "v1_s1b_inline_sw36",
        "v1_s2a_mix_p3",
        "v1_s2b_mix_p3",
        "v1_s2a_q8_p3",
    ]
    es = data["eval_summaries"]
    ss = data["stress_summary"]
    sc = data["seat2_scorecard"]
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    lines = [
        "# V1 Unconfounded Evaluation, UTMOSv2 & OOD Diagnostics",
        "",
        f"- **Generated (UTC):** `{now}`",
        f"- **ASR (matched across ALL runs):** `{data['asr_model']}` + local CPU Parakeet-TDT-v2",
        f"- **Perceptual MOS:** `{data['mos_model']}`" + (f" (note: `{data['mos_error']}`)" if data.get("mos_error") else ""),
        f"- **Modal L4 Scoring Time / Est. Cost:** `{data['elapsed_s']} s` (`${data['est_l4_usd']}`)",
        "- **Local Synthesis Flags (all Mini runs):** `--gpu-decoder --compressor relaxed --temperature 0.25 --silence-prefill 3`, no `--steer`, per-clip frozen `seed`, `plain` for stock / `inline` for distilled, warm pre-repack.",
        "",
        "## 1. Frozen `eval-v1` (120 clips, 6 voices; `sw36` = 36 clips)",
        "",
        "| Run | OK | Empty | Babble | WER (Turbo/OK) | WER Parakeet | Tag Leak | Literal | WeSpk | MOS | RTF p50 | TTFA raw/aud | Host CPU | RSS / WDDM ded |",
        "|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---|---:|---|",
    ]
    for rid in order:
        if rid not in es:
            continue
        s = es[rid]["summary"]
        lp = es[rid]["local_perf"]
        ttfa = f"{_fmt(lp.get('ttfa_raw_p50_ms'), 0)}/{_fmt(lp.get('ttfa_audible_p50_ms'), 0)} ms" if lp.get("ttfa_raw_p50_ms") is not None else "n/a"
        mem = f"{_fmt(lp.get('peak_rss_mib'), 0)} / {_fmt(lp.get('wddm_dedicated_mib'), 0)} MiB" if lp.get("peak_rss_mib") is not None else "n/a"
        rtf = f"{_fmt(lp.get('rtf_p50'), 2)}x" if lp.get("rtf_p50") is not None else "n/a"
        cpu = f"{_fmt(lp.get('host_cpu_p50_pct'), 0)}%" if lp.get("host_cpu_p50_pct") is not None else "n/a"
        lines.append(
            f"| `{rid}` | {s['n_ok']}/{s['n_total']} | {s['empty']} | {s['babble']} | "
            f"{s['wer_whisper_turbo']:.4f}/{s['wer_whisper_turbo_ok_only']:.4f} | {_fmt(lp.get('wer_parakeet'))} | "
            f"{s['tag_leak']} | {s['literal_retained']} | {_fmt(s['wespk_mean'])} | {_fmt(s['mos_mean'])} | "
            f"{rtf} | {ttfa} | {cpu} | {mem} |"
        )

    lines.extend([
        "",
        "## 2. Per-Bucket Whisper-Turbo WER (penalized) & Held-Out Custom Cues",
        "",
        "| Run | Neutral | Expressive | Adversarial | Short Ack | Literal Neg | Custom 12 (WER / leak / MOS) |",
        "|---|---|---|---|---|---|---|",
    ])
    for rid in order:
        if rid not in es:
            continue
        b = es[rid]["summary"]["by_bucket"]
        cols = [f"{b[k]['wer_whisper_turbo']:.4f}" if k in b else "n/a" for k in ("neutral", "expressive", "adversarial", "short_ack", "literal_negative")]
        cu = es[rid]["summary"].get("custom_cues")
        cu_s = f"{cu['wer_whisper_turbo']:.4f} / {cu['tag_leak']} / {_fmt(cu['mos_mean'])}" if cu else "n/a"
        lines.append(f"| `{rid}` | " + " | ".join(cols) + f" | {cu_s} |")

    lines.extend([
        "",
        "## 3. `-23 LUFS` Loudness-Invariant Prosody (`expressive - neutral` delta)",
        "",
        "| Run | F0 IQR Δ (st) | RMS DR Δ (dB) | Spectral Tilt Δ (dB) | Pause Ratio Δ | Breath Floor Δ | Gaps >180ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for rid in order:
        if rid not in es:
            continue
        s = es[rid]["summary"]
        pd = s["prosody_delta_exp_minus_neu"]
        lines.append(
            f"| `{rid}` | {_fmt(pd['f0_iqr_st'])} | {_fmt(pd['rms_dr_db'])} | {_fmt(pd['spectral_tilt_db'])} | "
            f"{_fmt(pd['pause_ratio'])} | {_fmt(pd['breath_floor_norm'])} | {s['quiet_gaps_gt180ms']} |"
        )

    lines.extend([
        "",
        "## 4. OOD Unseen-Speaker Zero-Shot (`unseen_synth_150`, 50 clips / 10 unseen speakers)",
        "",
        "| Engine | Empty | WER (Turbo) | WeSpk | MOS | Babble | Tag Leak | Literal |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for eng in ("teacher_61b", "stock", "v1_s2a", "v1_s2b"):
        if eng not in ss["unseen_50"]:
            continue
        u = ss["unseen_50"][eng]
        lines.append(f"| `{eng}` | {u['empty']} | {u['wer_whisper_turbo']:.4f} | {_fmt(u['wespk_mean'])} | {_fmt(u['mos_mean'])} | {u['babble']} | {u['tag_leak']} | {u['literal_retained']} |")

    lines.extend([
        "",
        "## 5. Long-Form Premature-EOA Stress (`20` paragraphs, 35–60 words)",
        "",
        "| Engine | Empty | Premature EOA | WER (Turbo) Neu/Exp | MOS | Tag Leak | Mean Dur | Flagged |",
        "|---|---:|---:|---|---:|---:|---:|---|",
    ])
    for eng in ("stock", "v1_s2a", "v1_s2b"):
        if eng not in ss["long_form_20"]:
            continue
        lf = ss["long_form_20"][eng]
        lines.append(f"| `{eng}` | {lf['empty']} | {lf['premature_eoa']}/20 ({lf['premature_eoa_pct']}%) | {lf['wer_neutral']:.4f}/{lf['wer_expressive']:.4f} | {_fmt(lf['mos_mean'])} | {lf['tag_leak']} | {_fmt(lf['mean_audio_s'], 2)}s | `{','.join(lf['flagged_ids']) or 'none'}` |")

    lines.extend([
        "",
        "## 6. Raw-LLM ITN Stress (`20` prompts: currency, times, units, acronyms, URLs)",
        "",
        "| Engine | Empty | WER (Whisper-Turbo Raw) | Digit Recall |",
        "|---|---:|---:|---|",
    ])
    for eng in ("stock", "v1_s2a", "v1_s2b"):
        if eng not in ss["itn_20"]:
            continue
        it = ss["itn_20"][eng]
        lines.append(f"| `{eng}` | {it['empty']} | {it['wer_whisper_raw']:.4f} | {it['digits_hit']} ({it['digit_recall_pct']}%) |")
    if "v1_s2a" in ss["itn_20"] and ss["itn_20"]["v1_s2a"].get("samples"):
        lines.extend(["", "Sample `v1_s2a` ITN mismatches:", ""])
        for sm in ss["itn_20"]["v1_s2a"]["samples"]:
            lines.append(f"- `{sm['id']}` ({sm['hits']}): ref=`{sm['text']}` | hyp=`{sm['hyp_w']}`")

    lines.extend([
        "",
        "## 7. Seat-2 Hard Go/No-Go Scorecard",
        "",
        "| Gate | `v1_s2a` | `v1_s2b` |",
        "|---|---|---|",
    ])
    for gk in sc["v1_s2a"]:
        a, b = sc["v1_s2a"][gk], sc["v1_s2b"][gk]
        lines.append(f"| `{gk}` | **{'PASS' if a['pass'] else 'FAIL'}** ({a['val']}) | **{'PASS' if b['pass'] else 'FAIL'}** ({b['val']}) |")

    lines.extend(["", "## 8. Paired Bootstrap 95% CIs & Wilcoxon p-values", "", "```json", json.dumps(data["paired_stats"], indent=2), "```"])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[finalize] wrote {OUT_MD}", flush=True)

    # 3) Build & verify V1 Blind HTML Listening Room
    blind_runs = [
        RUNS_DIR / "v1_base_stock_p3",
        RUNS_DIR / "v1_s2a_mix_p3",
        RUNS_DIR / "v1_s2b_mix_p3",
        RUNS_DIR / "v1_teacher_61b_ceiling",
    ]
    blind_html = RUNS_DIR / "v1_eval_blind.html"
    blind_key = RUNS_DIR / "v1_eval_key.json"
    build_blind_room(blind_runs, blind_html, blind_key, seed=20261226, title="ZONOS3-Mini V1 vs Stock vs 61B Teacher (Blind ABX)")
    ver = verify_blind_html(blind_html, blind_key)
    print(f"[finalize] blind room {blind_html} -> {ver}", flush=True)
    assert ver.get("ok") is True, f"Blind room verify failed: {ver}"


if __name__ == "__main__":
    main()
