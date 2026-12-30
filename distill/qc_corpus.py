"""Independent multi-signal QC pipeline for ZONOS3-Small teacher-generated corpora.

Reuses `benchmarks/eval_v1_metrics.py` + `ParakeetTranscribeCppASR` (zero training-repo leakage)
to filter teacher audio into a clean `Zyphra/ZONOS3_finetuning/preprocess.py`-ready manifest.

Example (local smoke check on R5 Ming-3.0 44.1 kHz clips):
    uv run python distill/qc_corpus.py \
      --results-json data/voice_lab/eval_v1_runs/r5_ming3_q8_icl_modeB_sw36/results.json \
      --out-dir data/voice_lab/eval_v1_runs/qc_smoke_test
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

import numpy as np
import soundfile as sf

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "benchmarks"))
sys.path.insert(0, str(ROOT_DIR / "src"))

from eval_v1_metrics import (  # noqa: E402
    WeSpeakerVerifier,
    WhisperLocalASR,
    compute_clause_or_repeat_drop,
    compute_literal_word_retained,
    compute_tag_read_aloud,
    cosine_similarity,
    resample_audio,
)
from utils import compute_wer  # noqa: E402

REF_DIR = ROOT_DIR / "data" / "voice_lab" / "eval_v1_refs"
MIN_DUR_S = 0.35
MAX_DUR_S = 25.0
MAX_WER_GENERAL = 0.05
MIN_WESPK_NEUTRAL = 0.68
MIN_WESPK_EXPRESSIVE = 0.62


def evaluate_clip_keep(
    row: dict[str, Any],
    *,
    duration_s: float,
    peak: float,
    dc_offset: float,
    wer_p: float,
    wer_w: float,
    tag_leak: bool,
    drop: bool,
    literal_ok: bool | None,
    wespk: float | None,
    require_speaker_sim: bool = True,
) -> tuple[bool, list[str]]:
    """Pure deterministic keep/reject rule (easy to unit test)."""
    reasons: list[str] = []
    if duration_s < MIN_DUR_S or peak < 0.001:
        reasons.append("empty_or_too_short")
    if duration_s > MAX_DUR_S:
        reasons.append("too_long_runaway")
    if peak >= 0.999:
        reasons.append("clipped")
    if abs(dc_offset) >= 0.01:
        reasons.append("dc_offset")
    bucket = row.get("bucket", "neutral")
    wer_limit = 0.0 if bucket in ("short_ack", "literal_negative") else MAX_WER_GENERAL
    if wer_p > wer_limit or wer_w > wer_limit:
        reasons.append(f"wer_exceeded(p={wer_p:.2f},w={wer_w:.2f})")
    if tag_leak:
        reasons.append("tag_read_aloud")
    if drop:
        reasons.append("clause_or_repeat_drop")
    if literal_ok is False or (bucket == "literal_negative" and literal_ok is not True):
        reasons.append("literal_word_missing")
    if require_speaker_sim and row.get("speaker_type", "voiceai_ref") == "voiceai_ref":
        if wespk is None:
            reasons.append("missing_wespk")
        else:
            floor = MIN_WESPK_EXPRESSIVE if bucket == "expressive" else MIN_WESPK_NEUTRAL
            if wespk < floor:
                reasons.append(f"low_wespk({wespk:.3f}<{floor:.2f})")
    return (len(reasons) == 0), reasons


def _write_report_md(path: pathlib.Path, report: dict[str, Any]) -> None:
    lines = [
        "# Corpus QC Report",
        "",
        f"- **Input clips:** {report['total']}",
        f"- **Kept / Rejected:** **{report['kept']}** / {report['rejected']} (**yield `{report['yield_pct']:.1f}%`**)",
        f"- **Total clean audio hours:** **`{report['clean_audio_hours']:.4f} h`**",
        f"- **Stage 1 Yield Gate (`>= 50%`):** `{'PASS' if report['yield_gate_pass'] else 'FAIL'}`",
        "",
        "## Rejection Reasons",
        "",
        "| Reason | Count |",
        "|---|---:|",
    ]
    for reason, count in sorted(report["reject_counts"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{reason}` | {count} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _score_from_results_json(results_json: pathlib.Path, out_dir: pathlib.Path) -> dict[str, Any]:
    """Fast local integration mode reusing already-computed ASR/WeSpk from an eval-v1 results.json."""
    payload = json.loads(results_json.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_lines: list[str] = []
    reject_counts: dict[str, int] = {}
    kept_s = 0.0
    kept = 0
    for r in payload["results"]:
        wav_path = ROOT_DIR / (r.get("raw_wav") or "")
        ok, reasons = evaluate_clip_keep(
            r,
            duration_s=float(r["audio_s"]),
            peak=10.0 ** (float(r.get("peak_dbfs", -6.0)) / 20.0),
            dc_offset=float(r.get("dc_offset", 0.0)),
            wer_p=float(r["wer_parakeet"]),
            wer_w=float(r["wer_whisper"]),
            tag_leak=bool(r["tag_read_aloud"]),
            drop=bool(r["clause_or_repeat_drop"]),
            literal_ok=r.get("literal_word_retained"),
            wespk=float(r["sim_independent"]) if r.get("sim_independent") is not None else None,
        )
        if ok:
            kept += 1
            kept_s += float(r["audio_s"])
            clean_lines.append(
                json.dumps(
                    {
                        "audio": str(wav_path).replace("\\", "/"),
                        "text": r["text"],
                        "speaker": r["voice"],
                    },
                    ensure_ascii=False,
                )
            )
        else:
            for rs in reasons:
                base = rs.split("(", 1)[0]
                reject_counts[base] = reject_counts.get(base, 0) + 1

    total = len(payload["results"])
    yield_pct = (kept / total * 100.0) if total else 0.0
    report = {
        "schema": "voiceai.qc_report/1",
        "source": str(results_json),
        "total": total,
        "kept": kept,
        "rejected": total - kept,
        "yield_pct": round(yield_pct, 2),
        "clean_audio_hours": round(kept_s / 3600.0, 4),
        "yield_gate_pass": yield_pct >= 50.0,
        "reject_counts": reject_counts,
    }
    (out_dir / "manifest_clean.jsonl").write_text("\n".join(clean_lines) + ("\n" if clean_lines else ""), encoding="utf-8")
    (out_dir / "qc_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_report_md(out_dir / "qc_report.md", report)
    return report


def score_raw_manifest(manifest_path: pathlib.Path, out_dir: pathlib.Path) -> dict[str, Any]:
    """Full multi-signal QC on a Modal teacher `manifest_raw.jsonl` + audio directory."""
    from voiceai.asr.parakeet import ParakeetTranscribeCppASR
    from voiceai.config import DEFAULT_HEX_PARAKEET

    rows = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    base_dir = manifest_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    parakeet = ParakeetTranscribeCppASR(model_path=DEFAULT_HEX_PARAKEET, backend="cpu", n_threads=4)
    whisper = WhisperLocalASR(cpu_threads=2)
    wespeaker = WeSpeakerVerifier()
    ref_embs: dict[str, np.ndarray] = {}
    for wav in REF_DIR.glob("*.wav"):
        ref_embs[wav.stem] = wespeaker.embed_file(wav)

    clean_lines: list[str] = []
    reject_counts: dict[str, int] = {}
    kept_s = 0.0
    kept = 0
    for r in rows:
        ap = pathlib.Path(r["audio"])
        if not ap.is_absolute():
            ap = base_dir / ap
        if not ap.is_file():
            reject_counts["missing_audio"] = reject_counts.get("missing_audio", 0) + 1
            continue
        audio, sr = sf.read(ap, dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        dur = audio.size / sr if sr else 0.0
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        dc = float(np.mean(audio)) if audio.size else 0.0
        hyp_p = parakeet._transcribe_blocking(resample_audio(audio, sr, 16000)).text if audio.size else ""
        hyp_w = whisper.transcribe(audio, sr) if audio.size else ""
        wer_p = compute_wer([r["plain_text"]], [hyp_p])
        wer_w = compute_wer([r["plain_text"]], [hyp_w])
        tag_leak = compute_tag_read_aloud(r.get("tags") or [], r["plain_text"], hyp_p, hyp_w)
        lit_ok = compute_literal_word_retained(r.get("target_literal_words") or [], hyp_p, hyp_w)
        drop = compute_clause_or_repeat_drop(r["plain_text"], hyp_p) or compute_clause_or_repeat_drop(r["plain_text"], hyp_w)
        wespk_val: float | None = None
        if r.get("speaker_type") == "voiceai_ref" and r["voice"] in ref_embs and audio.size:
            wespk_val = cosine_similarity(wespeaker.embed(audio, sr), ref_embs[r["voice"]])

        ok, reasons = evaluate_clip_keep(
            r,
            duration_s=dur,
            peak=peak,
            dc_offset=dc,
            wer_p=wer_p,
            wer_w=wer_w,
            tag_leak=tag_leak,
            drop=drop,
            literal_ok=lit_ok,
            wespk=wespk_val,
        )
        if ok:
            kept += 1
            kept_s += dur
            clean_lines.append(
                json.dumps(
                    {
                        "audio": str(ap).replace("\\", "/"),
                        "text": r["text"],
                        "speaker": r["voice"],
                    },
                    ensure_ascii=False,
                )
            )
        else:
            for rs in reasons:
                base = rs.split("(", 1)[0]
                reject_counts[base] = reject_counts.get(base, 0) + 1

    total = len(rows)
    yield_pct = (kept / total * 100.0) if total else 0.0
    report = {
        "schema": "voiceai.qc_report/1",
        "source": str(manifest_path),
        "total": total,
        "kept": kept,
        "rejected": total - kept,
        "yield_pct": round(yield_pct, 2),
        "clean_audio_hours": round(kept_s / 3600.0, 4),
        "yield_gate_pass": yield_pct >= 50.0,
        "reject_counts": reject_counts,
    }
    (out_dir / "manifest_clean.jsonl").write_text("\n".join(clean_lines) + ("\n" if clean_lines else ""), encoding="utf-8")
    (out_dir / "qc_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_report_md(out_dir / "qc_report.md", report)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--manifest", type=pathlib.Path, help="Raw teacher manifest_raw.jsonl")
    g.add_argument("--results-json", type=pathlib.Path, help="Reuse eval-v1 results.json for fast local smoke QC")
    p.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = p.parse_args()
    out = _score_from_results_json(args.results_json, args.out_dir) if args.results_json else score_raw_manifest(args.manifest, args.out_dir)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
