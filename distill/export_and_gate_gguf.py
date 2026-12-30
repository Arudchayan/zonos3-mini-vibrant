"""Quantized-first GGUF exporter & eval-v1 kill-gate evaluator for ZONOS3-Mini checkpoints.

Pipeline:
1. Convert merged PyTorch checkpoint (`model.pth`, `params.json`, `tokenizer/`) to
   `backbone-ptq.gguf` via `convert_gguf.py lm --outtype q4_0-exp-q8_0-mix`.
2. Repack `experts.bin` dynamically (`VOICEAI_REPACK_SAVE=1`).
3. Run `benchmarks/bench_eval_v1.py` (`--gpu-decoder --compressor relaxed --temperature 0.25 --steer`).
4. Check every Stage 1 / Stage 2 kill gate anchored to R4 `r4_stock_gpu` per-voice floors.
5. Build masked blind A/B HTML listening room vs `r4_tuned_gpu` (+ optional `r5_ming3_q8_icl_modeB_sw36`).

Local gate dry-run check ($0):
    uv run python distill/export_and_gate_gguf.py --dry-run-gate \
      --candidate-results data/voice_lab/eval_v1_runs/r4_tuned_gpu/results.json \
      --stage pilot
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
from typing import Any

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
CONVERT_GGUF = pathlib.Path(r"E:\C-overflow\zonos3-mini\tools\convert_gguf.py")

# Stock-anchored WeSpeaker per-voice floors from R4 r4_stock_gpu
STOCK_WESPK_FLOORS = {
    "Savannah": 0.7615,
    "Imogen": 0.7738,
    "Jett": 0.7826,
    "Cillian": 0.6687,
    "Wyatt": 0.6926,
    "Rupert": 0.7445,
}


def evaluate_kill_gates(results_payload: dict[str, Any], *, stage: str = "pilot") -> dict[str, Any]:
    s = results_payload["summary"]
    rows = results_payload["results"]
    wer_cap = 0.030 if stage == "pilot" else 0.025
    max_rtf = 0.35 if stage == "pilot" else 0.30
    lit_rows = [r for r in rows if r.get("literal_word_retained") is not None]
    lit_frac = (sum(bool(r["literal_word_retained"]) for r in lit_rows) / len(lit_rows)) if lit_rows else 0.0
    wyatt_rows = [r for r in rows if str(r["voice"]).startswith("Wyatt")]
    wyatt_empty = sum(1 for r in wyatt_rows if r.get("empty_or_silent"))

    # Per-voice WeSpeaker delta vs stock Mini. Missing voices must fail, not silently pass.
    voice_deltas: dict[str, float] = {}
    voice_pass = True
    tol = 0.03 if stage == "pilot" else 0.02
    for vname, stock_sim in STOCK_WESPK_FLOORS.items():
        v_rows = [r for r in rows if str(r["voice"]).startswith(vname) and not r.get("empty_or_silent")]
        if not v_rows:
            voice_pass = False
            continue
        mean_sim = sum(float(r["sim_independent"]) for r in v_rows) / len(v_rows)
        delta = round(mean_sim - stock_sim, 4)
        voice_deltas[vname] = delta
        if delta < -tol:
            voice_pass = False

    checks = {
        "zero_empty_and_errors": bool(rows) and s["empty_or_silent"] == 0 and s["errors"] == 0,
        "zero_wyatt_empty": bool(wyatt_rows) and wyatt_empty == 0,
        "zero_eos_runaway": s["eos_runaway"] == 0,
        "zero_tag_read_aloud": s["tag_read_aloud"] == 0,
        "literal_retained_ge_95pct": bool(lit_rows) and lit_frac >= 0.95,
        "wer_parakeet_and_whisper_ok": s["wer_parakeet"] <= wer_cap and s["wer_whisper"] <= wer_cap,
        "per_voice_wespk_ok": voice_pass,
        "rtf_p50_ok": s["rtf_p50"] <= max_rtf,
        "rss_le_800mib": s["peak_rss_mib"] <= 800.0,
    }
    return {
        "stage": stage,
        "run_id": results_payload["meta"]["run_id"],
        "all_pass": all(checks.values()),
        "failed": [k for k, v in checks.items() if not v],
        "checks": checks,
        "metrics": {
            "wer_parakeet": s["wer_parakeet"],
            "wer_whisper": s["wer_whisper"],
            "literal_retained_frac": round(lit_frac, 4),
            "rtf_p50": s["rtf_p50"],
            "peak_rss_mib": s["peak_rss_mib"],
            "voice_wespk_delta_vs_stock": voice_deltas,
        },
    }


def export_gguf_command(ckpt_dir: pathlib.Path, out_gguf: pathlib.Path, silence_frame: pathlib.Path | None = None) -> list[str]:
    cmd = [
        "uv", "run", "--package", "zonos3-tools", "python",
        str(CONVERT_GGUF), "lm", str(ckpt_dir),
        "--outtype", "q4_0-exp-q8_0-mix",
        "-o", str(out_gguf),
    ]
    if silence_frame is not None:
        cmd.extend(["--silence-frame", str(silence_frame)])
    return cmd


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run-gate", action="store_true", help="Evaluate kill gates on an existing results.json.")
    p.add_argument("--candidate-results", type=pathlib.Path, required=False)
    p.add_argument("--stage", choices=("pilot", "v1"), default="pilot")
    p.add_argument("--ckpt-dir", type=pathlib.Path, required=False)
    p.add_argument("--out-gguf", type=pathlib.Path, required=False)
    args = p.parse_args()
    if args.dry_run_gate:
        if not args.candidate_results:
            raise SystemExit("--candidate-results required for --dry-run-gate")
        payload = json.loads(args.candidate_results.read_text(encoding="utf-8"))
        print(json.dumps(evaluate_kill_gates(payload, stage=args.stage), indent=2))
        return
    if not args.ckpt_dir or not args.out_gguf:
        raise SystemExit("Provide --ckpt-dir and --out-gguf (or --dry-run-gate).")
    cmd = export_gguf_command(args.ckpt_dir, args.out_gguf)
    print("Export command:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
