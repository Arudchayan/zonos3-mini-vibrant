"""Compare 61B Teacher `reference_cfg=1.0` vs `reference_cfg=1.35`, `stock`, and `v15_mix` on Seed-TTS-eval EN (200 clips).

Computes exact paired bootstrap 95% CIs (B=10,000, seed=20261228) and Wilcoxon signed-rank
p-values across WER (Whisper large-v3-turbo), WeSpeaker ResNet34, UTMOSv2, UTMOS22,
Audiobox CE, and Audiobox PQ.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
from typing import Any

import numpy as np
from jiwer import wer
from scipy.stats import wilcoxon


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9'\s]", " ", text.lower())).strip()


def _paired_stats(diffs: list[float], b: int = 10000, seed: int = 20261228) -> dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 0:
        return {"mean_diff": None, "ci95": [None, None], "wilcoxon_p": None, "n": 0}
    mean_d = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(b, arr.size))
    boot = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    pval = None
    if arr.size >= 5 and np.any(np.abs(arr) > 1e-12):
        pval = round(float(wilcoxon(arr).pvalue), 8)
    return {
        "mean_diff": round(mean_d, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "wilcoxon_p": pval,
        "n": int(arr.size),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cfg10-scores", type=pathlib.Path, default=pathlib.Path("benchmarks/results/seed_cfg10_neural_scores.json"))
    p.add_argument("--baseline-eval", type=pathlib.Path, default=pathlib.Path("benchmarks/results/v15_wave35_sota_61b_eval.json"))
    p.add_argument("--sota-manifest", type=pathlib.Path, default=pathlib.Path("data/voice_lab/eval_v1_runs/sota_public/manifest.json"))
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("benchmarks/results/seed_tts_teacher_cfg10_ablation.json"))
    args = p.parse_args()

    cfg10_raw = json.loads(args.cfg10_scores.read_text(encoding="utf-8"))
    base_eval = json.loads(args.baseline_eval.read_text(encoding="utf-8"))
    sota_man = json.loads(args.sota_manifest.read_text(encoding="utf-8"))

    ref_text_by_id = {
        e["id"]: e["plain_text"]
        for e in sota_man["entries"]
        if e["suite"] == "seed_tts_en" and e["engine"] == "stock"
    }

    cfg10_by_id = {s["item_id"]: s for s in cfg10_raw["scores"]}
    seed_base = base_eval["sota_public"]["seed_tts_en"]

    # Map field names between modal_score_whisper_study.py output and v15_wave35_sota_61b_eval.json
    metric_pairs = [
        ("wespk", "wespk_sim", "wespk"),
        ("utmosv2", "utmosv2", "utmosv2"),
        ("utmos22", "utmos22", "utmos22"),
        ("audiobox_ce", "audiobox_ce", "audiobox_ce"),
        ("audiobox_pq", "audiobox_pq", "audiobox_pq"),
    ]

    ids = sorted(set(cfg10_by_id.keys()) & set(seed_base["teacher_61b"]["clips_by_id"].keys()))
    if len(ids) != 200:
        print(f"[cfg10-ablation] WARNING: matched {len(ids)} / 200 IDs", flush=True)

    # Corpus WERs
    refs = [_norm(ref_text_by_id[i]) for i in ids]
    hyps_cfg10 = [_norm(cfg10_by_id[i]["hyp"]) for i in ids]
    hyps_cfg135 = [_norm(seed_base["teacher_61b"]["clips_by_id"][i]["hyp_w"]) for i in ids]
    hyps_stock = [_norm(seed_base["stock"]["clips_by_id"][i]["hyp_w"]) for i in ids]
    hyps_v15 = [_norm(seed_base["v15_mix"]["clips_by_id"][i]["hyp_w"]) for i in ids]

    summary = {
        "teacher_61b_cfg10": {
            "n": len(ids),
            "wer_whisper_turbo": round(float(wer(refs, hyps_cfg10)), 4),
            "wespk_mean": round(float(np.mean([cfg10_by_id[i]["wespk_sim"] for i in ids if cfg10_by_id[i]["wespk_sim"] is not None])), 4),
            "utmosv2_mean": round(float(np.mean([cfg10_by_id[i]["utmosv2"] for i in ids if cfg10_by_id[i]["utmosv2"] is not None])), 4),
            "utmos22_mean": round(float(np.mean([cfg10_by_id[i]["utmos22"] for i in ids if cfg10_by_id[i]["utmos22"] is not None])), 4),
            "audiobox_ce_mean": round(float(np.mean([cfg10_by_id[i]["audiobox_ce"] for i in ids if cfg10_by_id[i]["audiobox_ce"] is not None])), 4),
            "audiobox_pq_mean": round(float(np.mean([cfg10_by_id[i]["audiobox_pq"] for i in ids if cfg10_by_id[i]["audiobox_pq"] is not None])), 4),
        },
        "teacher_61b_cfg135": {
            "n": len(ids),
            "wer_whisper_turbo": round(float(wer(refs, hyps_cfg135)), 4),
            **{k: seed_base["teacher_61b"][k] for k in ("wespk_mean", "utmosv2_mean", "utmos22_mean", "audiobox_ce_mean", "audiobox_pq_mean")},
        },
        "stock": {
            "n": len(ids),
            "wer_whisper_turbo": round(float(wer(refs, hyps_stock)), 4),
            **{k: seed_base["stock"][k] for k in ("wespk_mean", "utmosv2_mean", "utmos22_mean", "audiobox_ce_mean", "audiobox_pq_mean")},
        },
        "v15_mix": {
            "n": len(ids),
            "wer_whisper_turbo": round(float(wer(refs, hyps_v15)), 4),
            **{k: seed_base["v15_mix"][k] for k in ("wespk_mean", "utmosv2_mean", "utmos22_mean", "audiobox_ce_mean", "audiobox_pq_mean")},
        },
    }

    # Paired bootstrap diffs: cfg10 minus {cfg135, stock, v15_mix}
    paired: dict[str, dict[str, Any]] = {}
    for other_name, other_clips in (
        ("teacher_61b_cfg135", seed_base["teacher_61b"]["clips_by_id"]),
        ("stock", seed_base["stock"]["clips_by_id"]),
        ("v15_mix", seed_base["v15_mix"]["clips_by_id"]),
    ):
        comp: dict[str, Any] = {}
        for out_k, c10_k, o_k in metric_pairs:
            diffs = []
            for i in ids:
                a = cfg10_by_id[i].get(c10_k)
                b = other_clips[i].get(o_k)
                if a is not None and b is not None:
                    diffs.append(float(a) - float(b))
            comp[out_k] = _paired_stats(diffs)
        # Per-item WER diff
        wer_diffs = []
        for i in ids:
            rn = _norm(ref_text_by_id[i])
            if not rn:
                continue
            w_a = float(wer(rn, _norm(cfg10_by_id[i]["hyp"])))
            w_b = float(wer(rn, _norm(other_clips[i]["hyp_w"])))
            wer_diffs.append(w_a - w_b)
        comp["wer_item_mean"] = _paired_stats(wer_diffs)
        paired[f"cfg10_minus_{other_name}"] = comp

    report = {
        "schema": "voiceai.seed_tts_teacher_cfg10_ablation/1",
        "n_matched": len(ids),
        "bootstrap": {"B": 10000, "seed": 20261228},
        "summary": summary,
        "paired": paired,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[cfg10-ablation] DONE -> {args.out}")
    for eng, vals in summary.items():
        print(f"  {eng:20s}: WER={vals['wer_whisper_turbo']:.4f} WeSpk={vals['wespk_mean']:.4f} UTMOSv2={vals['utmosv2_mean']:.4f} UTMOS22={vals['utmos22_mean']:.4f} CE={vals['audiobox_ce_mean']:.4f} PQ={vals['audiobox_pq_mean']:.4f}")


if __name__ == "__main__":
    main()
