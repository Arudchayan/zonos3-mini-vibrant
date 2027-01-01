"""Merge local voicing DSP + Modal neural scores, compute stats, and render Pareto curves.

Produces:
  - `benchmarks/results/whisper_steering_study_scores.json`
  - `benchmarks/results/whisper_steering_pareto.png`
  - `benchmarks/results/whisper_steering_pareto.pdf`

All paired comparisons use speaker-clustered bootstrap 95% CIs (B=10,000, seed=20261228)
across the 8 LibriSpeech `test.clean` speakers.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from collections import defaultdict
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _cluster_boot(by_spk: dict[str, list[float]], b: int = 10000, seed: int = 20261228) -> dict[str, Any]:
    spks = sorted(by_spk.keys())
    all_v = [x for s in spks for x in by_spk[s]]
    if not all_v:
        return {"mean": None, "ci95": [None, None], "n_spks": 0, "n_items": 0}
    mean_v = float(np.mean([np.mean(by_spk[s]) for s in spks]))
    if len(spks) < 2:
        return {"mean": round(mean_v, 4), "ci95": [round(mean_v, 4), round(mean_v, 4)], "n_spks": len(spks), "n_items": len(all_v)}
    spk_means = np.array([np.mean(by_spk[s]) for s in spks], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(spks), size=(b, len(spks)))
    boot = np.mean(spk_means[idx], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": round(mean_v, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "n_spks": len(spks), "n_items": len(all_v)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=pathlib.Path, default=pathlib.Path("data/voice_lab/eval_v1_runs/whisper_steering_study/manifest.json"))
    p.add_argument("--neural", type=pathlib.Path, default=pathlib.Path("benchmarks/results/whisper_steering_neural_scores.json"))
    p.add_argument("--out-json", type=pathlib.Path, default=pathlib.Path("benchmarks/results/whisper_steering_study_scores.json"))
    p.add_argument("--out-png", type=pathlib.Path, default=pathlib.Path("benchmarks/results/whisper_steering_pareto.png"))
    p.add_argument("--out-pdf", type=pathlib.Path, default=pathlib.Path("benchmarks/results/whisper_steering_pareto.pdf"))
    args = p.parse_args()

    man = json.loads(args.manifest.read_text(encoding="utf-8"))
    neu = json.loads(args.neural.read_text(encoding="utf-8"))
    neu_map = {f"{s['arm']}::{s['item_id']}": s for s in neu["scores"]}

    merged: list[dict[str, Any]] = []
    for e in man["entries"]:
        k = f"{e['arm']}::{e['item_id']}"
        ns = neu_map.get(k, {})
        vm = dict(e.get("voicing") or {})
        if vm.get("active_frames") == 0:
            vm["voiced_frac"] = None
        merged.append({
            **e,
            "voicing": vm,
            "voiced_frac": vm.get("voiced_frac"),
            "hnr_db": vm.get("hnr_db"),
            "cpp_db": vm.get("cpp_db"),
            "band_ratio_db": vm.get("band_ratio_db"),
            "lufs": vm.get("lufs"),
            "wespk_sim": ns.get("wespk_sim"),
            "wer": ns.get("wer"),
            "whisper_read_aloud": bool(ns.get("whisper_read_aloud", False)),
            "utmosv2": ns.get("utmosv2"),
            "utmos22": ns.get("utmos22"),
            "audiobox_ce": ns.get("audiobox_ce"),
            "audiobox_pq": ns.get("audiobox_pq"),
        })

    METRICS = ("voiced_frac", "hnr_db", "cpp_db", "band_ratio_db", "lufs", "wespk_sim", "wer", "utmosv2", "utmos22", "audiobox_ce", "audiobox_pq")

    # Index by (arm, item_id) for paired deltas
    by_arm_item = {(r["arm"], r["item_id"]): r for r in merged}
    arms = sorted({r["arm"] for r in merged})

    arm_summaries: dict[str, Any] = {}
    paired_vs_tag: dict[str, Any] = {}
    paired_vs_plain: dict[str, Any] = {}

    for arm in arms:
        rows = [r for r in merged if r["arm"] == arm]
        s_entry: dict[str, Any] = {
            "group": rows[0]["group"],
            "source_index": rows[0]["source_index"],
            "dose": rows[0]["dose"],
            "perturbation_l2_norm": rows[0]["perturbation_l2_norm"],
            "tagged": rows[0]["tagged"],
            "n_total": len(rows),
            "n_no_active": sum(r["voicing"].get("active_frames") == 0 for r in rows),
            "n_empty": sum(1 for r in rows if r.get("empty")),
            "n_hit_cap": sum(1 for r in rows if r.get("hit_cap")),
            "n_whisper_read_aloud": sum(1 for r in rows if r.get("whisper_read_aloud")),
            "metrics": {},
        }
        for m in METRICS:
            vals = [r[m] for r in rows if r.get(m) is not None and not r.get("empty")]
            s_entry["metrics"][m] = round(float(np.mean(vals)), 4) if vals else None
        # Paired deltas vs plain_neutral and tag_only
        for ref_arm, target_dict in (("plain_neutral", paired_vs_plain), ("tag_only", paired_vs_tag)):
            if arm == ref_arm or not any(r["arm"] == ref_arm for r in merged):
                continue
            d_entry: dict[str, Any] = {}
            for m in ("voiced_frac", "hnr_db", "cpp_db", "band_ratio_db", "lufs", "wespk_sim", "wer", "utmosv2"):
                by_spk: dict[str, list[float]] = defaultdict(list)
                for r in rows:
                    rr = by_arm_item.get((ref_arm, r["item_id"]))
                    if rr is None or r.get(m) is None or rr.get(m) is None or r.get("empty") or rr.get("empty"):
                        continue
                    by_spk[r["speaker_id"]].append(float(r[m]) - float(rr[m]))
                d_entry[m] = _cluster_boot(by_spk)
            target_dict[arm] = d_entry
        arm_summaries[arm] = s_entry

    out = {
        "schema": "voiceai.whisper_steering_study_scores/1",
        "n_merged": len(merged),
        "bootstrap": {"B": 10000, "seed": 20261228, "cluster": "speaker_id"},
        "arms": arm_summaries,
        "paired_vs_plain_neutral": paired_vs_plain,
        "paired_vs_tag_only": paired_vs_tag,
        "rows": merged,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    render_plot(arm_summaries, args.out_png, args.out_pdf)
    print(f"[analyze_ws] DONE -> {args.out_json}, {args.out_png}, {args.out_pdf}")


def render_plot(arm_summaries, out_png, out_pdf):
    # Render clean enlarged 3-panel Pareto + Dose-Response figure
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.4), dpi=220)
    styles = {
        "upstream_L9": ("#3b82f6", "o", "Upstream L9 (steer.gguf)"),
        "student_L9": ("#e05a2b", "s", "Student L9 (steer_v15.gguf)"),
        "student_L8": ("#10b981", "^", "Student L8 (neighbor)"),
        "student_L7": ("#8b5cf6", "D", "Student L7 (global attn)"),
    }

    # Panel A: Voiced Fraction (YIN periodicity estimate) vs WeSpeaker Identity
    ax = axes[0]
    for grp, (col, mk, lbl) in styles.items():
        pts = sorted(
            [v for v in arm_summaries.values() if v["group"] == grp and v["tagged"]],
            key=lambda x: x["dose"],
        )
        if not pts:
            continue
        xs = [p["metrics"]["voiced_frac"] for p in pts]
        ys = [p["metrics"]["wespk_sim"] for p in pts]
        ax.plot(xs, ys, color=col, marker=mk, linewidth=2.0, markersize=7.2, label=lbl)
        for p in pts:
            dx, dy = (4, 5)
            if grp == "upstream_L9" and abs(p["dose"] - 1.80) < 0.01:
                dx, dy = (5, -10)
            elif grp == "student_L7" and abs(p["dose"] - 0.75) < 0.01:
                dx, dy = (-16, 7)
            ax.annotate(f"{p['dose']:.2f}", (p["metrics"]["voiced_frac"], p["metrics"]["wespk_sim"]),
                        textcoords="offset points", xytext=(dx, dy), fontsize=8.0, color=col)
    for special, col, mk, lbl in (
        ("plain_neutral", "#6b7280", "X", "Plain neutral"),
        ("tag_only", "#111827", "*", "Tag only ([whisper])"),
        ("plain_plus_student_L9_d100", "#f59e0b", "P", "No tag + Student L9 (1.0)"),
    ):
        if special in arm_summaries:
            m = arm_summaries[special]["metrics"]
            ax.scatter([m["voiced_frac"]], [m["wespk_sim"]], color=col, marker=mk, s=110, zorder=5, label=lbl)
    ax.set_xlabel("Voiced Frame Fraction (YIN periodicity est.)", fontsize=10.5)
    ax.set_ylabel("WeSpeaker Cosine vs. Ref", fontsize=10.5)
    ax.set_title("A. Voicing Est. vs. Speaker Similarity", fontsize=11.5, fontweight="bold")
    ax.tick_params(labelsize=9.5)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper left")

    # Panel B: Perturbation L2 Norm vs Voiced Fraction
    ax = axes[1]
    for grp, (col, mk, lbl) in styles.items():
        pts = sorted(
            [v for v in arm_summaries.values() if v["group"] == grp and v["tagged"]],
            key=lambda x: x["perturbation_l2_norm"],
        )
        if not pts:
            continue
        ax.plot([p["perturbation_l2_norm"] for p in pts], [p["metrics"]["voiced_frac"] for p in pts],
                color=col, marker=mk, linewidth=2.0, markersize=7.2, label=lbl)
    if "tag_only" in arm_summaries:
        ax.axhline(arm_summaries["tag_only"]["metrics"]["voiced_frac"], color="#111827", linestyle="--", linewidth=1.2, label="Tag only")
    if "plain_neutral" in arm_summaries:
        ax.axhline(arm_summaries["plain_neutral"]["metrics"]["voiced_frac"], color="#6b7280", linestyle=":", linewidth=1.2, label="Plain neutral")
    if "plain_plus_student_L9_d100" in arm_summaries:
        pns = arm_summaries["plain_plus_student_L9_d100"]
        ax.scatter([pns["perturbation_l2_norm"]], [pns["metrics"]["voiced_frac"]], color="#f59e0b", marker="P", s=110, zorder=5, label="No tag + Student L9 (1.0)")
    ax.set_xlabel("Perturbation L2 Norm ||dose · v||", fontsize=10.5)
    ax.set_ylabel("Voiced Frame Fraction (YIN)", fontsize=10.5)
    ax.set_title("B. Voicing Drop vs. Perturbation Norm", fontsize=11.5, fontweight="bold")
    ax.tick_params(labelsize=9.5)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper right")

    # Panel C: Perturbation L2 Norm vs Mean Utterance WER
    ax = axes[2]
    for grp, (col, mk, lbl) in styles.items():
        pts = sorted(
            [v for v in arm_summaries.values() if v["group"] == grp and v["tagged"]],
            key=lambda x: x["perturbation_l2_norm"],
        )
        if not pts:
            continue
        ax.plot([p["perturbation_l2_norm"] for p in pts], [100.0 * p["metrics"]["wer"] for p in pts],
                color=col, marker=mk, linewidth=2.0, markersize=7.2, label=lbl)
    if "plain_plus_student_L9_d100" in arm_summaries:
        pns = arm_summaries["plain_plus_student_L9_d100"]
        ax.scatter([pns["perturbation_l2_norm"]], [100.0 * pns["metrics"]["wer"]], color="#f59e0b", marker="P", s=110, zorder=5, label="No tag + Student L9 (1.0)")
    if "tag_only" in arm_summaries:
        ax.axhline(100.0 * arm_summaries["tag_only"]["metrics"]["wer"], color="#111827", linestyle="--", linewidth=1.2, label="Tag only")
    ax.set_xlabel("Perturbation L2 Norm ||dose · v||", fontsize=10.5)
    ax.set_ylabel("Mean Utterance WER (%)", fontsize=10.5)
    ax.set_title("C. Mean Utt. WER vs. Perturbation Norm", fontsize=11.5, fontweight="bold")
    ax.tick_params(labelsize=9.5)
    ax.grid(True, alpha=0.25)

    fig.suptitle("Controlled Whisper Steering Study — 8 LibriSpeech Voices × 6 Neutral Sentences (V1.5 Checkpoint)", fontsize=12.2, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    if out_pdf:
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
