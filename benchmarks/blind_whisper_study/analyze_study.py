"""Analyze centrally collected blinded whisper listening study submissions.

Reads `responses/submissions.jsonl` + server-side `answer_key.json`:
  - Catch-trial sanity check (`plain_neutral` should score low on Whisper Adherence)
  - Per-arm means across Whisper Adherence, Speaker Identity, and Naturalness (1-5)
  - Ordinal Krippendorff's alpha (inter-rater agreement) per axis
  - Paired speaker-clustered bootstrap 95% CIs (B=10,000, seed=20261228) & Wilcoxon p-values
    comparing each steered arm against `tag_only` and against each other.

Usage:
    uv run python benchmarks/blind_whisper_study/analyze_study.py \
        --answer-key data/voice_lab/blind_whisper_study_pack/answer_key.json \
        --submissions data/voice_lab/blind_whisper_study_responses/submissions.jsonl \
        --out benchmarks/results/blind_whisper_study_analysis.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
from collections import defaultdict
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

AXES = ("whisper_adherence", "speaker_identity", "naturalness")


def _krippendorff_alpha_ordinal(units: dict[str, list[float]]) -> float | None:
    """Interval/ordinal-approx Krippendorff's alpha over unit -> list of rater scores."""
    valid = [v for v in units.values() if len(v) >= 2]
    if len(valid) < 2:
        return None
    n_tot = sum(len(v) for v in valid)
    all_vals = np.array([x for v in valid for x in v], dtype=np.float64)
    if np.var(all_vals) < 1e-12:
        return 1.0
    # Observed disagreement Do (interval metric)
    do_num = 0.0
    for v in valid:
        arr = np.asarray(v, dtype=np.float64)
        m = arr.size
        diff_sq = (arr[:, None] - arr[None, :]) ** 2
        do_num += float(np.sum(diff_sq)) / float(m - 1)
    do = do_num / float(n_tot)
    # Expected disagreement De
    de = 2.0 * float(np.var(all_vals, ddof=1))
    return round(float(1.0 - do / de), 4) if de > 1e-12 else None


def _cluster_bootstrap_diff(
    pairs_by_spk: dict[str, list[float]],
    b: int = 10000,
    seed: int = 20261228,
) -> tuple[float, float, float]:
    spks = sorted(pairs_by_spk.keys())
    if not spks:
        return 0.0, 0.0, 0.0
    obs = float(np.mean([x for s in spks for x in pairs_by_spk[s]]))
    if len(spks) < 2:
        return round(obs, 4), round(obs, 4), round(obs, 4)
    rng = np.random.default_rng(seed)
    spk_means = np.array([np.mean(pairs_by_spk[s]) for s in spks], dtype=np.float64)
    idx = rng.integers(0, len(spks), size=(b, len(spks)))
    boot = np.mean(spk_means[idx], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return round(obs, 4), round(float(lo), 4), round(float(hi), 4)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--answer-key", type=pathlib.Path, required=True)
    p.add_argument("--submissions", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    args = p.parse_args()

    key = json.loads(args.answer_key.read_text(encoding="utf-8"))
    clips_meta = key["clips"]
    trials_meta = key["trials"]
    catch_arm = key.get("catch_arm")

    rows: list[dict[str, Any]] = []
    listeners = set()
    for line in args.submissions.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sub = json.loads(line)
        lid = sub["listener_id"]
        listeners.add(lid)
        for tr in sub["responses"]:
            tid = tr["trial_id"]
            t_kind = trials_meta.get(tid, {}).get("kind", "main")
            for cl in tr["clips"]:
                cid = cl["clip_id"]
                cm = clips_meta.get(cid)
                if cm is None:
                    continue
                rows.append({
                    "listener_id": lid,
                    "trial_id": tid,
                    "kind": t_kind,
                    "item_id": cm["item_id"],
                    "speaker_id": cm["speaker_id"],
                    "arm": cm["arm"],
                    "whisper_adherence": float(cl["whisper_adherence"]),
                    "speaker_identity": float(cl["speaker_identity"]),
                    "naturalness": float(cl["naturalness"]),
                })

    if not rows:
        raise RuntimeError("No valid clip ratings matched answer_key!")

    # Separate catch vs main
    main_rows = [r for r in rows if r["kind"] == "main"]
    catch_rows = [r for r in rows if r["kind"] == "catch"]

    # Arm summary (main trials)
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in main_rows:
        by_arm[r["arm"]].append(r)

    arm_summary: dict[str, Any] = {}
    for arm, rs in sorted(by_arm.items()):
        arm_summary[arm] = {
            "n_ratings": len(rs),
            **{ax: round(float(np.mean([x[ax] for x in rs])), 4) for ax in AXES},
            **{f"{ax}_sd": round(float(np.std([x[ax] for x in rs], ddof=1)), 4) if len(rs) > 1 else 0.0 for ax in AXES},
        }

    # Catch check
    catch_summary: dict[str, Any] = {}
    if catch_rows:
        c_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in catch_rows:
            c_by_arm[r["arm"]].append(r)
        for arm, rs in sorted(c_by_arm.items()):
            catch_summary[arm] = {
                "n_ratings": len(rs),
                **{ax: round(float(np.mean([x[ax] for x in rs])), 4) for ax in AXES},
            }

    # Inter-rater reliability across clip_ids
    alphas: dict[str, float | None] = {}
    for ax in AXES:
        units: dict[str, list[float]] = defaultdict(list)
        for r in main_rows:
            units[f"{r['item_id']}::{r['arm']}"].append(r[ax])
        alphas[ax] = _krippendorff_alpha_ordinal(units)

    # Paired comparisons vs tag_only (if present) using item-averaged diffs clustered by speaker
    comparisons: dict[str, Any] = {}
    item_arm_means: dict[tuple[str, str], dict[str, float]] = {}
    grouped_ia: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    item_spk: dict[str, str] = {}
    for r in main_rows:
        grouped_ia[(r["item_id"], r["arm"])].append(r)
        item_spk[r["item_id"]] = r["speaker_id"]
    for k_ia, rs in grouped_ia.items():
        item_arm_means[k_ia] = {ax: float(np.mean([x[ax] for x in rs])) for ax in AXES}

    arms_present = sorted(by_arm.keys())
    baseline = "tag_only" if "tag_only" in arms_present else arms_present[0]
    for arm in arms_present:
        if arm == baseline:
            continue
        comp_entry: dict[str, Any] = {}
        for ax in AXES:
            diffs_by_spk: dict[str, list[float]] = defaultdict(list)
            all_diffs: list[float] = []
            for iid, spk in sorted(item_spk.items()):
                if (iid, arm) in item_arm_means and (iid, baseline) in item_arm_means:
                    d = item_arm_means[(iid, arm)][ax] - item_arm_means[(iid, baseline)][ax]
                    diffs_by_spk[spk].append(d)
                    all_diffs.append(d)
            mean_d, lo, hi = _cluster_bootstrap_diff(diffs_by_spk)
            pval = None
            if len(all_diffs) >= 5 and any(abs(x) > 1e-9 for x in all_diffs):
                pval = round(float(wilcoxon(all_diffs).pvalue), 6)
            comp_entry[ax] = {"mean_diff": mean_d, "ci95": [lo, hi], "wilcoxon_p": pval, "n_items": len(all_diffs)}
        comparisons[f"{arm}_vs_{baseline}"] = comp_entry

    report = {
        "schema": "voiceai.blind_whisper_study_analysis/1",
        "n_listeners": len(listeners),
        "n_main_ratings": len(main_rows),
        "n_catch_ratings": len(catch_rows),
        "catch_arm": catch_arm,
        "krippendorff_alpha_interval": alphas,
        "arm_summary": arm_summary,
        "catch_summary": catch_summary,
        "paired_vs_baseline": {"baseline": baseline, "comparisons": comparisons},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[analyze_study] DONE: {len(listeners)} listeners, {len(main_rows)} main ratings -> {args.out}")


if __name__ == "__main__":
    main()
