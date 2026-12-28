"""Analyze centrally collected blinded whisper listening study submissions.

Reads `responses/submissions.jsonl` + server-side `answer_key.json`:
  - Preserves pseudonymized `listener_id` throughout all variance estimates.
  - Per-listener catch-trial QC (`catch_whisper_mean > 3.0` flagged for pre-defined exclusion).
  - Per-arm means/SDs across Whisper Adherence, Speaker Identity, and Naturalness (1-5).
  - Interval-approx Krippendorff's alpha (inter-rater reliability) per axis.
  - **Two-way listener x speaker cluster bootstrap** (B=10,000, seed=20261228): draws
    `n_listeners` listeners with replacement AND `n_speakers` speakers with replacement,
    weighting paired trial diffs by `w_listener * w_speaker` so repeated listener and
    speaker variance are both accounted for.
  - Explicitly labels predefined primary comparisons (`student_L7_d075` vs `upstream_L9_d180`
    and each steered arm vs `tag_only`).

Usage:
    uv run python benchmarks/blind_whisper_study/analyze_study.py \
        --answer-key data/voice_lab/blind_whisper_study_pack/answer_key.json \
        --submissions data/voice_lab/blind_whisper_study_responses/submissions.jsonl \
        --out benchmarks/results/blind_whisper_study_analysis.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
from collections import defaultdict
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

AXES = ("whisper_adherence", "speaker_identity", "naturalness")


def _pseudo_id(lid: str) -> str:
    return "P_" + hashlib.sha256(lid.encode("utf-8")).hexdigest()[:8]


def _krippendorff_alpha_interval(units: dict[str, list[float]]) -> float | None:
    valid = [v for v in units.values() if len(v) >= 2]
    if len(valid) < 2:
        return None
    n_tot = sum(len(v) for v in valid)
    all_vals = np.array([x for v in valid for x in v], dtype=np.float64)
    if np.var(all_vals) < 1e-12:
        return 1.0
    do_num = 0.0
    for v in valid:
        arr = np.asarray(v, dtype=np.float64)
        diff_sq = (arr[:, None] - arr[None, :]) ** 2
        do_num += float(np.sum(diff_sq)) / float(arr.size - 1)
    do = do_num / float(n_tot)
    de = 2.0 * float(np.var(all_vals, ddof=1))
    return round(float(1.0 - do / de), 4) if de > 1e-12 else None


def _two_way_cluster_bootstrap(
    obs_list: list[tuple[int, int, float]],
    n_listeners: int,
    n_speakers: int,
    b: int = 10000,
    seed: int = 20261228,
) -> dict[str, Any]:
    """Two-way (listener x speaker) cluster bootstrap over (l_idx, s_idx, paired_diff)."""
    if not obs_list:
        return {"mean_diff": None, "ci95": [None, None], "n_pairs": 0}
    vals = np.array([x[2] for x in obs_list], dtype=np.float64)
    mean_d = float(np.mean(vals))
    if n_listeners < 2 or n_speakers < 2:
        return {"mean_diff": round(mean_d, 4), "ci95": [round(mean_d, 4), round(mean_d, 4)], "n_pairs": int(vals.size)}

    # Build dense (L, S) sum and count matrices for ultra-fast vectorized resampling
    sum_mat = np.zeros((n_listeners, n_speakers), dtype=np.float64)
    cnt_mat = np.zeros((n_listeners, n_speakers), dtype=np.float64)
    for li, si, d in obs_list:
        sum_mat[li, si] += d
        cnt_mat[li, si] += 1.0

    rng = np.random.default_rng(seed)
    boot = np.empty(b, dtype=np.float64)
    # Chunked to stay light on memory
    chunk = 1000
    for st in range(0, b, chunk):
        m = min(chunk, b - st)
        l_idx = rng.integers(0, n_listeners, size=(m, n_listeners))
        s_idx = rng.integers(0, n_speakers, size=(m, n_speakers))
        lw = np.zeros((m, n_listeners), dtype=np.float64)
        sw = np.zeros((m, n_speakers), dtype=np.float64)
        rows = np.arange(m)[:, None]
        np.add.at(lw, (rows, l_idx), 1.0)
        np.add.at(sw, (rows, s_idx), 1.0)
        # num[k] = lw[k] @ sum_mat @ sw[k]^T
        num = np.einsum("kl,ls,ks->k", lw, sum_mat, sw)
        den = np.einsum("kl,ls,ks->k", lw, cnt_mat, sw)
        boot[st : st + m] = np.where(den > 0, num / den, mean_d)

    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean_diff": round(mean_d, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "n_pairs": int(vals.size)}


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
    listener_ids: set[str] = set()
    for line in args.submissions.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sub = json.loads(line)
        lid = _pseudo_id(sub["listener_id"])
        listener_ids.add(lid)
        for tr in sub["responses"]:
            tid = tr["trial_id"]
            t_kind = trials_meta.get(tid, {}).get("kind", "main")
            for cl in tr["clips"]:
                cm = clips_meta.get(cl["clip_id"])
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

    listeners = sorted(listener_ids)
    l_map = {l: i for i, l in enumerate(listeners)}
    speakers = sorted({r["speaker_id"] for r in rows})
    s_map = {s: i for i, s in enumerate(speakers)}

    main_rows = [r for r in rows if r["kind"] == "main"]
    catch_rows = [r for r in rows if r["kind"] == "catch"]

    # Per-listener QC (catch trials)
    listener_qc: dict[str, Any] = {}
    for l in listeners:
        c_vals = [r["whisper_adherence"] for r in catch_rows if r["listener_id"] == l and r["arm"] == catch_arm]
        n_tr = len({r["trial_id"] for r in rows if r["listener_id"] == l})
        c_mean = round(float(np.mean(c_vals)), 3) if c_vals else None
        listener_qc[l] = {
            "n_trials": n_tr,
            "n_catch_obs": len(c_vals),
            "catch_whisper_mean": c_mean,
            "flagged_exclude": bool(c_mean is not None and c_mean > 3.0),
        }

    # Arm summary (main trials)
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in main_rows:
        by_arm[r["arm"]].append(r)
    arm_summary = {
        arm: {
            "n_ratings": len(rs),
            **{ax: round(float(np.mean([x[ax] for x in rs])), 4) for ax in AXES},
            **{f"{ax}_sd": round(float(np.std([x[ax] for x in rs], ddof=1)), 4) if len(rs) > 1 else 0.0 for ax in AXES},
        }
        for arm, rs in sorted(by_arm.items())
    }

    # Inter-rater reliability
    alphas = {}
    for ax in AXES:
        units: dict[str, list[float]] = defaultdict(list)
        for r in main_rows:
            units[f"{r['item_id']}::{r['arm']}"].append(r[ax])
        alphas[ax] = _krippendorff_alpha_interval(units)

    # Index by (listener, trial, arm) for exact within-listener paired comparisons
    by_lta: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in main_rows:
        by_lta[(r["listener_id"], r["trial_id"], r["arm"])] = r

    arms_present = sorted(by_arm.keys())
    baseline = "tag_only" if "tag_only" in arms_present else arms_present[0]
    pairs_to_test: list[tuple[str, str, str]] = []
    for arm in arms_present:
        if arm != baseline:
            pairs_to_test.append((arm, baseline, "primary_vs_tag_only"))
    if "student_L7_d075" in arms_present and "upstream_L9_d180" in arms_present:
        pairs_to_test.append(("student_L7_d075", "upstream_L9_d180", "primary_l7_vs_upstream"))

    comparisons: dict[str, Any] = {}
    trial_ids = sorted({r["trial_id"] for r in main_rows})
    for a1, a2, role in pairs_to_test:
        comp: dict[str, Any] = {"role": role}
        for ax in AXES:
            obs: list[tuple[int, int, float]] = []
            item_diffs: dict[str, list[float]] = defaultdict(list)
            for l in listeners:
                for tid in trial_ids:
                    r1 = by_lta.get((l, tid, a1))
                    r2 = by_lta.get((l, tid, a2))
                    if r1 is not None and r2 is not None:
                        d = r1[ax] - r2[ax]
                        obs.append((l_map[l], s_map[r1["speaker_id"]], d))
                        item_diffs[r1["item_id"]].append(d)
            tw = _two_way_cluster_bootstrap(obs, len(listeners), len(speakers))
            # Secondary item-averaged Wilcoxon check
            item_means = [float(np.mean(vs)) for vs in item_diffs.values()]
            wp = round(float(wilcoxon(item_means).pvalue), 6) if (len(item_means) >= 5 and any(abs(x) > 1e-9 for x in item_means)) else None
            comp[ax] = {**tw, "item_mean_wilcoxon_p": wp, "n_items": len(item_means)}
        comparisons[f"{a1}_minus_{a2}"] = comp

    report = {
        "schema": "voiceai.blind_whisper_study_analysis/2",
        "n_listeners": len(listeners),
        "n_speakers": len(speakers),
        "n_main_ratings": len(main_rows),
        "n_catch_ratings": len(catch_rows),
        "bootstrap": {"method": "two_way_listener_x_speaker", "B": 10000, "seed": 20261228},
        "krippendorff_alpha_interval": alphas,
        "listener_qc": listener_qc,
        "arm_summary": arm_summary,
        "paired_two_way": comparisons,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[analyze_study] DONE: {len(listeners)} listeners, {len(speakers)} speakers, {len(main_rows)} main ratings -> {args.out}")


if __name__ == "__main__":
    main()
