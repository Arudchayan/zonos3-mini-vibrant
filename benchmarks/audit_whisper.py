"""Replay V1.5 whisper contrasts. Optional --audio-root points to the original workspace."""
import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks/results"
ARMS = ("student_L9_d100", "tag_only", "plain_plus_student_L9_d100", "plain_neutral")


def normalized(path):
    import soundfile as sf
    from voicing_metrics import compute_voicing_metrics

    x, sr = sf.read(path)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError(path)
    peak = np.max(np.abs(x))
    if peak:
        x *= 10 ** (-3 / 20) / peak
    return compute_voicing_metrics(x, sr)["voiced_frac"]


def contrast(index, arms, weights, metric):
    groups = defaultdict(list)
    for item in sorted(index):
        rows = [index[item][a] for a in arms]
        vals = [r[metric] for r in rows]
        if None not in vals:
            groups[rows[0]["speaker_id"]].append(float(np.dot(weights, vals)))
    means = np.array([np.mean(groups[s]) for s in sorted(groups)])
    if len(means) != 8:
        raise ValueError("Incomplete speaker coverage")
    rng = np.random.default_rng(20261228)
    draws = means[rng.integers(0, 8, (10000, 8))].mean(axis=1)
    flat = [x for g in groups.values() for x in g]
    return dict(n=len(flat), speaker_mean=float(means.mean()), item_mean=float(np.mean(flat)),
                ci95=np.percentile(draws, [2.5, 97.5]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-root", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    data = json.loads((RESULTS / "whisper_steering_study_scores.json").read_text())
    rows, arms = data["rows"], data["arms"]
    index = defaultdict(dict)
    for r in rows:
        item, arm = r["item_id"], r["arm"]
        if arm in index[item] or r["empty"] or r.get("error"):
            raise ValueError((item, arm))
        index[item][arm] = r
        r["valid"] = r["voiced_frac"] if r["voicing"]["active_frames"] else None
    if len(index) != 48 or len(arms) != 17:
        raise ValueError("Unexpected design")
    for group in index.values():
        if group.keys() != arms.keys() or len({(r["speaker_id"], r["seed"], r["plain_text"])
                                               for r in group.values()}) != 1:
            raise ValueError("Unmatched arms")
    cache = RESULTS / "v15_peak_voicing.json"
    if args.audio_root:
        with ProcessPoolExecutor(max_workers=4) as pool:
            values = list(pool.map(normalized, [args.audio_root / r["wav"] for r in rows]))
        scores = {a: {} for a in arms}
        for r, v in zip(rows, values):
            scores[r["arm"]][r["item_id"]] = v
        cache.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    if cache.exists():
        scores = json.loads(cache.read_text())
        for r in rows:
            r["normalized_voicing"] = scores[r["arm"]][r["item_id"]]
    for a, info in arms.items():
        valid = [g[a]["valid"] for g in index.values() if g[a]["valid"] is not None]
        info["metrics"]["voiced_frac"] = float(np.mean(valid))
        print(a, len(valid), round(np.mean(valid), 6))
    for metric in ("voiced_frac", "valid", "wespk_sim", "hnr_db", "normalized_voicing"):
        if metric in rows[0]:
            print("interaction", metric, contrast(index, ARMS, (1,-1,-1,1), metric))
    for pair in [("student_L7_d075", "upstream_L9_d180"), ("upstream_L9_d145", "student_L9_d100")]:
        for metric in ("valid", "wespk_sim", "wer"):
            print(pair, metric, contrast(index, pair, (1,-1), metric))
    if args.plot:
        from analyze_whisper_steering_study import render_plot
        render_plot(arms, args.plot, None)


if __name__ == "__main__":
    main()
