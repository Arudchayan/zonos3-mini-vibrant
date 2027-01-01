"""Replay paired V1.5 contrasts from numeric data. Deltas always second minus first."""

import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "benchmarks/results"
SEED = 20270101
DRAWS = 10000
METRICS = ["wespk_sim", "utmosv2", "utmos22", "audiobox_ce", "audiobox_pq"]


def weights(n, rng):
    return rng.multinomial(n, np.full(n, 1 / n), size=DRAWS).astype(float)


def interval(values):
    return np.nanpercentile(values, [2.5, 97.5]).tolist()


def cross(result):
    cells = {k: np.asarray(v) for k, v in result["cells"].items()}
    base = cells["raw_raw"]
    assert base.shape == (674, 4) and len(set(base[:, 0])) == 674
    assert all(
        np.array_equal(x[:, :2], base[:, :2]) and np.isfinite(x).all()
        for x in cells.values()
    )
    w = base[:, 1]
    assert np.all(w > 0)
    boot = weights(len(w), np.random.default_rng(SEED)) * w
    out = dict(sources=len(w), tokens=int(w.sum()))
    for i, key in [(2, "uniform"), (3, "training_weights")]:
        report = {}
        for rep in ["raw", "reencoded"]:
            values = np.stack(
                [cells[model + "_" + rep][:, i] for model in ["raw", "reencoded"]],
                axis=-1,
            )
            raw, rec = np.average(values, axis=0, weights=w)
            diffs = values[:, 1] - values[:, 0]
            report[rep] = dict(
                raw=raw,
                reencoded=rec,
                delta=rec - raw,
                ci=interval(boot @ diffs / boot.sum(axis=1)),
            )
        out[key] = report
    assert abs(out["training_weights"]["raw"]["raw"] - 4.1547) < 1e-4
    assert abs(out["training_weights"]["reencoded"]["reencoded"] - 4.5147) < 1e-4
    return out


def paired(data, arms, ids):
    records = {(r["arm"], r["item_id"]): r for r in data["scores"]}
    assert len(records) == len(data["scores"]) == 2 * len(ids)
    rows = [[records[k, i] for k in arms] for i in ids]
    assert all(a["words"] == b["words"] > 0 for a, b in rows)
    return rows


def ratios(x, y):
    return np.divide(x, y, where=y > 0, out=np.full_like(x, np.nan, dtype=float))


def summarize(rows, design, selections):
    out = {}

    def get(key):
        return np.array([[r[key] for r in pair] for pair in rows], dtype=float)

    words, edits = get("words"), get("edits")
    assert np.isfinite(edits).all()
    empty = np.array([[r["wer"] is None for r in pair] for pair in rows])
    assert np.all(edits[empty] == words[empty])
    both = ~empty.any(axis=1)
    out["items"] = len(rows)
    out["words"] = words.sum(axis=0).tolist()
    out["edits"] = edits.sum(axis=0).tolist()
    out["unscored"] = empty.sum(axis=0).tolist()

    def contrast(x, denom, mask):
        numerator = np.where(mask[:, None], x, 0.0)
        denominator = denom * mask[:, None]

        def calc(w):
            estimates = ratios(w @ numerator, w @ denominator)
            return estimates[..., 1] - estimates[..., 0]

        means = ratios(numerator.sum(axis=0), denominator.sum(axis=0))
        res = dict(n=int(mask.sum()), means=means.tolist(), delta=means[1] - means[0])
        for name, w in design.items():
            vals = calc(w)
            res[name] = (
                interval(vals)
                if name != "leave_one_out"
                else [float(np.nanmin(vals)), float(np.nanmax(vals))]
            )
        res["breakdown"] = {
            k: dict(delta=float(calc(v)), n=int(v @ mask))
            for k, v in selections.items()
        }
        return res

    ones = np.ones_like(words)
    all_items = np.ones(len(rows), dtype=bool)
    out["wer"] = contrast(edits, words, all_items)
    out["wer_complete"] = contrast(edits, words, both)
    out["utterance_wer"] = contrast(edits / words, ones, all_items)
    if "failed" in rows[0][0]:
        out["failure_rate"] = contrast(get("failed"), ones, all_items)
    for key in METRICS:
        x = get(key)
        valid = np.isfinite(x)
        mask = valid.all(axis=1)
        report = contrast(x, ones, mask)
        report["missing"] = (~valid).sum(axis=0).tolist()
        if not mask.all():
            low, high = (
                (-1.0, 1.0) if key == "wespk_sim" else (np.nanmin(x), np.nanmax(x))
            )
            report["sensitivity"] = [
                float(np.diff(np.where(valid, x, pair).mean(axis=0))[0])
                for pair in ([high, low], [low, high])
            ]
        out[key] = report
    return out


def teacher(data):
    rows = paired(data, ["cfg135", "cfg10"], [str(i) for i in range(200)])
    assert all(a["seed"] == b["seed"] == SEED + i for i, (a, b) in enumerate(rows))
    assert sum(r[0]["words"] for r in rows) == 2190
    return summarize(rows, {"paired_ci": weights(200, np.random.default_rng(SEED))}, {})


def matched(data):
    with (HERE / "v15_matched_pairs.csv").open() as fp:
        manifest = list(csv.DictReader(fp))
    rows = paired(data, ["stock", "v15"], [r["pair_id"] for r in manifest])
    assert len(rows) == 400 and len({r["pair_id"] for r in manifest}) == 400
    assert all(a["request"] == b["request"] for a, b in rows)
    assert len({a["request"] for a, b in rows}) == 400
    rng = np.random.default_rng(SEED)
    speakers = sorted({r["reference_id"] for r in manifest})
    si = np.array([speakers.index(r["reference_id"]) for r in manifest])
    pi = np.array([int(r["prompt"][1:]) - 1 for r in manifest])
    seed = np.array([int(r["pair_id"].split("_")[-1]) for r in manifest])
    assert len(speakers) == 20 and len(set(zip(si, pi, seed))) == 400
    assert all(
        m["category"] == (["neutral"] * 6 + ["short"] * 2 + ["tagged"] * 2)[p]
        for m, p in zip(manifest, pi)
    )
    sw = weights(20, rng)[:, si]
    pw = np.concatenate([weights(n, rng) for n in [6, 2, 2]], axis=1)[:, pi]
    design = dict(
        crossed_ci=sw * pw,
        speaker_ci=sw,
        leave_one_out=(np.arange(20)[:, None] != si).astype(float),
    )
    selections = {
        c: np.array([r["category"] == c for r in manifest], dtype=float)
        for c in ["neutral", "short", "tagged"]
    }
    selections.update({f"replicate_{i}": (seed == i).astype(float) for i in [0, 1]})
    failures = {}
    for j, k in enumerate(["stock", "v15"]):
        arm = [pair[j] for pair in rows]
        for m, r in zip(manifest, arm):
            r["cue"] = m["category"] == "tagged" and r["leakage"]
            r["failed"] = any(
                r[q] for q in ["error", "missing", "silent", "cap", "timeout", "cue"]
            )
        failures[k] = {
            q: sum(bool(r[q]) for r in arm)
            for q in ["error", "missing", "silent", "cap", "timeout", "cue", "failed"]
        }
    return dict(counts=failures, **summarize(rows, design, selections))


if __name__ == "__main__":
    for kind in sys.argv[1:] or ["cross", "teacher", "matched"]:
        name = "v15_" + kind
        f = DATA / (name + ("" if kind == "cross" else "_scores") + ".json")
        result = {"cross": cross, "teacher": teacher, "matched": matched}[kind](
            json.loads(f.read_text())
        )
        (DATA / (name + "_summary.json")).write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
        )
        for k, v in result.items():
            print(
                k,
                {a: b for a, b in v.items() if a != "breakdown"}
                if isinstance(v, dict)
                else v,
            )
