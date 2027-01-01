"""Check V1.5 tables from numeric records, without private models or audio."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

RESULTS = Path(__file__).resolve().parents[1] / "benchmarks/results"


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_text(encoding="utf-8"))


def check(actual, expected):
    if actual != expected:
        raise ValueError(f"Expected {expected}, found {actual}")


def main():
    control = read("stage1_reencoded_control")
    raw = read("stage1_pilot_v1_train_pilot_full_muon_v1")
    rec = control["train"]
    check(control["agreement"]["examples_replaced"], 8422)
    check(round(100 * (1 - control["agreement"]["overall_token_agreement"]), 2), 75.41)
    for run in (rec, raw):
        check(run["best_val"]["step"], 500)
    gaps = [rec["step0_val_loss"] - raw["step0_val_loss"],
            rec["best_val"]["val"] - raw["best_val"]["val"]]
    check([round(x, 4) for x in gaps], [0.0874, 0.36])
    print("Codec disagreement 75.41%, own-target gaps", gaps)
    pack = read("v15_pack_report")
    check(pack["base_examples"] + pack["expressive_upsampled_added"] +
          pack["whisper_upsampled_added"], pack["final_examples"])
    train = read("v15_train_summary")
    check(pack["final_examples"], train["synth_examples"])
    check(round(100 * train["real_examples"] / (train["real_examples"] + train["synth_examples"]), 1), 12.0)
    print("Synthetic base, packed, real", pack["base_examples"], pack["final_examples"], train["real_examples"])

    inputs = read("v15_audit_inputs")
    gate = read("v15_wave3_gate")["eval_v1_runs"]
    check(sorted(inputs["timing"]), ["1", "2", "3"])
    for seed, times in inputs["timing"].items():
        check(len(times), 120)
        check(times.keys(), inputs["timing"]["1"].keys())
        check(gate["v15_steer_s" + seed]["overall_passed"], False)
        print("Seed", seed, "TTFA ms and RTF p50/p95", np.percentile(list(times.values()), [50, 95], axis=0))

    records = inputs["seed"]
    check(sorted(records), [f"seed_{i:03d}" for i in range(200)])
    total = sum(r["words"] for r in records.values())
    check(total, 2190)
    baseline = read("v15_wave35_sota_61b_eval")["sota_public"]["seed_tts_en"]
    report = read("seed_tts_teacher_cfg10_ablation")
    metrics = ["wespk", "utmos22", "utmosv2", "audiobox_ce", "audiobox_pq"]
    draws = np.random.default_rng(20261228).integers(0, 200, (10000, 200))
    for arm, key in (("cfg10", "teacher_61b_cfg10"), ("teacher_61b", "teacher_61b_cfg135"),
                     ("stock", "stock"), ("v15_mix", "v15_mix")):
        errors = sum(r[arm] for r in records.values())
        check(round(errors / total, 4), report["summary"][key]["wer_whisper_turbo"])
        print(arm, errors, "/", total)
        if arm == "cfg10":
            for m in metrics:
                check(round(float(np.mean([r[m] for r in records.values()])), 4), report["summary"][key][m+"_mean"])
            continue
        clips = baseline[arm]["clips_by_id"]
        check(sorted(k[:8] for k in clips), sorted(records))
        for m in metrics + ["wer_item_mean"]:
            diffs = []
            for k in sorted(clips):
                r = records[k[:8]]
                diffs.append(r["cfg10"]/r["words"] - r[arm]/r["words"] if m == "wer_item_mean"
                             else r[m] - clips[k][m])
            values = np.asarray(diffs)
            ci = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
            entry = report["paired"]["cfg10_minus_" + key][m]
            check(len(values), entry["n"])
            check(round(float(values.mean()), 4), entry["mean_diff"])
            check([round(float(x), 4) for x in ci], entry["ci95"])
            check(round(float(wilcoxon(values).pvalue), 8), entry["wilcoxon_p"])
            if m == "wer_item_mean":
                print(key, entry)
    print("All 18 paired CFG comparisons match the archived report.")


if __name__ == "__main__":
    main()
