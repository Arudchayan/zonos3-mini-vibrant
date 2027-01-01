import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "experiments", Path(__file__).parents[1] / "repro/v15_experiments.py"
)
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)


def test_paired_keys():
    data = {"scores": [dict(arm=a, item_id="0", words=2) for a in ("x", "y")]}
    assert len(exp.paired(data, ["x", "y"], ["0"])) == 1
    with pytest.raises(AssertionError):
        exp.paired({"scores": data["scores"] * 2}, ["x", "y"], ["0"])


def test_missing_waveform_and_ratio():
    base = dict(words=2, edits=0, wer=0.0, **{k: 0.5 for k in exp.METRICS})
    missing = dict(words=2, edits=2, wer=None, **{k: None for k in exp.METRICS})
    long = dict(base, words=8)
    rows = [[base, missing], [long, dict(long, edits=1, wer=0.125)]]
    out = exp.summarize(rows, {"ci": np.ones((4, 2))}, {})
    assert out["wer"]["delta"] == 0.3
    assert out["utterance_wer"]["delta"] == 0.5625
    assert out["wer_complete"]["delta"] == 0.125
    assert out["wespk_sim"]["n"] == 1
    assert out["wespk_sim"]["sensitivity"] == [-0.75, 0.25]
    bad = copy.deepcopy(rows)
    bad[0][1]["edits"] = 0
    with pytest.raises(AssertionError):
        exp.summarize(bad, {}, {})


def test_cross_targets(monkeypatch):
    monkeypatch.setattr(exp, "DRAWS", 100)
    data = json.loads((exp.DATA / "v15_cross.json").read_text())
    out = exp.cross(data)
    assert out["tokens"] == 542650
    assert out["uniform"]["raw"]["ci"][0] > 0
    assert out["uniform"]["reencoded"]["ci"][1] < 0
    data["cells"]["raw_reencoded"][0][1] += 1
    with pytest.raises(AssertionError):
        exp.cross(data)


def test_matched_design_and_cue(monkeypatch):
    import csv

    monkeypatch.setattr(exp, "DRAWS", 100)
    with (exp.HERE / "v15_matched_pairs.csv").open() as f:
        prompts = list(csv.DictReader(f))
    data = {"scores": []}
    for i, r in enumerate(prompts):
        for arm in ["stock", "v15"]:
            item = dict(
                item_id=r["pair_id"],
                request=str(i),
                arm=arm,
                edits=int(arm == "v15"),
                words=10,
                wer=0.1 if arm == "v15" else 0.0,
                leakage=arm == "v15",
                error=False,
                missing=False,
                silent=False,
                cap=False,
                timeout=False,
                **{k: 0.5 for k in exp.METRICS},
            )
            data["scores"].append(item)
    report = exp.matched(data)
    assert report["counts"]["v15"]["cue"] == 80
    assert report["counts"]["stock"]["failed"] == 0
    assert report["failure_rate"]["crossed_ci"] == [0.2, 0.2]
    assert report["wer"]["crossed_ci"] == [0.1, 0.1]
    assert report["wer"]["breakdown"]["neutral"]["n"] == 240
    data["scores"][0]["request"] = "different"
    with pytest.raises(AssertionError):
        exp.matched(data)
