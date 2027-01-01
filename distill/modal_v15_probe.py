"""Read-only inventory of the V1.5 comparison inputs."""

import csv
import json
from pathlib import Path
import modal

app = modal.App("v15-artifact-check")
vol = modal.Volume.from_name("zonos3-distill-vol")
image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.9.1", index_url="https://download.pytorch.org/whl/cpu"
)


@app.function(
    image=image,
    volumes={"/vol": vol},
    cpu=(2, 2),
    memory=(8192, 8192),
    retries=0,
    max_containers=1,
    timeout=150,
    scaledown_window=2,
)
def probe(refs):
    import torch
    import re

    root = Path("/vol")

    def load(name):
        return torch.load(
            root / "processed" / name, map_location="cpu", weights_only=True
        )["examples"]

    real = load("v15_real_human_ccby.pt")
    speakers = set(str(r["speaker"]) for r in real)
    overlap = [r for r in refs if any(r in re.findall(r"\d+", s) for s in speakers)]
    print("Training speaker examples", sorted(speakers)[:3], sorted(speakers)[-3:])
    a = load("stage1_pilot_v1.pt")
    b = load("stage1_pilot_v1_reencoded.pt")
    print(a[0].keys())
    assert len(a) == len(b) == 8422
    assert all(
        x["source"] == y["source"] and x["codes"].shape == y["codes"].shape
        for x, y in zip(a, b)
    )
    dirs = [
        root / "checkpoints" / ("pilot_" + k + "_muon_v1") / "checkpoint"
        for k in ("full", "reencoded")
    ]
    arg, other = [json.loads((d / "training_args.json").read_text()) for d in dirs]
    print("args", arg, "diff", {k: v for k, v in other.items() if arg.get(k) != v})
    print("base", [p.name for p in (root / "zonos3_mini/lm/zonos3_mini").iterdir()])
    print(
        "weights",
        [(x.name, x.stat().st_size) for x in (root / "weights/ZONOS3-Small").iterdir()][
            :20
        ],
    )
    return dict(
        real_rows=len(real),
        speakers=len(speakers),
        ref_count=len(refs),
        overlap=overlap,
        unique_pilot_sources=len({x["source"] for x in a}),
        checkpoint_bytes=[(d / "model.pth").stat().st_size for d in dirs],
    )


@app.local_entrypoint()
def main():
    with open("repro/v15_matched_pairs.csv") as f:
        refs = sorted({x["reference_id"].split("_")[1] for x in csv.DictReader(f)})
    print(json.dumps(probe.remote(refs)))
