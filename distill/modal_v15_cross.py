"""Evaluation only. Run with --full only after checking the smoke result."""

import json
from pathlib import Path
import modal

if modal.is_local():
    from modal_reencoded_control import base_image
else:
    base_image = modal.Image.debian_slim()

app = modal.App("v15-cross-entropy")
vol = modal.Volume.from_name("zonos3-distill-vol")


def evaluate(full):
    import hashlib
    import subprocess
    import sys
    import time
    from types import SimpleNamespace
    import torch

    start = time.monotonic()
    code = "/opt/ZONOS3_finetuning"
    rev = subprocess.check_output(
        ["git", "-C", code, "rev-parse", "HEAD"], text=True
    ).strip()
    assert rev == "95a7cf10ccf99411d9fee6f1524b41c5d1815243", rev
    sys.path.insert(0, code)
    import finetune as ft

    paths = [
        Path(f"/vol/checkpoints/pilot_{k}_muon_v1/checkpoint")
        for k in ("full", "reencoded")
    ]
    args = [json.loads((p / "training_args.json").read_text()) for p in paths]
    assert all(
        args[0][k] == v for k, v in args[1].items() if k not in ("output", "data")
    )
    a = SimpleNamespace(**args[0])
    assert (a.steps, a.split_seed, a.val_fraction, a.semantic_loss_weight) == (
        500,
        20261226,
        0.08,
        3.0,
    )
    params = ft.load_params(paths[0])
    assert params == ft.load_params(paths[1])
    config = ft.TokenConfig.from_params(params)
    policy = ft.DrawPolicy(
        **{
            k: vars(a)[k]
            for k in [
                "p_embedding",
                "p_reference",
                "embedding_other_clip",
                "condition_dropout",
                "reference_min_seconds",
                "reference_max_seconds",
            ]
        }
    )
    packs = [
        ft.EncodedDataset(x["data"], config=config, max_seq_len=a.max_seq_len)
        for x in args
    ]
    assert len(packs[0]) == len(packs[1]) == 8422
    train, val = ft.split_dataset(packs[0], a.val_fraction, a.split_seed)
    assert len(val) == 674
    ids = [e["source"] for e in packs[0].examples]
    assert len(set(ids)) == len(ids) and ids == [e["source"] for e in packs[1].examples]
    collators = [
        ft.PackingCollator(
            d, policy, a.max_seq_len, deterministic=True, seed=a.split_seed
        )
        for d in packs
    ]
    batches = []
    for i in range(0, len(val) if full else 8, 8):
        idx = val.indices[i : i + 8]
        x, y = [c(idx) for c in collators]
        assert x.keys() == y.keys()
        for k in x:
            if k == "target":
                assert torch.equal(x[k] == -100, y[k] == -100) and torch.equal(
                    x[k] == config.eoa_id, y[k] == config.eoa_id
                )
            elif k == "token_values":
                assert torch.equal(x[k][:, -1], y[k][:, -1])
            elif torch.is_tensor(x[k]):
                assert torch.equal(x[k], y[k]), k
            else:
                assert x[k] == y[k]
        batches.append((idx, x, y))
    print("Verified batches", len(batches), time.monotonic() - start, flush=True)
    torch.manual_seed(a.seed)
    results = dict(
        revision=rev,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        split_seed=a.split_seed,
        validation=len(val),
        train=len(train),
        hashes=[],
        cells={},
    )
    with torch.no_grad():
        for name, p in zip(["raw", "reencoded"], paths):
            weights = p / "model.pth"
            with weights.open("rb") as f:
                results["hashes"].append(hashlib.file_digest(f, "sha256").hexdigest())
            with torch.device("cpu"):
                model = ft.Zonos3LM(ft.release_model_args(params, a))
            state = torch.load(
                weights, map_location="cpu", weights_only=True, mmap=True
            )
            model.load_state_dict(state, strict=True, assign=True)
            model = model.to(device="cuda", dtype=torch.bfloat16).eval()
            model.set_quantile_balancing(False)
            for j, rep in enumerate(["raw", "reencoded"]):
                rows = []
                for idx, *pair in batches:
                    batch = ft.move_batch_to_device(pair[j], "cuda")
                    if "speaker_emb_values" in batch:
                        batch["speaker_emb_values"] = batch[
                            "speaker_emb_values"
                        ].bfloat16()
                    logits, loss, _ = model(**batch)
                    bounds = pair[j]["cu_seqlens"].tolist()
                    assert torch.isfinite(loss)
                    for n, left, r in zip(idx, bounds, bounds[1:]):
                        target = batch["target"][left:r]
                        count = (target != -100).sum(0)
                        assert count.min() == count.max() and count[0] > 0
                        ce = model.heterogeneous_audio_loss(logits[left:r], target)
                        model.args.semantic_codebook_loss_weight = 1.0
                        plain = model.heterogeneous_audio_loss(logits[left:r], target)
                        model.args.semantic_codebook_loss_weight = 3.0
                        rows.append([n, int(count.sum()), float(plain), float(ce)])
                    del logits
                print(
                    name,
                    rep,
                    len(rows),
                    sum(r[1] * r[3] for r in rows) / sum(r[1] for r in rows),
                    time.monotonic() - start,
                    flush=True,
                )
                results["cells"][name + "_" + rep] = rows
            del model, state
    assert len(set(results["hashes"])) == 2
    results["seconds"] = time.monotonic() - start
    return results


options = dict(
    image=base_image,
    gpu="A100-40GB",
    cpu=(4, 4),
    memory=(32768, 32768),
    volumes={"/vol": vol},
    max_containers=1,
    retries=0,
    scaledown_window=2,
)


@app.function(**options, timeout=120)
def smoke():
    return evaluate(False)


@app.function(**options, timeout=550)
def matrix():
    return evaluate(True)


@app.local_entrypoint()
def main(full: bool = False):
    result = (matrix if full else smoke).remote()
    file = Path("benchmarks/results") / (
        "v15_cross.json" if full else "v15_cross_smoke.json"
    )
    file.write_text(json.dumps(result, indent=1) + "\n")
    print(file, result["seconds"])
