"""Paired Seed-TTS teacher generation, fixed model, GPU and per-item seed."""

import hashlib
import io
import json
import tarfile
import time
from pathlib import Path

import modal

app = modal.App("v15-matched-teacher")
vol = modal.Volume.from_name("zonos3-distill-vol")
if modal.is_local():
    from modal_seed_teacher_cfg10 import h100_image
else:
    h100_image = modal.Image.debian_slim()


@app.function(
    image=h100_image,
    volumes={"/vol": vol},
    gpu="H100",
    cpu=(6, 6),
    memory=(65536, 65536),
    retries=0,
    timeout=850,
    max_containers=1,
    scaledown_window=2,
)
def paired():
    from concurrent.futures import ThreadPoolExecutor
    from importlib.metadata import distribution
    import inspect
    import numpy as np
    import soundfile as sf
    import torch
    from zonos3.engine import Audio, Done, Engine

    start = time.monotonic()
    assert "sampling" in inspect.signature(Engine.speak).parameters
    code = json.loads(distribution("zonos3").read_text("direct_url.json"))["vcs_info"][
        "commit_id"
    ]
    work = Path("/tmp/guidance")
    work.mkdir()
    src = Path("/vol/eval_v1_bundle/seed_cfg10_inputs.tar")
    with tarfile.open(src) as tf:
        tf.extractall(work, filter="data")
    prompts = json.loads((work / "prompts.json").read_text())
    refs = json.loads((work / "refs_manifest.json").read_text())
    assert len({p["id"] for p in prompts}) == len(prompts) == 200
    model = Path("/vol/weights/ZONOS3-Small/zonos3")
    info = dict(
        code=code,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        config=hashlib.sha256((model / "config.json").read_bytes()).hexdigest(),
        inputs=hashlib.sha256(src.read_bytes()).hexdigest(),
    )
    print(info, flush=True)
    engine = Engine.load(
        str(model), devices=(0,), precision="q8", max_streams=16, warmup=True
    )
    voices = {}
    for rk, item in sorted(refs.items()):
        w, sr = sf.read(work / item["tar_path"], dtype="float32", always_2d=True)
        v = engine.voice(
            torch.from_numpy(w.mean(1)), sr, transcript=item["transcript"] or None
        )
        engine.register_voice(rk, v)
        voices[rk] = v
    print("Model and voices ready", time.monotonic() - start, flush=True)

    def generate(pair):
        i, cfg = pair
        row = prompts[i]
        rk = row["ref_key"]
        seed = 20270101 + i
        arm = "cfg10" if cfg == 1.0 else "cfg135"
        out = f"{arm}_{i:03d}.wav"
        result = dict(
            key=f"{arm}::{i}",
            item_id=str(i),
            arm=arm,
            speaker_id=rk,
            seed=seed,
            plain_text=row["plain_text"],
            wav_tar=out,
            ref_tar=refs[rk]["tar_path"],
        )
        chunks = []
        for ev in engine.speak(
            row["text"],
            voices=[voices[rk]],
            instructions=None,
            pauses=True,
            language="en",
            reference_cfg=cfg,
            sampling={"seed": seed},
        ):
            if isinstance(ev, Audio):
                chunks.append(ev.pcm.detach().cpu().float().numpy().reshape(-1))
            elif isinstance(ev, Done):
                result["finish"] = str(ev.finish_reason)
        w = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        assert np.isfinite(w).all()
        sf.write(work / out, np.clip(w, -1, 1), 44100, subtype="PCM_16")
        result.update(
            samples=len(w), sha256=hashlib.sha256((work / out).read_bytes()).hexdigest()
        )
        return result

    jobs = [
        (i, cfg) for i in range(200) for cfg in ([1.0, 1.35] if i % 2 else [1.35, 1.0])
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        entries = []
        for e in pool.map(generate, jobs):
            entries.append(e)
            if len(entries) % 50 == 0:
                print(len(entries), time.monotonic() - start, flush=True)
    info["seconds"] = time.monotonic() - start
    (work / "manifest.json").write_text(json.dumps(dict(entries=entries, info=info)))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for rel in sorted(
            {"manifest.json"} | {e[k] for e in entries for k in ["wav_tar", "ref_tar"]}
        ):
            t.add(work / rel, arcname=rel)
    return buf.getvalue()


@app.local_entrypoint()
def main(out: str):
    dest = Path(out)
    assert not dest.exists()
    dest.write_bytes(paired.remote())
    print(dest, dest.stat().st_size)
