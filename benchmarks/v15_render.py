"""Render the frozen paired study. Requires the historical VoiceAI runtime and references."""

import csv
import hashlib
import json
import sys
import time
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

root, out = map(Path, sys.argv[1:3])
sys.path[:0] = [str(root / "benchmarks"), str(root / "src")]
from bench_eval_v1 import (  # noqa: E402
    Zonos3LeanAdapter,
    _build_compressor,
    _LEAN_EXE,
    DEFAULT_BENCH_MODELS,
)
from eval_v1_metrics import MectVerifier  # noqa: E402
from score_v1_suite import _emb_to_npy_b64  # noqa: E402


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


models = DEFAULT_BENCH_MODELS / "zonos3-mini"
arms = {
    "stock": models / "gguf/backbone-ptq.gguf",
    "v15": models / "distill/v15-q4_0-exp-q8_0-mix.gguf",
}
out.mkdir(parents=True, exist_ok=True)
with (Path(__file__).parents[1] / "repro/v15_matched_pairs.csv").open() as f:
    rows = list(csv.DictReader(f))
assert len({r["pair_id"] for r in rows}) == len(rows) == 400
mect = MectVerifier()
hashes = {
    p.name: sha(p)
    for p in [
        *arms.values(),
        _LEAN_EXE,
        models / "gguf_jarvis/zac-keep2-q5_k.gguf",
        mect.cli_path,
        mect.gguf_path,
    ]
}
print(hashes, flush=True)
assert (
    hashes[_LEAN_EXE.name]
    == "c34a0fb6ec7bc7b8d930fbd25d94db048086b4db6527dba84d07cea990a3f8cb"
)
assert [hashes[p.name] for p in arms.values()] == [
    "66fceb6d73a8c30bde80249e4112bb308380ab7f3384fa11c8e4048115e4ceec",
    "334e47df523239c0d859bb65cef6d64abfbf28caee4bcf85ce2e777ab93eb3bb",
]
emb = {}
(out / "refs").mkdir(exist_ok=True)
for r in rows:
    sid = r["reference_id"]
    ref = root / f"data/voice_lab/distill_runs/v1_eval/real_human_20/refs/{sid}.wav"
    if sid not in emb:
        assert sha(ref) == r["reference_sha256"]
        emb[sid] = _emb_to_npy_b64(mect.embed_file(ref))
        shutil.copyfile(ref, out / "refs" / ref.name)
base = dict(
    stream=True,
    format="pcm",
    language="en_us",
    speaker_mode="embedding",
    stream_decode="prefix",
    stream_codebooks=1,
    stream_codebooks_scope="first",
    decode_context=False,
    silence_prefill_frames=3,
    temperature=0.25,
    max_tokens=450,
    short_text="off",
    text_normalization=False,
    start_immediately=False,
)
metadata = dict(
    hashes=hashes, embeddings={k: digest(v) for k, v in emb.items()}, payload=base
)
meta = out / "settings.json"
if meta.exists():
    assert json.loads(meta.read_text()) == metadata
else:
    meta.write_text(json.dumps(metadata, indent=2))
log = out / "events.jsonl"
seen = {}
if log.exists():
    for line in log.read_text().splitlines():
        e = json.loads(line)
        seen[e["key"]] = e


def render(arm, items):
    pending = [r for r in items if arm + "::" + r["pair_id"] not in seen]
    if not pending:
        return
    side = out / (hashes[arms[arm].name] + ".experts.bin")
    adapter = Zonos3LeanAdapter(
        gpu_decoder=True,
        compressor="relaxed",
        temperature=0.25,
        silence_prefill_frames=3,
        use_steer=False,
        backbone_gguf=arms[arm],
        repack_file=side,
        text_mode="inline",
    )
    try:
        adapter.start()
        print("started", arm, len(pending), flush=True)
        for r in pending:
            sid, pid = r["reference_id"], r["pair_id"]
            key = arm + "::" + pid
            body = dict(
                base,
                text=r["text"],
                speaker_embedding_base64=emb[sid],
                speaker_embedding_name=sid + ".npy",
                seed=int(r["seed"]),
            )
            path = out / arm / (pid + ".wav")
            path.parent.mkdir(exist_ok=True)
            start = time.monotonic()
            error = None
            try:
                response = adapter._client.post("/v2/generate", json=body, timeout=90.0)
                if response.status_code != 200:
                    raise RuntimeError(str(response.status_code) + response.text[:250])
                raw = np.frombuffer(response.content, dtype="<f4").copy()
                assert np.isfinite(raw).all()
                comp = _build_compressor("relaxed", 44100)
                audio = (
                    np.concatenate(
                        [
                            comp.process(raw, flush=False),
                            comp.process(np.empty(0, dtype=np.float32), flush=True),
                        ]
                    )
                    if len(raw)
                    else raw
                )
            except Exception as ex:
                error = str(ex)[:300]
                raw = audio = np.empty(0)
            if len(audio):
                sf.write(path, audio, 44100, subtype="PCM_16")
            event = dict(
                key=key,
                item_id=pid,
                speaker_id=sid,
                arm=arm,
                request=digest(body),
                attempt=1,
                wav_tar=f"{arm}/{pid}.wav",
                ref_tar=f"refs/{sid}.wav",
                plain_text=r["asr_reference"],
                peak=float(np.max(np.abs(audio))) if len(audio) else 0.0,
                raw_samples=len(raw),
                samples=len(audio),
                sha256=sha(path) if len(audio) else None,
                error=error,
                ms=round(1000 * (time.monotonic() - start), 2),
            )
            with log.open("a") as f:
                print(json.dumps(event), file=f)
            seen[key] = event
            if len(seen) <= 6 or len(seen) % 25 == 0 or error:
                print(len(seen), key, len(raw), event["ms"], error, flush=True)
            if error and (len(seen) <= 6 or "400" in error):
                raise RuntimeError(error)
    finally:
        adapter.close()


smoke = [rows[i] for i in [0, 12, 16]]
for arm in arms:
    render(arm, smoke)
for r in smoke:
    pair = [seen[k + "::" + r["pair_id"]] for k in arms]
    assert pair[0]["request"] == pair[1]["request"] and all(
        e["peak"] >= 0.001 and not e["error"] for e in pair
    )
    assert pair[0]["sha256"] != pair[1]["sha256"]
if "--full" in sys.argv:
    for i in range(0, len(rows), 100):
        for arm in list(arms)[:: 1 if i % 200 == 0 else -1]:
            render(arm, rows[i : i + 100])
    assert len(seen) == 800
    for r in rows:
        assert len({seen[k + "::" + r["pair_id"]]["request"] for k in arms}) == 1
    (out / "manifest.json").write_text(json.dumps(dict(entries=list(seen.values()))))
