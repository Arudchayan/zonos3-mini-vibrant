"""Single-Batch Modal L4 Neural Scorer for the Controlled Whisper Steering Study.

Scores all study WAVs packed into `/vol/eval_v1_bundle/whisper_steering_study.tar`:
  - WeSpeaker ResNet34 cosine similarity vs held-out LibriSpeech reference WAV
  - Whisper large-v3-turbo WER vs `plain_text` + literal `"whisper"` read-aloud flag
  - UTMOSv2, UTMOS22 (utmos22_strong), and Audiobox Aesthetics (CE, PQ)

Also optionally scores `teacher_61b_cfg10` if included in the tar (`mode="seed_cfg10"`).

Usage:
    uvx --from modal modal run distill/modal_score_whisper_study.py --tar-name whisper_steering_study.tar
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import tarfile
import time
from typing import Any

import modal

APP_NAME = "voiceai-zonos3-whisper-study-score"
VOLUME_NAME = "zonos3-distill-vol"
VOL_PATH = "/vol"
L4_HOURLY_USD = 0.80

vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

eval_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libsndfile1", "ffmpeg", "wget")
    .run_commands(
        "pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 "
        "torch==2.9.1 torchaudio==2.9.1",
        "pip install --no-cache-dir "
        "faster-whisper==1.2.1 onnxruntime soundfile 'numpy<2.5' 'scipy>=1.14' "
        "jiwer pyloudnorm nvidia-cublas-cu12 nvidia-cudnn-cu12 "
        "huggingface_hub>=0.28 timm transformers",
        "pip install --no-cache-dir 'git+https://github.com/sarulab-speech/UTMOSv2.git'",
        "pip install --no-cache-dir audiobox_aesthetics",
    )
)

app = modal.App(APP_NAME)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9'\s]", " ", text.lower())).strip()


@app.function(
    image=eval_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=3600,
    volumes={VOL_PATH: vol},
)
def score_bundle(tar_name: str = "whisper_steering_study.tar") -> dict[str, Any]:
    import numpy as np
    import onnxruntime as ort
    import soundfile as sf
    import torch
    import utmosv2
    from audiobox_aesthetics.infer import initialize_predictor
    from faster_whisper import WhisperModel
    from huggingface_hub import hf_hub_download
    from jiwer import wer
    from scipy.signal import resample_poly

    t0 = time.monotonic()
    tar_path = pathlib.Path(VOL_PATH) / "eval_v1_bundle" / tar_name
    if not tar_path.is_file():
        raise FileNotFoundError(f"Missing bundle tar on Modal volume: {tar_path}")

    work = pathlib.Path("/tmp/ws_score")
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r") as tf:
        tf.extractall(work)

    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    entries = manifest["entries"]
    print(f"[score-ws] unpacked {len(entries)} entries from {tar_name}", flush=True)

    # 1. WeSpeaker ResNet34 ONNX
    wespk_path = pathlib.Path(hf_hub_download("Wespeaker/wespeaker-voxceleb-resnet34-LM", "voxceleb_resnet34_LM.onnx"))
    ff = np.linspace(0.0, 8000.0, 257, dtype=np.float64)
    lm, hm = 1127.0 * np.log(1.0 + 20.0 / 700.0), 1127.0 * np.log(1.0 + 7600.0 / 700.0)
    hz = 700.0 * (np.exp(np.linspace(lm, hm, 82, dtype=np.float64) / 1127.0) - 1.0)
    fb80 = np.zeros((80, 257), dtype=np.float64)
    for m in range(80):
        l, c, r = hz[m], hz[m + 1], hz[m + 2]
        up = (ff - l) / (c - l) if c > l else np.zeros_like(ff)
        dn = (r - ff) / (r - c) if r > c else np.zeros_like(ff)
        fb80[m] = np.maximum(0.0, np.minimum(up, dn))

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(wespk_path), sess_options=so, providers=["CPUExecutionProvider"])
    in_n, out_n = sess.get_inputs()[0].name, sess.get_outputs()[0].name

    def resample16(a: np.ndarray, sr0: int) -> np.ndarray:
        a = np.asarray(a, dtype=np.float32).reshape(-1)
        if sr0 == 16000 or a.size == 0:
            return a
        g = math.gcd(int(sr0), 16000)
        return np.asarray(resample_poly(a, 16000 // g, int(sr0) // g), dtype=np.float32)

    def embed_wesp(x16: np.ndarray) -> np.ndarray:
        x = np.clip(np.asarray(x16, dtype=np.float64).reshape(-1), -1.0, 1.0) * 32768.0
        fl, fh = 400, 160
        if x.size < fl:
            x = np.pad(x, (0, fl - x.size))
        n_fr = 1 + (x.size - fl) // fh
        idx = np.arange(fl)[None, :] + np.arange(n_fr)[:, None] * fh
        frames = x[idx].copy()
        frames -= frames.mean(axis=1, keepdims=True)
        frames[:, 1:] -= 0.97 * frames[:, :-1]
        frames *= np.hanning(fl)[None, :]
        pwr = np.abs(np.fft.rfft(frames, n=512, axis=1)) ** 2
        fbank = np.log(np.maximum(pwr @ fb80.T, 1e-12))
        fbank -= fbank.mean(axis=0, keepdims=True)
        emb = np.asarray(sess.run([out_n], {in_n: fbank[None].astype(np.float32)})[0]).reshape(-1)
        return emb / (float(np.linalg.norm(emb)) + 1e-12)

    # Cache ref embeddings
    ref_embs: dict[str, np.ndarray] = {}
    for e in entries:
        rk = e["ref_tar"]
        if rk not in ref_embs:
            rw, rsr = sf.read(str(work / rk), dtype="float32")
            if rw.ndim == 2:
                rw = rw.mean(axis=1)
            ref_embs[rk] = embed_wesp(resample16(rw, int(rsr)))
    print(f"[score-ws] embedded {len(ref_embs)} unique refs", flush=True)

    # 2. Whisper large-v3-turbo
    t_asr = time.monotonic()
    asr = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
    wav_paths: list[str] = []
    valid_indices: list[int] = []
    scores_out: list[dict[str, Any]] = []
    for i, e in enumerate(entries):
        wp = work / e["wav_tar"]
        row_s: dict[str, Any] = {
            "key": e["key"],
            "arm": e["arm"],
            "item_id": e["item_id"],
            "speaker_id": e["speaker_id"],
            "wespk_sim": None,
            "hyp": "",
            "wer": None,
            "whisper_read_aloud": False,
            "utmosv2": None,
            "utmos22": None,
            "audiobox_ce": None,
            "audiobox_pq": None,
        }
        if wp.is_file() and wp.stat().st_size > 1000:
            w, sr = sf.read(str(wp), dtype="float32")
            if w.ndim == 2:
                w = w.mean(axis=1)
            if w.size > 160 and float(np.max(np.abs(w))) >= 1e-3:
                w16 = resample16(w, int(sr))
                row_s["wespk_sim"] = round(float(np.dot(embed_wesp(w16), ref_embs[e["ref_tar"]])), 5)
                segs, _ = asr.transcribe(w16, language="en", beam_size=1, vad_filter=False, condition_on_previous_text=False)
                hyp = " ".join(s.text.strip() for s in segs).strip()
                row_s["hyp"] = hyp
                rn, hn = _norm(e["plain_text"]), _norm(hyp)
                row_s["wer"] = round(float(wer(rn, hn)), 5) if rn else 0.0
                row_s["whisper_read_aloud"] = ("whisper" in hn.split() and "whisper" not in rn.split())
                wav_paths.append(str(wp))
                valid_indices.append(i)
        scores_out.append(row_s)
        if (i + 1) % 150 == 0 or (i + 1) == len(entries):
            print(f"[score-ws] WeSpk+Whisper {i+1}/{len(entries)} ({time.monotonic()-t_asr:.1f}s)", flush=True)
    del asr
    torch.cuda.empty_cache()

    # 3. UTMOSv2 (batched predict over temp dir? predict accepts input_path or list)
    t_m1 = time.monotonic()
    ut2_model = utmosv2.create_model(pretrained=True)
    # Run in chunks of 128 via input_path symlinks or per-file df? UTMOSv2 predict takes input_dir cleanly; group all valid WAVs into flat dir
    flat_dir = pathlib.Path("/tmp/ws_flat")
    flat_dir.mkdir(parents=True, exist_ok=True)
    name_to_idx: dict[str, int] = {}
    for k, (wp, idx) in enumerate(zip(wav_paths, valid_indices)):
        dst = flat_dir / f"{k:05d}.wav"
        dst.symlink_to(wp)
        name_to_idx[dst.stem] = idx
    ut2_preds = ut2_model.predict(input_dir=str(flat_dir), device="cuda:0", batch_size=32, num_workers=2, remove_silent_section=False)
    for item in ut2_preds:
        fp = pathlib.Path(item["file_path"]).stem
        if fp in name_to_idx:
            scores_out[name_to_idx[fp]]["utmosv2"] = round(float(item["predicted_mos"]), 4)
    print(f"[score-ws] UTMOSv2 done ({len(ut2_preds)} clips, {time.monotonic()-t_m1:.1f}s)", flush=True)
    del ut2_model
    torch.cuda.empty_cache()

    # 4. UTMOS22 (utmos22_strong)
    t_m2 = time.monotonic()
    ut22 = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to("cuda").eval()
    for wp, idx in zip(wav_paths, valid_indices):
        w, sr = sf.read(wp, dtype="float32")
        if w.ndim == 2:
            w = w.mean(axis=1)
        w16 = resample16(w, int(sr))
        with torch.no_grad():
            t_in = torch.from_numpy(w16).unsqueeze(0).to("cuda")
            val = float(ut22(t_in, 16000).item())
        scores_out[idx]["utmos22"] = round(val, 4)
    print(f"[score-ws] UTMOS22 done ({len(valid_indices)} clips, {time.monotonic()-t_m2:.1f}s)", flush=True)
    del ut22
    torch.cuda.empty_cache()

    # 5. Audiobox Aesthetics (CE, PQ)
    t_ab = time.monotonic()
    import torchaudio

    def _sf_torchaudio_load(path, *args, **kwargs):
        w_np, sr_np = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(w_np.T.copy()), int(sr_np)

    torchaudio.load = _sf_torchaudio_load
    ab = initialize_predictor()
    for st in range(0, len(wav_paths), 32):
        batch_p = wav_paths[st : st + 32]
        batch_idx = valid_indices[st : st + 32]
        preds = ab.forward([{"path": p} for p in batch_p])
        for idx, pr in zip(batch_idx, preds):
            scores_out[idx]["audiobox_ce"] = round(float(pr["CE"]), 4)
            scores_out[idx]["audiobox_pq"] = round(float(pr["PQ"]), 4)
    print(f"[score-ws] Audiobox done ({len(valid_indices)} clips, {time.monotonic()-t_ab:.1f}s)", flush=True)

    total_s = time.monotonic() - t0
    est_usd = round((total_s / 3600.0) * L4_HOURLY_USD, 4)
    out = {
        "schema": "voiceai.whisper_steering_neural_scores/1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tar_name": tar_name,
        "n_entries": len(entries),
        "n_scored": len(valid_indices),
        "total_s": round(total_s, 2),
        "est_modal_l4_usd": est_usd,
        "scores": scores_out,
    }
    print(f"[score-ws] ALL DONE in {total_s:.1f}s (~${est_usd:.4f})", flush=True)
    return out


@app.local_entrypoint()
def main(tar_name: str = "whisper_steering_study.tar", out_json: str = "benchmarks/results/whisper_steering_neural_scores.json") -> None:
    res = score_bundle.remote(tar_name=tar_name)
    out_p = pathlib.Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[local] wrote {out_p} (n_scored={res['n_scored']}, ~${res['est_modal_l4_usd']:.4f})")
