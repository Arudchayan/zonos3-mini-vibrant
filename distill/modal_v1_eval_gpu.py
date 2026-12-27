"""Modal L4 GPU Unified Evaluator for ZONOS3-Mini V1 + 61B Teacher + OOD Stress Suite.

Scores EVERY clip across all 6 eval-v1 runs + 3 OOD/stress suites in ~2 minutes (~$0.03-$0.08 on L4):
  - faster-whisper large-v3-turbo (CUDA fp16, num_workers=4) -> penalized & ok-only WER
  - Narrowed Seat-1 tag_read_aloud, literal_word_retained, clause_or_repeat_drop, babble_or_runaway
  - WeSpeaker ResNet34 ONNX (CPU, 1 thread/call) vs 6 VoiceAI refs + 10 unseen synth anchors
  - -23 LUFS loudness-invariant prosody features (breath floor, quiet gaps, F0 median/IQR,
    RMS dynamic range, whisper spectral tilt, speaking rate, pause ratio)
  - UTMOSv2 perceptual MOS on GPU (with graceful fallback to SpeechMOS utmos22_strong if needed)
  - Paired bootstrap 95% CIs, Wilcoxon signed-rank p-values, Seat-2 Hard Go/No-Go Scorecard

Usage:
    uvx --from modal modal run distill/modal_v1_eval_gpu.py
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import tarfile
import time
from collections import Counter
from typing import Any

import modal

APP_NAME = "voiceai-zonos3-v1-eval"
VOLUME_NAME = "zonos3-distill-vol"
VOL_PATH = "/vol"
BUNDLE_VOL_PATH = "/vol/eval_v1_bundle/v1_eval_bundle.tar"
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
        "pip install --no-cache-dir 'git+https://github.com/sarulab-speech/UTMOSv2.git' || echo 'UTMOSV2_INSTALL_SKIPPED'",
    )
)

app = modal.App(APP_NAME)

_NON_WORD_TOKENS = re.compile(r"[^a-z0-9]+")
_PAUSE_TAG_RE = re.compile(r"^\s*pause\s*:", re.I)
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "for", "with",
        "very", "almost", "really", "just", "bit",
    }
)


def _normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _compute_wer(refs: list[str], hyps: list[str]) -> float:
    from jiwer import wer

    nr = [_normalize_text(r) for r in refs]
    nh = [_normalize_text(h) for h in hyps]
    pairs = [(a, b) for a, b in zip(nr, nh) if a]
    if not pairs:
        return 0.0
    return round(float(wer([p[0] for p in pairs], [p[1] for p in pairs])), 4)


def _tag_cue_words(tags: list[str]) -> set[str]:
    words: set[str] = set()
    for tag in tags:
        inner = tag.strip()[1:-1].strip()
        if not inner or _PAUSE_TAG_RE.match(inner):
            continue
        for tok in _NON_WORD_TOKENS.split(inner.lower()):
            if len(tok) >= 3 and tok not in _STOPWORDS:
                words.add(tok)
    return words


def _tag_leak(tags: list[str], plain_text: str, *hyps: str) -> bool:
    if not tags:
        return False
    plain_tokens = set(_normalize_text(plain_text).split())
    cue_words = _tag_cue_words(tags) - plain_tokens
    if not cue_words:
        return False
    for hyp in hyps:
        if cue_words & set(_normalize_text(hyp).split()):
            return True
    return False


def _literal_ok(target_words: list[str], *hyps: str) -> bool | None:
    if not target_words:
        return None
    targets = [w.lower().strip() for w in target_words if w.strip()]
    for hyp in hyps:
        toks = set(_normalize_text(hyp).split())
        if not all(t in toks for t in targets):
            return False
    return True


def _clause_drop(plain_text: str, hyp: str) -> bool:
    ref_toks = _normalize_text(plain_text).split()
    hyp_toks = _normalize_text(hyp).split()
    if not ref_toks:
        return False
    if len(hyp_toks) < math.ceil(len(ref_toks) * 0.7):
        return True
    ref_c, hyp_c = Counter(ref_toks), Counter(hyp_toks)
    for i in range(len(ref_toks) - 1):
        w = ref_toks[i]
        if ref_toks[i + 1] == w and hyp_c[w] < ref_c[w]:
            return True
    return False


def _babble_or_runaway(plain_text: str, hyp_w: str, audio_s: float, hit_cap: bool, bucket: str = "") -> bool:
    ref_toks = _normalize_text(plain_text).split()
    hyp_toks = _normalize_text(hyp_w).split()
    if (
        audio_s > max(6.0, len(plain_text) * 0.28)
        or audio_s > max(6.0, len(plain_text) * 0.16 + 3.0)
        or (len(plain_text) <= 25 and hit_cap)
    ):
        return True
    if bucket == "short_ack" or (ref_toks and len(ref_toks) <= 4):
        if audio_s > max(2.5, len(ref_toks) * 0.9 + 0.8) or len(hyp_toks) >= len(ref_toks) + 3 or hit_cap:
            return True
    return False


def _preload_nvidia_libs() -> None:
    import ctypes
    import glob
    import os
    import site

    lib_dirs: list[str] = []
    for base in site.getsitepackages():
        for sub in ("nvidia/cublas/lib", "nvidia/cudnn/lib", "nvidia/cuda_runtime/lib"):
            d = pathlib.Path(base) / sub
            if d.is_dir():
                lib_dirs.append(str(d))
    if lib_dirs:
        cur = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([cur] if cur else []))
        for d in lib_dirs:
            for pattern in ("libcublasLt.so*", "libcublas.so*", "libcudnn*.so*"):
                for so in sorted(glob.glob(f"{d}/{pattern}")):
                    try:
                        ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        pass


@app.function(
    image=eval_image,
    gpu="L4",
    cpu=8.0,
    memory=24576,
    volumes={VOL_PATH: vol},
    timeout=1200,
    max_containers=1,
    scaledown_window=60,
)
def score_v1_eval_gpu() -> dict[str, Any]:
    import concurrent.futures
    import os

    import numpy as np
    import onnxruntime as ort
    import pyloudnorm as pyln
    import soundfile as sf
    import torch
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly
    from scipy.stats import wilcoxon

    t0 = time.monotonic()
    _preload_nvidia_libs()
    os.environ["HF_HOME"] = f"{VOL_PATH}/hf_cache"
    os.environ["TORCH_HOME"] = f"{VOL_PATH}/torch_cache"

    # Extract bundle onto local NVMe
    work = pathlib.Path("/tmp/v1_bundle")
    work.mkdir(parents=True, exist_ok=True)
    bundle_p = pathlib.Path(BUNDLE_VOL_PATH)
    if not bundle_p.is_file():
        raise FileNotFoundError(f"Missing bundle on Modal Volume: {bundle_p}")
    with tarfile.open(bundle_p, "r") as tf:
        tf.extractall(work)
    meta = json.loads((work / "bundle_meta.json").read_text(encoding="utf-8"))
    eval_rows = [json.loads(l) for l in (work / "eval_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_by_id = {r["id"]: r for r in eval_rows}
    stress_manifest = json.loads((work / "stress_manifest.json").read_text(encoding="utf-8"))["entries"]
    print(f"[gpu-eval] extracted bundle in {time.monotonic()-t0:.1f}s; runs={list(meta['runs'].keys())} stress={len(stress_manifest)}", flush=True)

    # Helpers
    def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if orig_sr == target_sr or arr.size == 0:
            return arr
        g = math.gcd(int(orig_sr), int(target_sr))
        return np.asarray(resample_poly(arr, int(target_sr) // g, int(orig_sr) // g), dtype=np.float32)

    def frame_db(audio: np.ndarray, sr: int) -> np.ndarray:
        n_frame = max(1, int(round(sr * 0.01)))
        nf = audio.size // n_frame
        if nf == 0:
            return np.empty(0, dtype=np.float32)
        frames = audio[: nf * n_frame].reshape(nf, n_frame)
        rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
        return (20.0 * np.log10(np.maximum(rms, 1e-9))).astype(np.float32)

    def normalize_lufs(audio: np.ndarray, sr: int, target_lufs: float = -23.0) -> tuple[np.ndarray, float | None]:
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return arr, None
        measured: float | None = None
        if arr.size >= int(sr * 0.4):
            try:
                v = float(pyln.Meter(sr).integrated_loudness(arr))
                if math.isfinite(v):
                    measured = round(v, 2)
            except Exception:
                pass
        if measured is None:
            rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
            if rms <= 1e-8:
                return arr.copy(), None
            gain = (10.0 ** (target_lufs / 20.0)) / rms
        else:
            gain = 10.0 ** ((target_lufs - measured) / 20.0)
        peak = float(np.max(np.abs(arr)))
        if peak > 1e-8:
            gain = min(gain, 0.98 / peak)
        return np.ascontiguousarray(np.clip(arr * gain, -0.98, 0.98), dtype=np.float32), measured

    def prosody_features(audio: np.ndarray, sr: int, plain_text: str) -> dict[str, Any]:
        norm, lufs_val = normalize_lufs(audio, sr, -23.0)
        db10 = frame_db(norm, sr)
        breath = round(float(np.mean((db10 >= -58.0) & (db10 <= -42.0))), 5) if db10.size else 0.0
        active = np.flatnonzero(db10 >= -45.0)
        gt180 = gt240 = gt500 = 0
        if active.size >= 2:
            span = db10[int(active[0]) : int(active[-1]) + 1]
            pause_ratio = round(float(np.mean(span < -45.0)), 4)
            rate_wps = round(float(len(_normalize_text(plain_text).split()) / max(0.1, span.size * 0.01)), 3)
            run_ms = 0
            for v in span:
                if v < -45.0:
                    run_ms += 10
                else:
                    if run_ms > 180:
                        gt180 += 1
                    if run_ms > 240:
                        gt240 += 1
                    if run_ms > 500:
                        gt500 += 1
                    run_ms = 0
        else:
            pause_ratio, rate_wps = 0.0, 0.0
        rms_dr = round(float(np.percentile(db10[active], 95) - np.percentile(db10[active], 10)), 3) if active.size >= 4 else 0.0
        x16 = resample_audio(norm, sr, 16000) if sr != 16000 else norm
        frame_len, hop, n_fft = 640, 160, 1024
        f0s: list[float] = []
        tilts: list[float] = []
        if x16.size >= frame_len:
            win = np.hanning(frame_len).astype(np.float64)
            freqs = np.fft.rfftfreq(n_fft, d=1.0 / 16000.0)
            lm = (freqs >= 0.0) & (freqs < 1000.0)
            hm = (freqs >= 1000.0) & (freqs <= 4000.0)
            for fi in range(1 + (x16.size - frame_len) // hop):
                seg = x16[fi * hop : fi * hop + frame_len].astype(np.float64)
                if 20.0 * math.log10(max(math.sqrt(float(np.mean(seg * seg))), 1e-9)) < -45.0:
                    continue
                sp = np.fft.rfft((seg - seg.mean()) * win, n=n_fft)
                pw = sp.real ** 2 + sp.imag ** 2
                tilts.append(10.0 * math.log10((float(np.sum(pw[lm])) + 1e-12) / (float(np.sum(pw[hm])) + 1e-12)))
                ac = np.fft.irfft(pw, n=n_fft)
                if ac[0] > 1e-12:
                    s = ac[40:268] / ac[0]
                    k = int(np.argmax(s))
                    if float(s[k]) >= 0.55:
                        f0s.append(16000.0 / float(40 + k))
        if len(f0s) >= 3:
            fa = np.asarray(f0s, dtype=np.float64)
            f0_med = round(float(np.median(fa)), 2)
            q25, q75 = float(np.percentile(fa, 25)), float(np.percentile(fa, 75))
            f0_iqr = round(float(12.0 * math.log2(q75 / q25)), 3) if q25 > 0 else None
        else:
            f0_med, f0_iqr = None, None
        return {
            "lufs": lufs_val,
            "breath_floor_norm": breath,
            "rms_dynamic_range_db": rms_dr,
            "spectral_tilt_db": round(float(np.mean(tilts)), 3) if tilts else 0.0,
            "f0_median_hz": f0_med,
            "f0_iqr_semitones": f0_iqr,
            "speaking_rate_wps": rate_wps,
            "pause_ratio": pause_ratio,
            "gt180ms": gt180,
            "gt240ms": gt240,
            "gt500ms": gt500,
        }

    # WeSpeaker ONNX
    fft_freqs = np.linspace(0.0, 8000.0, 257, dtype=np.float64)
    lm, hm = float(1127.0 * np.log(1.0 + 20.0 / 700.0)), float(1127.0 * np.log(1.0 + 7600.0 / 700.0))
    hz = 700.0 * (np.exp(np.linspace(lm, hm, 82, dtype=np.float64) / 1127.0) - 1.0)
    fb_80 = np.zeros((80, 257), dtype=np.float64)
    for m in range(80):
        l, c, r = hz[m], hz[m + 1], hz[m + 2]
        up = (fft_freqs - l) / (c - l) if c > l else np.zeros_like(fft_freqs)
        dn = (r - fft_freqs) / (r - c) if r > c else np.zeros_like(fft_freqs)
        fb_80[m] = np.maximum(0.0, np.minimum(up, dn))

    def kaldi_fbank(audio_16k: np.ndarray) -> np.ndarray:
        x = np.clip(audio_16k.astype(np.float64), -1.0, 1.0) * 32768.0
        if x.size < 400:
            x = np.pad(x, (0, 400 - x.size))
        nf = 1 + (x.size - 400) // 160
        idx = np.arange(400)[None, :] + (np.arange(nf) * 160)[:, None]
        fr = x[idx].copy()
        fr -= fr.mean(axis=1, keepdims=True)
        pre = np.empty_like(fr)
        pre[:, 0] = fr[:, 0] * 0.03
        pre[:, 1:] = fr[:, 1:] - 0.97 * fr[:, :-1]
        pre *= (np.hanning(400) ** 0.85)[None, :]
        sp = np.fft.rfft(pre, n=512, axis=1)
        mel = np.maximum(((sp.real ** 2) + (sp.imag ** 2)) @ fb_80.T, np.finfo(np.float64).eps)
        feats = np.log(mel)
        feats -= feats.mean(axis=0, keepdims=True)
        return feats.astype(np.float32)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    ort_sess = ort.InferenceSession(f"{VOL_PATH}/eval/wespeaker.onnx", sess_options=so, providers=["CPUExecutionProvider"])
    in_n, out_n = ort_sess.get_inputs()[0].name, ort_sess.get_outputs()[0].name

    def embed_wesp(audio: np.ndarray, sr: int) -> np.ndarray:
        x16 = resample_audio(audio, sr, 16000) if sr != 16000 else audio
        return np.asarray(ort_sess.run([out_n], {in_n: kaldi_fbank(x16)[None, :, :]})[0][0], dtype=np.float32)

    def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        return float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0

    anchors: dict[str, np.ndarray] = {}
    for p in sorted((pathlib.Path(VOL_PATH) / "refs").glob("*.wav")):
        a, sr = sf.read(p, dtype="float32", always_2d=False)
        anchors[p.stem] = embed_wesp(a.mean(axis=1) if a.ndim == 2 else a, sr)
    for p in sorted((work / "unseen_anchors").glob("*.wav")):
        a, sr = sf.read(p, dtype="float32", always_2d=False)
        anchors[p.stem] = embed_wesp(a.mean(axis=1) if a.ndim == 2 else a, sr)
    print(f"[gpu-eval] loaded {len(anchors)} WeSpeaker anchors", flush=True)

    # Load Whisper large-v3-turbo CUDA fp16
    w_cache = pathlib.Path(VOL_PATH) / "hf_cache" / "whisper"
    w_cache.mkdir(parents=True, exist_ok=True)
    whisper = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16", num_workers=4, download_root=str(w_cache))
    print(f"[gpu-eval] Whisper large-v3-turbo loaded at {time.monotonic()-t0:.1f}s", flush=True)

    # Collect unique audio files to score
    all_jobs: list[dict[str, Any]] = []
    for rid, rinfo in meta["runs"].items():
        for rec in rinfo["records"]:
            rel = rec.get("bundle_audio")
            if rel and (work / rel).is_file():
                all_jobs.append({"kind": "eval", "run_id": rid, "id": rec["id"], "voice": rec["voice"], "rel": rel, "rec": rec, "row": eval_by_id[rec["id"]]})
    for ent in stress_manifest:
        rel = ent.get("bundle_audio")
        if rel and (work / rel).is_file():
            all_jobs.append({"kind": "stress", "ent": ent, "rel": rel})
    print(f"[gpu-eval] scoring {len(all_jobs)} total clips with Whisper + WeSpeaker + prosody...", flush=True)

    def _score_one(job: dict[str, Any]) -> dict[str, Any]:
        ap = work / job["rel"]
        audio, sr = sf.read(ap, dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        x16 = resample_audio(audio, sr, 16000) if sr != 16000 else audio
        segs, _ = whisper.transcribe(
            x16, language="en", beam_size=1, temperature=0.0, vad_filter=False,
            without_timestamps=True, condition_on_previous_text=False,
        )
        hyp_w = " ".join(s.text.strip() for s in segs if s.text.strip()).strip()
        voice = job["voice"] if job["kind"] == "eval" else job["ent"]["voice"]
        sim_w = round(cos_sim(embed_wesp(x16, 16000), anchors[voice]), 4) if voice in anchors else 0.0
        plain_text = job["row"]["plain_text"] if job["kind"] == "eval" else job["ent"]["plain_text"]
        pros = prosody_features(audio, sr, plain_text)
        return {"rel": job["rel"], "hyp_w": hyp_w, "sim_w": sim_w, "pros": pros, "audio_s": round(audio.size / sr, 3)}

    scored_map: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for i, res in enumerate(pool.map(_score_one, all_jobs, chunksize=8), 1):
            scored_map[res["rel"]] = res
            if i % 200 == 0 or i == len(all_jobs):
                print(f"[gpu-eval] Whisper+WeSpk+prosody {i}/{len(all_jobs)} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    del whisper
    torch.cuda.empty_cache()

    # UTMOSv2 / SpeechMOS perceptual MOS on GPU
    mos_model_name = "none"
    mos_error: str | None = None
    mos_map: dict[str, float] = {}
    mos_rels = [j["rel"] for j in all_jobs if j["kind"] == "eval" or j["ent"]["group"] in ("unseen_50", "long_form_20")]
    try:
        import utmosv2

        mos_model = utmosv2.create_model(pretrained=True, device="cuda")
        mos_model_name = "utmosv2"
        print(f"[gpu-eval] UTMOSv2 loaded; scoring {len(mos_rels)} clips...", flush=True)
        for rel in mos_rels:
            sc = mos_model.predict(input_path=str(work / rel), verbose=False)
            if isinstance(sc, list) and sc and isinstance(sc[0], dict) and "predicted_mos" in sc[0]:
                mos_map[rel] = round(float(sc[0]["predicted_mos"]), 4)
            else:
                mos_map[rel] = round(float(np.asarray(sc).reshape(-1)[0]), 4)
        print(f"[gpu-eval] UTMOSv2 done in {time.monotonic()-t0:.1f}s", flush=True)
    except Exception as e1:
        mos_error = f"utmosv2: {type(e1).__name__}: {e1}"
        print(f"[gpu-eval] UTMOSv2 failed ({mos_error}); trying SpeechMOS utmos22_strong...", flush=True)
        try:
            smos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).cuda().eval()
            mos_model_name = "utmos22_strong"
            with torch.inference_mode():
                for rel in mos_rels:
                    wav, sr = sf.read(work / rel, dtype="float32", always_2d=False)
                    if wav.ndim == 2:
                        wav = wav.mean(axis=1)
                    x16 = resample_audio(wav, sr, 16000) if sr != 16000 else wav
                    t_wav = torch.from_numpy(x16).unsqueeze(0).cuda()
                    mos_map[rel] = round(float(smos(t_wav, 16000).item()), 4)
            print(f"[gpu-eval] utmos22_strong done in {time.monotonic()-t0:.1f}s", flush=True)
        except Exception as e2:
            mos_error = f"{mos_error} | speechmos: {type(e2).__name__}: {e2}"
            print(f"[gpu-eval] MOS fallback failed: {mos_error}", flush=True)

    # Assemble per-run eval-v1 records + summaries
    def _mean(vals: list[float | None]) -> float | None:
        c = [float(v) for v in vals if v is not None]
        return round(float(np.mean(c)), 4) if c else None

    def _boot_ci(a_vals: list[float], b_vals: list[float]) -> dict[str, Any]:
        a, b = np.asarray(a_vals, dtype=np.float64), np.asarray(b_vals, dtype=np.float64)
        d = a - b
        if d.size == 0:
            return {"n": 0, "mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "wilcoxon_p": None}
        rng = np.random.default_rng(42)
        idx = rng.integers(0, d.size, size=(2000, d.size))
        bm = d[idx].mean(axis=1)
        pv = None
        if d.size >= 5 and not np.allclose(d, 0.0):
            try:
                v = float(wilcoxon(d).pvalue)
                pv = round(v, 6) if math.isfinite(v) else None
            except Exception:
                pass
        return {
            "n": int(d.size),
            "mean_diff": round(float(np.mean(d)), 6),
            "ci_low": round(float(np.percentile(bm, 2.5)), 6),
            "ci_high": round(float(np.percentile(bm, 97.5)), 6),
            "wilcoxon_p": pv,
        }

    eval_out: dict[str, Any] = {}
    teacher_records: list[dict[str, Any]] = []
    for rid, rinfo in meta["runs"].items():
        recs_out = []
        for rec in rinfo["records"]:
            row = eval_by_id[rec["id"]]
            rel = rec.get("bundle_audio")
            sc = scored_map.get(rel) if rel else None
            empty = bool(rec.get("empty_or_silent") or sc is None)
            if sc is not None and not empty:
                hyp_w = sc["hyp_w"]
                hyp_p = rec.get("hyp_parakeet", "")
                wer_wt = _compute_wer([row["plain_text"]], [hyp_w])
                wer_p = _compute_wer([row["plain_text"]], [hyp_p]) if hyp_p else None
                tleak = _tag_leak(row["tags"], row["plain_text"], hyp_w, *([hyp_p] if hyp_p else []))
                lok = _literal_ok(row["target_literal_words"], hyp_w, *([hyp_p] if hyp_p else []))
                drop = _clause_drop(row["plain_text"], hyp_w) or (bool(hyp_p) and _clause_drop(row["plain_text"], hyp_p))
                babble = bool(rec.get("eos_runaway") or _babble_or_runaway(row["plain_text"], hyp_w, sc["audio_s"], bool(rec.get("hit_cap")), bucket=row["bucket"]))
                pros = sc["pros"]
                sim_w = sc["sim_w"]
                mos_v = mos_map.get(rel)
            else:
                hyp_w, wer_wt, wer_p = "", 1.0, (1.0 if not rec.get("hyp_parakeet") else None)
                tleak, lok, drop, babble = False, (False if row["target_literal_words"] else None), True, bool(rec.get("eos_runaway"))
                pros = {"lufs": None, "breath_floor_norm": 0.0, "rms_dynamic_range_db": 0.0, "spectral_tilt_db": 0.0, "f0_median_hz": None, "f0_iqr_semitones": None, "speaking_rate_wps": 0.0, "pause_ratio": 0.0, "gt180ms": 0, "gt240ms": 0, "gt500ms": 0}
                sim_w, mos_v = 0.0, None
            ro = {
                "id": rec["id"], "voice": rec["voice"], "bucket": row["bucket"], "custom": bool(row["custom"]),
                "plain_text": row["plain_text"], "audio_s": sc["audio_s"] if sc else 0.0,
                "empty_or_silent": empty, "eos_runaway": babble, "tag_read_aloud": tleak,
                "literal_word_retained": lok, "clause_or_repeat_drop": drop,
                "wer_whisper_turbo": wer_wt, "wer_parakeet": wer_p if wer_p is not None else rec.get("wer_parakeet"),
                "hyp_whisper_turbo": hyp_w, "sim_independent": sim_w, "mos": mos_v,
                "lufs": pros["lufs"], "breath_floor_norm": pros["breath_floor_norm"],
                "rms_dynamic_range_db": pros["rms_dynamic_range_db"], "spectral_tilt_db": pros["spectral_tilt_db"],
                "f0_median_hz": pros["f0_median_hz"], "f0_iqr_semitones": pros["f0_iqr_semitones"],
                "speaking_rate_wps": pros["speaking_rate_wps"], "pause_ratio": pros["pause_ratio"],
                "quiet_gaps_gt180ms": pros["gt180ms"], "quiet_gaps_gt240ms": pros["gt240ms"], "quiet_gaps_gt500ms": pros["gt500ms"],
            }
            recs_out.append(ro)
            if rid == "v1_teacher_61b_ceiling":
                teacher_records.append(ro)

        ok = [r for r in recs_out if not r["empty_or_silent"]]
        lit = [r["literal_word_retained"] for r in ok if r["literal_word_retained"] is not None]
        by_b: dict[str, Any] = {}
        for b in ("neutral", "expressive", "adversarial", "short_ack", "literal_negative"):
            ba = [r for r in recs_out if r["bucket"] == b]
            if not ba:
                continue
            bo = [r for r in ba if not r["empty_or_silent"]]
            by_b[b] = {
                "n_total": len(ba), "n_ok": len(bo), "empty": sum(r["empty_or_silent"] for r in ba),
                "babble": sum(r["eos_runaway"] for r in ba), "tag_leak": sum(r["tag_read_aloud"] for r in ba),
                "wer_whisper_turbo": _compute_wer([r["plain_text"] for r in ba], [r["hyp_whisper_turbo"] if not r["empty_or_silent"] else "" for r in ba]),
                "wer_whisper_turbo_ok_only": _compute_wer([r["plain_text"] for r in bo], [r["hyp_whisper_turbo"] for r in bo]) if bo else 1.0,
                "wespk_mean": _mean([r["sim_independent"] for r in bo]),
                "mos_mean": _mean([r["mos"] for r in bo]),
                "breath_floor_norm": _mean([r["breath_floor_norm"] for r in bo]),
                "f0_iqr_st": _mean([r["f0_iqr_semitones"] for r in bo]),
                "rms_dr_db": _mean([r["rms_dynamic_range_db"] for r in bo]),
                "spectral_tilt_db": _mean([r["spectral_tilt_db"] for r in bo]),
                "pause_ratio": _mean([r["pause_ratio"] for r in bo]),
                "quiet_gaps_gt180ms": sum(r["quiet_gaps_gt180ms"] for r in bo),
            }
        # Held-out custom cues (12 clips)
        cu = [r for r in recs_out if r["custom"]]
        custom_summary = None
        if cu:
            cu_ok = [r for r in cu if not r["empty_or_silent"]]
            custom_summary = {
                "n": len(cu), "tag_leak": sum(r["tag_read_aloud"] for r in cu),
                "wer_whisper_turbo": _compute_wer([r["plain_text"] for r in cu], [r["hyp_whisper_turbo"] if not r["empty_or_silent"] else "" for r in cu]),
                "mos_mean": _mean([r["mos"] for r in cu_ok]),
                "breath_floor_norm": _mean([r["breath_floor_norm"] for r in cu_ok]),
            }
        exp_b, neu_b = by_b.get("expressive", {}), by_b.get("neutral", {})
        def _d(k: str) -> float | None:
            a, b = exp_b.get(k), neu_b.get(k)
            return round(float(a) - float(b), 4) if (a is not None and b is not None) else None
        eval_out[rid] = {
            "local_perf": rinfo.get("local_perf", {}),
            "summary": {
                "n_total": len(recs_out), "n_ok": len(ok), "empty": sum(r["empty_or_silent"] for r in recs_out),
                "babble": sum(r["eos_runaway"] for r in recs_out), "tag_leak": sum(r["tag_read_aloud"] for r in recs_out),
                "drops": sum(r["clause_or_repeat_drop"] for r in recs_out),
                "literal_retained": f"{sum(lit)}/{len(lit)}" if lit else "n/a",
                "wer_whisper_turbo": _compute_wer([r["plain_text"] for r in recs_out], [r["hyp_whisper_turbo"] if not r["empty_or_silent"] else "" for r in recs_out]),
                "wer_whisper_turbo_ok_only": _compute_wer([r["plain_text"] for r in ok], [r["hyp_whisper_turbo"] for r in ok]) if ok else 1.0,
                "wespk_mean": _mean([r["sim_independent"] for r in ok]),
                "mos_mean": _mean([r["mos"] for r in ok]),
                "breath_floor_norm": _mean([r["breath_floor_norm"] for r in ok]),
                "f0_iqr_st": _mean([r["f0_iqr_semitones"] for r in ok]),
                "rms_dr_db": _mean([r["rms_dynamic_range_db"] for r in ok]),
                "spectral_tilt_db": _mean([r["spectral_tilt_db"] for r in ok]),
                "pause_ratio": _mean([r["pause_ratio"] for r in ok]),
                "quiet_gaps_gt180ms": sum(r["quiet_gaps_gt180ms"] for r in ok),
                "prosody_delta_exp_minus_neu": {
                    "f0_iqr_st": _d("f0_iqr_st"), "rms_dr_db": _d("rms_dr_db"),
                    "spectral_tilt_db": _d("spectral_tilt_db"), "pause_ratio": _d("pause_ratio"),
                    "breath_floor_norm": _d("breath_floor_norm"),
                },
                "custom_cues": custom_summary,
                "by_bucket": by_b,
            },
            "records": recs_out,
        }

    # Assemble stress summaries
    stress_out: dict[str, Any] = {"unseen_50": {}, "long_form_20": {}, "itn_20": {}}
    for ent in stress_manifest:
        grp, eng = ent["group"], ent["engine"]
        rel = ent.get("bundle_audio")
        sc = scored_map.get(rel) if rel else None
        empty = bool(ent.get("empty") or sc is None)
        hyp_w = sc["hyp_w"] if (sc and not empty) else ""
        row_out = {
            "id": ent["id"], "voice": ent["voice"], "bucket": ent["bucket"],
            "text": ent["text"], "plain_text": ent["plain_text"], "hyp_w": hyp_w,
            "audio_s": sc["audio_s"] if sc else 0.0, "empty": empty,
            "sim_w": sc["sim_w"] if sc else 0.0, "mos": mos_map.get(rel) if rel else None,
            "wer_w": _compute_wer([ent["plain_text"]], [hyp_w]),
            "tag_leak": _tag_leak(ent.get("tags") or [], ent["plain_text"], hyp_w) if not empty else False,
            "lit_ok": _literal_ok(ent.get("target_literal_words") or [], hyp_w) if not empty else (False if ent.get("target_literal_words") else None),
            "babble": _babble_or_runaway(ent["plain_text"], hyp_w, sc["audio_s"] if sc else 0.0, bool(ent.get("hit_cap")), bucket=ent["bucket"]) if not empty else bool(ent.get("hit_cap")),
            "pros": sc["pros"] if sc else None,
        }
        if grp == "long_form_20":
            tail5 = _normalize_text(ent["plain_text"]).split()[-5:]
            ht = set(_normalize_text(hyp_w).split())
            row_out["tail5_hits"] = sum(1 for t in tail5 if t in ht)
            row_out["premature_eoa"] = bool(empty or row_out["tail5_hits"] <= 2 or _clause_drop(ent["plain_text"], hyp_w))
        if grp == "itn_20":
            hd = "".join(re.findall(r"\d+", re.sub(r",(?=\d{3}\b)", "", hyp_w)))
            exp = ent.get("expect_digits") or []
            row_out["expect_digits"] = exp
            row_out["digit_hits"] = sum(1 for d in exp if d in hd)
            row_out["wer_w_raw"] = _compute_wer([ent["text"]], [hyp_w])
        stress_out[grp].setdefault(eng, []).append(row_out)

    stress_summary: dict[str, Any] = {"unseen_50": {}, "long_form_20": {}, "itn_20": {}}
    for eng, recs in stress_out["unseen_50"].items():
        ok = [r for r in recs if not r["empty"]]
        lit = [r["lit_ok"] for r in ok if r["lit_ok"] is not None]
        stress_summary["unseen_50"][eng] = {
            "n": len(recs), "empty": sum(r["empty"] for r in recs),
            "wer_whisper_turbo": _compute_wer([r["plain_text"] for r in recs], [r["hyp_w"] for r in recs]),
            "wespk_mean": _mean([r["sim_w"] for r in ok]),
            "mos_mean": _mean([r["mos"] for r in ok]),
            "babble": sum(r["babble"] for r in recs),
            "tag_leak": sum(r["tag_leak"] for r in recs),
            "literal_retained": f"{sum(lit)}/{len(lit)}" if lit else "n/a",
        }
    for eng, recs in stress_out["long_form_20"].items():
        ok = [r for r in recs if not r["empty"]]
        neu = [r for r in recs if r["bucket"] == "neutral"]
        exp = [r for r in recs if r["bucket"] == "expressive"]
        stress_summary["long_form_20"][eng] = {
            "n": len(recs), "empty": sum(r["empty"] for r in recs),
            "premature_eoa": sum(r["premature_eoa"] for r in recs),
            "premature_eoa_pct": round(sum(r["premature_eoa"] for r in recs) / max(1, len(recs)) * 100.0, 2),
            "tag_leak": sum(r["tag_leak"] for r in recs),
            "wer_whisper_turbo": _compute_wer([r["plain_text"] for r in recs], [r["hyp_w"] for r in recs]),
            "wer_neutral": _compute_wer([r["plain_text"] for r in neu], [r["hyp_w"] for r in neu]),
            "wer_expressive": _compute_wer([r["plain_text"] for r in exp], [r["hyp_w"] for r in exp]),
            "mos_mean": _mean([r["mos"] for r in ok]),
            "mean_audio_s": _mean([r["audio_s"] for r in ok]),
            "flagged_ids": [r["id"] for r in recs if r["premature_eoa"] or r["tag_leak"]],
        }
    for eng, recs in stress_out["itn_20"].items():
        te = sum(len(r["expect_digits"]) for r in recs)
        th = sum(r["digit_hits"] for r in recs)
        stress_summary["itn_20"][eng] = {
            "n": len(recs), "empty": sum(r["empty"] for r in recs),
            "wer_whisper_raw": _compute_wer([r["text"] for r in recs], [r["hyp_w"] for r in recs]),
            "digits_hit": f"{th}/{te}",
            "digit_recall_pct": round(th / te * 100.0, 2) if te else 100.0,
            "samples": [{"id": r["id"], "text": r["text"], "hyp_w": r["hyp_w"], "hits": f"{r['digit_hits']}/{len(r['expect_digits'])}"} for r in recs if r["digit_hits"] < len(r["expect_digits"]) or r["wer_w_raw"] > 0.25][:8],
        }

    # Paired bootstrap CIs & Wilcoxon
    def _pair(rid_a: str, rid_b: str, field: str) -> dict[str, Any]:
        ma = {r["id"]: r.get(field) for r in eval_out[rid_a]["records"]}
        mb = {r["id"]: r.get(field) for r in eval_out[rid_b]["records"]}
        ks = [k for k in sorted(ma) if k in mb and ma[k] is not None and mb[k] is not None]
        return _boot_ci([float(ma[k]) for k in ks], [float(mb[k]) for k in ks])

    paired = {}
    for cand in ("v1_s2a_mix_p3", "v1_s2b_mix_p3", "v1_s2a_q8_p3"):
        if cand in eval_out and "v1_base_stock_p3" in eval_out:
            paired[f"{cand}_vs_stock"] = {
                "wespk": _pair(cand, "v1_base_stock_p3", "sim_independent"),
                "wer_whisper_turbo": _pair(cand, "v1_base_stock_p3", "wer_whisper_turbo"),
                "mos": _pair(cand, "v1_base_stock_p3", "mos"),
                "breath_floor_norm": _pair(cand, "v1_base_stock_p3", "breath_floor_norm"),
            }
    if "v1_s2b_mix_p3" in eval_out and "v1_s2a_mix_p3" in eval_out:
        paired["v1_s2b_vs_v1_s2a"] = {
            "wespk": _pair("v1_s2b_mix_p3", "v1_s2a_mix_p3", "sim_independent"),
            "wer_whisper_turbo": _pair("v1_s2b_mix_p3", "v1_s2a_mix_p3", "wer_whisper_turbo"),
            "mos": _pair("v1_s2b_mix_p3", "v1_s2a_mix_p3", "mos"),
        }

    # Seat-2 Go/No-Go Scorecard
    def _gate(rid: str, label: str) -> dict[str, Any]:
        s = eval_out[rid]["summary"]
        lf = stress_summary["long_form_20"][label]
        it = stress_summary["itn_20"][label]
        un = stress_summary["unseen_50"][label]
        sa = s["by_bucket"]["short_ack"]
        tag_pct = s["tag_leak"] / max(1, s["n_total"]) * 100.0
        sa_pct = sa["babble"] / max(1, sa["n_total"]) * 100.0
        lh, lt = (int(x) for x in s["literal_retained"].split("/")) if "/" in str(s["literal_retained"]) else (0, 1)
        ld_pct = (1.0 - lh / max(1, lt)) * 100.0
        stk_un = stress_summary["unseen_50"]["stock"]["wespk_mean"]
        return {
            "long_form_eoa_le_2pct": {"pass": lf["premature_eoa_pct"] <= 2.0 and lf["wer_neutral"] <= 0.04, "val": f"{lf['premature_eoa']}/20 ({lf['premature_eoa_pct']}%), neu WER {lf['wer_neutral']:.4f}"},
            "unseen_wespk_ge_0p68": {"pass": (un["wespk_mean"] or 0.0) >= 0.68 and (un["wespk_mean"] or 0.0) >= (stk_un or 0.0) - 0.05, "val": f"{un['wespk_mean']} (stock {stk_un})"},
            "itn_wer_le_8pct_digits_ge_95": {"pass": it["wer_whisper_raw"] <= 0.08 and it["digit_recall_pct"] >= 95.0, "val": f"WER {it['wer_whisper_raw']:.4f}, digits {it['digits_hit']} ({it['digit_recall_pct']}%)"},
            "tag_leak_le_2pct": {"pass": tag_pct <= 2.0, "val": f"{s['tag_leak']}/{s['n_total']} ({tag_pct:.2f}%)"},
            "literal_drop_le_2pct": {"pass": ld_pct <= 2.0, "val": f"{s['literal_retained']} ({ld_pct:.2f}% drop)"},
            "short_ack_babble_le_3pct": {"pass": sa_pct <= 3.0, "val": f"{sa['babble']}/{sa['n_total']} ({sa_pct:.2f}%), WER {sa['wer_whisper_turbo']:.4f}"},
        }

    elapsed = time.monotonic() - t0
    print(f"[gpu-eval] ALL DONE in {elapsed:.1f}s (est L4 ${(elapsed/3600.0)*L4_HOURLY_USD:.3f})", flush=True)
    return {
        "schema": "voiceai.v1_gpu_comparison/1",
        "asr_model": "faster-whisper large-v3-turbo (fp16 CUDA)",
        "mos_model": mos_model_name,
        "mos_error": mos_error,
        "elapsed_s": round(elapsed, 1),
        "est_l4_usd": round((elapsed / 3600.0) * L4_HOURLY_USD, 4),
        "eval_summaries": {k: {"local_perf": v["local_perf"], "summary": v["summary"]} for k, v in eval_out.items()},
        "teacher_records": teacher_records,
        "stress_summary": stress_summary,
        "paired_stats": paired,
        "seat2_scorecard": {
            "v1_s2a": _gate("v1_s2a_mix_p3", "v1_s2a"),
            "v1_s2b": _gate("v1_s2b_mix_p3", "v1_s2b"),
        },
    }


@app.local_entrypoint()
def main() -> None:
    res = score_v1_eval_gpu.remote()
    out_p = pathlib.Path("benchmarks/results/v1_full_comparison.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[local] wrote {out_p} (mos_model={res['mos_model']}, elapsed={res['elapsed_s']}s, est=${res['est_l4_usd']})")
