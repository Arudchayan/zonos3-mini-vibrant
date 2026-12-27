"""Modal Stage 1 Pilot Pipeline: GPU QC -> Direct-Codes .pt Pack -> A100-40GB Student Training.

Runs on the persistent Modal Volume `zonos3-distill-vol`:
  1. `qc`    (L4):      faster-whisper large-v3-turbo CUDA fp16 + WeSpeaker ResNet34 ONNX QC
                        across all clips (VoiceAI refs + synthetic anchors) + codes.npy hygiene.
  2. `pack`  (L4):      Downloads Zyphra/ZONOS3-Mini LM/speaker_encoders/registries once, computes
                        192-d MECT speaker embeddings + condition buckets + SuperBPE text_ids
                        (`--no-normalize`), and packs raw `ev.codes` (`int16[F,10]`, zero codec
                        round-trip!) directly into `/vol/processed/{run_id}.pt`.
  3. `train` (A100-40): Non-Hopper (`cap != (9, 0)` Kill-Switch #3) `torchrun` execution of
                        `Zyphra/ZONOS3_finetuning/finetune.py`, saving merged `model.pth` +
                        `params.json` + `tokenizer/` to `/vol/checkpoints/{ckpt_name}`.

Usage:
    uvx --from modal modal run distill/modal_stage1_pipeline.py --action qc --run-id stage1_pilot_v1
    uvx --from modal modal run distill/modal_stage1_pipeline.py --action pack --run-id stage1_pilot_v1
    uvx --from modal modal run distill/modal_stage1_pipeline.py --action train --run-id stage1_pilot_v1 --config distill/configs/pilot_lora_all.toml --ckpt-name pilot_lora_all_v1
    uvx --from modal modal run distill/modal_stage1_pipeline.py --action train --run-id stage1_pilot_v1 --config distill/configs/pilot_full_muon.toml --ckpt-name pilot_full_muon_v1
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import subprocess
import sys
import time
from collections import Counter
from typing import Any

import modal

APP_NAME = "voiceai-zonos3-stage1"
VOLUME_NAME = "zonos3-distill-vol"
VOL_PATH = "/vol"

# Conservative Modal billing rates for live spend tracking
L4_HOURLY_USD = 0.80
A100_40_HOURLY_USD = 2.10

# QC thresholds (Stage 0 lesson: short_ack mean 1.16 s has higher ResNet34 variance)
MIN_DUR_S = 0.35
MAX_DUR_S = 25.0
MAX_WER_GENERAL = 0.05
MIN_WESPK_NORMAL = 0.65
MIN_WESPK_EXPRESSIVE = 0.60
MIN_WESPK_SHORT_ACK = 0.45
SHORT_ACK_DUR_CUTOFF_S = 1.8
FRAME_HOP = 2940
CODEC_RATE = 44100

# Stage 1 yield gate
GATE_MIN_YIELD_PCT = 50.0
GATE_MIN_CLEAN_HOURS = 7.5

# Training stability guards
MAX_NAN_STREAK = 3
MAX_GRAD_NORM = 50.0

vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

qc_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libsndfile1")
    .pip_install(
        "faster-whisper==1.2.1",
        "onnxruntime",
        "soundfile",
        "numpy<2.5",
        "scipy>=1.14",
        "jiwer",
        "huggingface_hub>=0.28",
        "nvidia-cublas-cu12",
        "nvidia-cudnn-cu12",
    )
)

train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libsndfile1")
    .run_commands(
        "pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 "
        "torch==2.9.1 torchaudio==2.9.1",
        "pip install --no-cache-dir "
        "'fla-core==0.5.2' "
        "'huggingface-hub>=0.36' "
        "'numpy<2.5' "
        "'pyarrow>=21' "
        "'scipy>=1.14' "
        "'soundfile>=0.13' "
        "'soxr>=0.5' "
        "'tokenizers>=0.21' "
        "'dion @ git+https://github.com/microsoft/dion.git@dd6c02f5173dc43cc7a0974535d7011a74bda494' "
        "pyyaml omegaconf einops",
        "pip install --no-cache-dir --no-deps "
        "'zonos3 @ git+https://github.com/Zyphra/ZONOS3-Mini.git#subdirectory=model'",
        "git clone --depth 1 https://github.com/Zyphra/ZONOS3_finetuning.git /opt/ZONOS3_finetuning",
        "pip install --no-cache-dir 'tokenizers>=0.21,<1.0'",
    )
)

convert_image = (
    train_image
    .pip_install("gguf==0.19.0", "safetensors")
    .run_commands("git clone --depth 1 https://github.com/Zyphra/ZONOS3-Mini.git /opt/ZONOS3-Mini")
)

app = modal.App(APP_NAME)


# ---------------------------------------------------------------------------
# Pure helpers (identical to benchmarks/utils.py & benchmarks/eval_v1_metrics.py)
# ---------------------------------------------------------------------------

_NON_WORD_TOKENS = re.compile(r"[^a-z0-9]+")
_PAUSE_TAG_RE = re.compile(r"^\s*pause\s*:", re.I)
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "for", "with",
        "very", "almost", "soft", "warm", "dry", "quiet", "quietly", "tone", "firm",
        "measured", "steady", "reassuring", "really", "just", "bit",
    }
)


def _normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _compute_wer(ref: str, hyp: str) -> float:
    from jiwer import wer

    nr = _normalize_text(ref)
    nh = _normalize_text(hyp)
    if not nr:
        return 0.0
    return round(float(wer([nr], [nh])), 4)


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


def _compute_tag_read_aloud(tags: list[str], plain_text: str, *hyps: str) -> bool:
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


def _compute_literal_word_retained(target_words: list[str], *hyps: str) -> bool | None:
    if not target_words:
        return None
    targets = [w.lower().strip() for w in target_words if w.strip()]
    for hyp in hyps:
        toks = set(_normalize_text(hyp).split())
        if not all(t in toks for t in targets):
            return False
    return True


def _compute_clause_or_repeat_drop(plain_text: str, hyp: str) -> bool:
    ref_toks = _normalize_text(plain_text).split()
    hyp_toks = _normalize_text(hyp).split()
    if not ref_toks:
        return False
    if len(hyp_toks) < math.ceil(len(ref_toks) * 0.7):
        return True
    ref_counts = Counter(ref_toks)
    hyp_counts = Counter(hyp_toks)
    for i in range(len(ref_toks) - 1):
        w = ref_toks[i]
        if ref_toks[i + 1] == w and hyp_counts[w] < ref_counts[w]:
            return True
    return False


def _preload_nvidia_libs() -> None:
    """Ensure pip-installed cuBLAS/cuDNN shared libraries are visible to ctranslate2."""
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


def _evaluate_keep(
    row: dict[str, Any],
    *,
    duration_s: float,
    peak: float,
    dc_offset: float,
    codes_ok: bool,
    codes_err: str | None,
    wer_w: float,
    tag_leak: bool,
    drop: bool,
    literal_ok: bool | None,
    wespk: float | None,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if row.get("empty"):
        reasons.append("teacher_empty")
    if row.get("runaway"):
        reasons.append("teacher_runaway")
    if duration_s < MIN_DUR_S or peak < 0.001:
        reasons.append("empty_or_too_short")
    if duration_s > MAX_DUR_S:
        reasons.append("too_long_runaway")
    if peak >= 0.999:
        reasons.append("clipped")
    if abs(dc_offset) >= 0.01:
        reasons.append("dc_offset")
    if not codes_ok:
        reasons.append(codes_err or "codes_invalid")

    bucket = row.get("bucket", "neutral")
    wer_limit = 0.0 if bucket in ("short_ack", "literal_negative") else MAX_WER_GENERAL
    if wer_w > wer_limit:
        reasons.append(f"wer_exceeded(w={wer_w:.3f})")
    if tag_leak:
        reasons.append("tag_read_aloud")
    if drop:
        reasons.append("clause_or_repeat_drop")
    if literal_ok is False:
        reasons.append("literal_word_missing")
    if wespk is not None:
        if bucket == "short_ack" and duration_s < SHORT_ACK_DUR_CUTOFF_S:
            floor = MIN_WESPK_SHORT_ACK
        elif bucket == "expressive":
            floor = MIN_WESPK_EXPRESSIVE
        else:
            floor = MIN_WESPK_NORMAL
        if wespk < floor:
            reasons.append(f"low_wespk({wespk:.3f}<{floor:.2f})")
    return (len(reasons) == 0), reasons


# ---------------------------------------------------------------------------
# Stage 1.1: GPU QC on Modal L4
# ---------------------------------------------------------------------------

@app.function(
    image=qc_image,
    gpu="L4",
    cpu=8.0,
    memory=16384,
    volumes={VOL_PATH: vol},
    timeout=3600,
    max_containers=1,
    scaledown_window=60,
    retries=0,
)
def qc_stage1_gpu(run_id: str = "stage1_pilot_v1") -> dict[str, Any]:
    import os

    import numpy as np
    import onnxruntime as ort
    import soundfile as sf
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly

    t0 = time.monotonic()
    _preload_nvidia_libs()
    os.environ["HF_HOME"] = f"{VOL_PATH}/hf_cache"

    run_dir = pathlib.Path(VOL_PATH) / "runs" / run_id
    manifest_path = run_dir / "manifest_raw.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    wespk_path = pathlib.Path(VOL_PATH) / "eval" / "wespeaker.onnx"
    if not wespk_path.is_file():
        raise FileNotFoundError(f"Missing WeSpeaker ONNX: {wespk_path}")

    # Load rows
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"[qc] run_id={run_id} rows={len(rows)}", flush=True)

    # Exact Kaldi 80-dim log-Mel fbank matching benchmarks/eval_v1_metrics.py
    def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if orig_sr == target_sr or arr.size == 0:
            return arr
        g = math.gcd(int(orig_sr), int(target_sr))
        return np.asarray(resample_poly(arr, int(target_sr) // g, int(orig_sr) // g), dtype=np.float32)

    def kaldi_mel_filterbank(sr: int = 16000, n_fft: int = 512, n_mels: int = 80) -> np.ndarray:
        fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float64)
        low_mel = float(1127.0 * np.log(1.0 + 20.0 / 700.0))
        high_mel = float(1127.0 * np.log(1.0 + 7600.0 / 700.0))
        hz = 700.0 * (np.exp(np.linspace(low_mel, high_mel, n_mels + 2, dtype=np.float64) / 1127.0) - 1.0)
        fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
        for m in range(n_mels):
            left, center, right = hz[m], hz[m + 1], hz[m + 2]
            up = (fft_freqs - left) / (center - left) if center > left else np.zeros_like(fft_freqs)
            down = (right - fft_freqs) / (right - center) if right > center else np.zeros_like(fft_freqs)
            fb[m] = np.maximum(0.0, np.minimum(up, down))
        return fb

    fb_80 = kaldi_mel_filterbank()

    def kaldi_fbank_80(audio_16k: np.ndarray, sr: int = 16000) -> np.ndarray:
        x = np.asarray(audio_16k, dtype=np.float64).reshape(-1)
        if sr != 16000:
            x = resample_audio(x.astype(np.float32), sr, 16000).astype(np.float64)
        x = np.clip(x, -1.0, 1.0) * 32768.0
        frame_len, frame_hop, n_fft = 400, 160, 512
        if x.size < frame_len:
            x = np.pad(x, (0, frame_len - x.size))
        n_frames = 1 + (x.size - frame_len) // frame_hop
        idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * frame_hop)[:, None]
        frames = x[idx].copy()
        frames -= frames.mean(axis=1, keepdims=True)
        pre = np.empty_like(frames)
        pre[:, 0] = frames[:, 0] * 0.03
        pre[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]
        pre *= (np.hanning(frame_len) ** 0.85)[None, :]
        spec = np.fft.rfft(pre, n=n_fft, axis=1)
        power = (spec.real ** 2) + (spec.imag ** 2)
        mel = np.maximum(power @ fb_80.T, np.finfo(np.float64).eps)
        feats = np.log(mel)
        feats -= feats.mean(axis=0, keepdims=True)
        return feats.astype(np.float32)

    def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na <= 1e-12 or nb <= 1e-12:
            return 0.0
        return float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb))

    # Init WeSpeaker ONNX (single-threaded CPU avoids OpenMP spin-lock & cuDNN conflicts)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    ort_sess = ort.InferenceSession(str(wespk_path), sess_options=so, providers=["CPUExecutionProvider"])
    in_name = ort_sess.get_inputs()[0].name
    out_name = ort_sess.get_outputs()[0].name

    def embed_audio(audio: np.ndarray, sr: int) -> np.ndarray:
        feats = kaldi_fbank_80(audio, sr=sr)
        return np.asarray(ort_sess.run([out_name], {in_name: feats[None, :, :]})[0][0], dtype=np.float32)

    # Load all speaker anchors (VoiceAI refs + synthetic anchors)
    anchor_embs: dict[str, np.ndarray] = {}
    for ref_wav in sorted((pathlib.Path(VOL_PATH) / "refs").glob("*.wav")):
        a, sr = sf.read(ref_wav, dtype="float32", always_2d=False)
        if a.ndim == 2:
            a = a.mean(axis=1)
        anchor_embs[ref_wav.stem] = embed_audio(a, sr)
    synth_dir = run_dir / "synth_anchors"
    if synth_dir.is_dir():
        for swav in sorted(synth_dir.glob("*.wav")):
            a, sr = sf.read(swav, dtype="float32", always_2d=False)
            if a.ndim == 2:
                a = a.mean(axis=1)
            anchor_embs[swav.stem] = embed_audio(a, sr)
    print(f"[qc] loaded {len(anchor_embs)} speaker anchors", flush=True)

    # Load faster-whisper large-v3-turbo CUDA fp16 with 4 concurrent CTranslate2 workers (cached on Volume)
    whisper_cache = pathlib.Path(VOL_PATH) / "hf_cache" / "whisper"
    whisper_cache.mkdir(parents=True, exist_ok=True)
    t_load = time.monotonic()
    whisper = WhisperModel(
        "large-v3-turbo",
        device="cuda",
        compute_type="float16",
        num_workers=4,
        download_root=str(whisper_cache),
    )
    vol.commit()
    print(f"[qc] loaded Whisper large-v3-turbo CUDA fp16 (num_workers=4) in {time.monotonic() - t_load:.1f}s", flush=True)

    # Full per-clip worker: runs FUSE I/O, Whisper GPU (4 CT2 workers), and WeSpeaker CPU ONNX in parallel!
    from concurrent.futures import ThreadPoolExecutor

    def _process_clip(r: dict[str, Any]) -> dict[str, Any]:
        t_c0 = time.monotonic()
        audio_path = run_dir / r["audio"]
        codes_name = r.get("codes")
        codes_path = (run_dir / codes_name) if codes_name else None
        if not audio_path.is_file():
            return {"row": r, "missing_audio": True, "dt": time.monotonic() - t_c0}
        audio, sr = sf.read(audio_path, dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        dur = audio.size / sr if sr else 0.0
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        dc = float(np.mean(audio)) if audio.size else 0.0
        codes_ok = False
        codes_err: str | None = None
        if codes_path is None or not codes_path.is_file():
            codes_err = "missing_codes"
        else:
            try:
                c = np.load(codes_path, allow_pickle=False)
                expected_f = math.ceil(audio.size / FRAME_HOP) if audio.size else 0
                if c.ndim != 2 or c.shape[1] != 10:
                    codes_err = f"codes_bad_shape({c.shape})"
                elif c.size == 0 or int(c.min()) < 0 or int(c.max()) >= 4096:
                    codes_err = "codes_bad_range"
                elif abs(int(c.shape[0]) - expected_f) > 1:
                    codes_err = f"codes_len_mismatch({c.shape[0]}vs{expected_f})"
                else:
                    codes_ok = True
            except Exception as exc:
                codes_err = f"codes_load_err({type(exc).__name__})"
        pre_fail = (
            bool(r.get("empty"))
            or bool(r.get("runaway"))
            or dur < MIN_DUR_S
            or dur > MAX_DUR_S
            or peak < 0.001
            or not codes_ok
        )
        hyp_w = ""
        wer_w = 1.0
        tag_leak = False
        drop = False
        literal_ok: bool | None = None
        wespk_val: float | None = None
        missing_anc = False
        t_wh = 0.0
        t_ws = 0.0
        if not pre_fail:
            x16 = resample_audio(audio, sr, 16000)
            t_w = time.monotonic()
            segs, _ = whisper.transcribe(
                x16,
                language="en",
                beam_size=1,
                temperature=0.0,
                vad_filter=False,
                without_timestamps=True,
                condition_on_previous_text=False,
            )
            hyp_w = " ".join(seg.text.strip() for seg in segs if seg.text.strip()).strip()
            t_wh = time.monotonic() - t_w
            wer_w = _compute_wer(r["plain_text"], hyp_w)
            tag_leak = _compute_tag_read_aloud(r.get("tags") or [], r["plain_text"], hyp_w)
            literal_ok = _compute_literal_word_retained(r.get("target_literal_words") or [], hyp_w)
            drop = _compute_clause_or_repeat_drop(r["plain_text"], hyp_w)
            voice = r.get("voice", "")
            if voice in anchor_embs:
                t_s = time.monotonic()
                emb = embed_audio(x16, 16000)
                t_ws = time.monotonic() - t_s
                wespk_val = round(cos_sim(emb, anchor_embs[voice]), 4)
            else:
                missing_anc = True
        ok, reasons = _evaluate_keep(
            r,
            duration_s=dur,
            peak=peak,
            dc_offset=dc,
            codes_ok=codes_ok,
            codes_err=codes_err,
            wer_w=wer_w,
            tag_leak=tag_leak,
            drop=drop,
            literal_ok=literal_ok,
            wespk=wespk_val,
        )
        return {
            "row": r,
            "missing_audio": False,
            "dur": dur,
            "wer_w": wer_w,
            "wespk_val": wespk_val,
            "tag_leak": tag_leak,
            "drop": drop,
            "literal_ok": literal_ok,
            "hyp_w": hyp_w,
            "ok": ok,
            "reasons": reasons,
            "missing_anc": missing_anc,
            "t_wh": t_wh,
            "t_ws": t_ws,
        }

    qc_dir = run_dir / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)
    clean_rows: list[str] = []
    qc_rows: list[str] = []
    reject_counts: dict[str, int] = {}
    bucket_stats: dict[str, dict[str, int]] = {}
    speaker_type_stats: dict[str, dict[str, int]] = {}
    wespk_by_bucket: dict[str, list[float]] = {}
    kept = 0
    kept_s = 0.0
    total_raw_s = 0.0
    missing_anchor = 0
    t_wh_sum = 0.0
    t_ws_sum = 0.0

    t_loop = time.monotonic()
    idx = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for item in pool.map(_process_clip, rows, chunksize=8):
            idx += 1
            r = item["row"]
            bucket = r.get("bucket", "neutral")
            stype = r.get("speaker_type", "unknown")
            b_stat = bucket_stats.setdefault(bucket, {"total": 0, "kept": 0})
            s_stat = speaker_type_stats.setdefault(stype, {"total": 0, "kept": 0})
            b_stat["total"] += 1
            s_stat["total"] += 1

            if item["missing_audio"]:
                reject_counts["missing_audio"] = reject_counts.get("missing_audio", 0) + 1
                qc_rows.append(json.dumps({"prompt_id": r.get("prompt_id"), "keep": False, "reasons": ["missing_audio"]}))
                continue

            dur = item["dur"]
            total_raw_s += dur
            t_wh_sum += item["t_wh"]
            t_ws_sum += item["t_ws"]
            if item["missing_anc"]:
                missing_anchor += 1
            if item["wespk_val"] is not None:
                wespk_by_bucket.setdefault(bucket, []).append(item["wespk_val"])
            ok = item["ok"]
            reasons = item["reasons"]
            qc_rows.append(
                json.dumps(
                    {
                        "prompt_id": r.get("prompt_id"),
                        "voice": r.get("voice"),
                        "speaker_type": stype,
                        "bucket": bucket,
                        "dur_s": round(dur, 3),
                        "wer_w": item["wer_w"],
                        "wespk": item["wespk_val"],
                        "tag_leak": item["tag_leak"],
                        "drop": item["drop"],
                        "literal_ok": item["literal_ok"],
                        "hyp_w": item["hyp_w"],
                        "keep": ok,
                        "reasons": reasons,
                    },
                    ensure_ascii=False,
                )
            )
            if ok:
                kept += 1
                kept_s += dur
                b_stat["kept"] += 1
                s_stat["kept"] += 1
                clean_rows.append(
                    json.dumps(
                        {
                            "prompt_id": r.get("prompt_id"),
                            "audio": r["audio"],
                            "codes": r["codes"],
                            "text": r["text"],
                            "plain_text": r["plain_text"],
                            "speaker": r["voice"],
                            "speaker_type": stype,
                            "bucket": bucket,
                            "duration_s": round(dur, 4),
                            "wer_w": item["wer_w"],
                            "wespk": item["wespk_val"],
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                for rs in reasons:
                    base = rs.split("(", 1)[0]
                    reject_counts[base] = reject_counts.get(base, 0) + 1

            if idx in (1, 20, 100) or idx % 500 == 0 or idx == len(rows):
                elapsed = time.monotonic() - t_loop
                rate = idx / max(1e-6, elapsed)
                eta = (len(rows) - idx) / max(1e-6, rate)
                yp = kept / idx * 100.0
                print(
                    f"[qc] {idx}/{len(rows)} kept={kept} ({yp:.1f}%) clean_h={kept_s/3600:.2f} "
                    f"rate={rate:.1f}/s eta={eta:.0f}s "
                    f"[cpu_wh={t_wh_sum:.0f}s cpu_ws={t_ws_sum:.0f}s]",
                    flush=True,
                )

    total = len(rows)
    yield_pct = (kept / total * 100.0) if total else 0.0
    clean_hours = kept_s / 3600.0
    elapsed_total = time.monotonic() - t0
    est_usd = (elapsed_total / 3600.0) * L4_HOURLY_USD
    report = {
        "schema": "voiceai.qc_report/2",
        "run_id": run_id,
        "gpu": "L4",
        "asr_model": "faster-whisper large-v3-turbo (fp16)",
        "thresholds": {
            "min_dur_s": MIN_DUR_S,
            "max_dur_s": MAX_DUR_S,
            "max_wer_general": MAX_WER_GENERAL,
            "max_wer_short_ack_and_literal": 0.0,
            "min_wespk_normal": MIN_WESPK_NORMAL,
            "min_wespk_expressive": MIN_WESPK_EXPRESSIVE,
            "min_wespk_short_ack_lt_1p8s": MIN_WESPK_SHORT_ACK,
        },
        "total": total,
        "kept": kept,
        "rejected": total - kept,
        "yield_pct": round(yield_pct, 2),
        "raw_audio_hours": round(total_raw_s / 3600.0, 4),
        "clean_audio_hours": round(clean_hours, 4),
        "yield_gate_pass": (yield_pct >= GATE_MIN_YIELD_PCT and clean_hours >= GATE_MIN_CLEAN_HOURS),
        "missing_anchor_count": missing_anchor,
        "bucket_stats": {
            k: {**v, "yield_pct": round(v["kept"] / v["total"] * 100.0, 2) if v["total"] else 0.0}
            for k, v in sorted(bucket_stats.items())
        },
        "speaker_type_stats": {
            k: {**v, "yield_pct": round(v["kept"] / v["total"] * 100.0, 2) if v["total"] else 0.0}
            for k, v in sorted(speaker_type_stats.items())
        },
        "mean_wespk_by_bucket": {
            k: round(float(np.mean(v)), 4) for k, v in sorted(wespk_by_bucket.items()) if v
        },
        "reject_counts": dict(sorted(reject_counts.items(), key=lambda kv: -kv[1])),
        "elapsed_s": round(elapsed_total, 1),
        "est_l4_usd": round(est_usd, 3),
    }

    (qc_dir / "manifest_clean.jsonl").write_text(
        "\n".join(clean_rows) + ("\n" if clean_rows else ""), encoding="utf-8"
    )
    (qc_dir / "qc_rows.jsonl").write_text(
        "\n".join(qc_rows) + ("\n" if qc_rows else ""), encoding="utf-8"
    )
    (qc_dir / "qc_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    print(json.dumps(report, indent=2), flush=True)
    return report


# ---------------------------------------------------------------------------
# Stage 1.2: Direct-codes .pt packer on Modal L4 (zero codec round-trip!)
# ---------------------------------------------------------------------------

@app.function(
    image=train_image,
    gpu="L4",
    cpu=8.0,
    memory=16384,
    volumes={VOL_PATH: vol},
    timeout=3600,
    max_containers=1,
    scaledown_window=60,
    retries=0,
)
def pack_direct_codes_pt(run_id: str = "stage1_pilot_v1") -> dict[str, Any]:
    import os

    import numpy as np
    import soundfile as sf
    import soxr
    import torch
    from huggingface_hub import snapshot_download

    t0 = time.monotonic()
    os.environ["HF_HOME"] = f"{VOL_PATH}/hf_cache"
    mini_root = pathlib.Path(VOL_PATH) / "zonos3_mini"
    base_model = mini_root / "lm" / "zonos3_mini"
    if not (base_model / "model.pth").is_file() or not (base_model / "params.json").is_file():
        print("[pack] downloading Zyphra/ZONOS3-Mini LM + speaker_encoders + registries...", flush=True)
        snapshot_download(
            repo_id="Zyphra/ZONOS3-Mini",
            allow_patterns=["lm/zonos3_mini/*", "speaker_encoders/*", "registries/*"],
            local_dir=str(mini_root),
        )
        vol.commit()
        print(f"[pack] downloaded base Mini in {time.monotonic() - t0:.1f}s", flush=True)
    else:
        print(f"[pack] using cached base Mini at {base_model}", flush=True)

    reg_path = mini_root / "registries" / "speaker_encoder_registry.json"
    if reg_path.is_file():
        os.environ["ZONOS3_SPEAKER_ENCODER_REGISTRY"] = str(reg_path)

    sys.path.insert(0, "/opt/ZONOS3_finetuning")
    import preprocess as pp  # noqa: E402
    from zonos3.models.mect_speaker import MECTFbankSpeakerEmbedding, registry_entry  # noqa: E402

    run_dir = pathlib.Path(VOL_PATH) / "runs" / run_id
    clean_manifest = run_dir / "qc" / "manifest_clean.jsonl"
    if not clean_manifest.is_file():
        raise FileNotFoundError(f"Missing clean QC manifest: {clean_manifest}")
    rows = [json.loads(line) for line in clean_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"[pack] packing {len(rows)} clean clips from {clean_manifest}", flush=True)

    params = json.loads((base_model / "params.json").read_text(encoding="utf-8"))
    model_cfg = params.get("model", params)
    tokenizer, offset = pp.load_tokenizer(base_model, params)

    entry = registry_entry(model_cfg["speaker_embedding_codec"])
    if entry is None:
        raise RuntimeError(f"No speaker encoder registered for {model_cfg['speaker_embedding_codec']!r}")
    ckpt_rel = str(entry.get("checkpoint", ""))
    if ckpt_rel and not ckpt_rel.startswith("hf://") and not pathlib.Path(ckpt_rel).is_absolute():
        entry["checkpoint"] = str(mini_root / ckpt_rel)
    os.chdir(str(mini_root))
    speaker_encoder = MECTFbankSpeakerEmbedding(entry, device="cuda:0")
    speaker_encoder.eval()

    from concurrent.futures import ThreadPoolExecutor

    examples: list[dict[str, Any]] = []
    skipped: dict[str, int] = {}

    def skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    def _load_pack_item(r: dict[str, Any]) -> dict[str, Any]:
        text = (r.get("text") or "").strip()
        if not text:
            return {"skip": "empty_text"}
        text_norm = " ".join(text.split())
        text_ids = [t + offset for t in tokenizer.encode(text_norm, add_special_tokens=False).ids]
        if not text_ids:
            return {"skip": "empty_text_ids"}
        audio_path = run_dir / r["audio"]
        codes_path = run_dir / r["codes"]
        if not audio_path.is_file() or not codes_path.is_file():
            return {"skip": "missing_file"}
        codes = np.load(codes_path, allow_pickle=False)
        if codes.ndim != 2 or codes.shape[1] != 10 or codes.size == 0:
            return {"skip": "codes_bad_shape"}
        if int(codes.min()) < 0 or int(codes.max()) >= 4096:
            return {"skip": "codes_bad_range"}
        wav, sr = sf.read(audio_path, dtype="float32", always_2d=False)
        mono = wav.mean(axis=1).astype(np.float32) if wav.ndim == 2 else np.asarray(wav, dtype=np.float32)
        duration = mono.shape[0] / sr if sr else 0.0
        if duration < MIN_DUR_S or duration > MAX_DUR_S:
            return {"skip": "duration_out_of_bounds"}
        audio44 = soxr.resample(mono, sr, CODEC_RATE, quality="HQ") if sr != CODEC_RATE else mono
        audio44 = np.ascontiguousarray(audio44, dtype=np.float32)
        peak = float(np.max(np.abs(audio44))) if audio44.size else 0.0
        if peak > 1.0:
            audio44 = audio44 / peak
        expected_frames = math.ceil(audio44.shape[0] / FRAME_HOP)
        if abs(int(codes.shape[0]) - expected_frames) > 1:
            return {"skip": "frame_mismatch"}
        measurements = {
            "loudness": pp.integrated_loudness(mono, sr),
            "fmax": pp.bandwidth_60db(mono, sr),
            "speaking_rate": len(text_norm.encode("utf-8")) / duration,
        }
        conditions = pp.condition_buckets(measurements, params)
        return {
            "r": r,
            "audio_name": audio_path.name,
            "text": text,
            "text_norm": text_norm,
            "text_ids": text_ids,
            "codes": codes,
            "audio44": audio44,
            "duration": duration,
            "measurements": measurements,
            "conditions": conditions,
        }

    idx = 0
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=12) as pool:
        for start in range(0, len(rows), 64):
            items = list(pool.map(_load_pack_item, rows[start : start + 64]))
            for item in items:
                idx += 1
                if "skip" in item:
                    skip(item["skip"])
                    continue
                emb = speaker_encoder(torch.from_numpy(item["audio44"]), CODEC_RATE).reshape(-1).cpu().float()
                if emb.shape != (192,) or not torch.isfinite(emb).all():
                    skip("bad_embedding")
                    continue
                r = item["r"]
                examples.append(
                    {
                        "codes": torch.from_numpy(np.ascontiguousarray(item["codes"], dtype=np.int16)),
                        "text": item["text_norm"],
                        "text_raw": item["text"],
                        "text_ids": item["text_ids"],
                        "speaker": str(r.get("speaker") or "speaker"),
                        "speaker_embedding": emb,
                        "conditions": item["conditions"],
                        "measurements": item["measurements"],
                        "duration": float(item["duration"]),
                        "segment_id": len(examples),
                        "source": str(r.get("prompt_id") or item["audio_name"]),
                    }
                )
                if idx in (1, 20, 100) or idx % 1000 == 0 or idx == len(rows):
                    print(
                        f"[pack] {idx}/{len(rows)} packed={len(examples)} skipped={sum(skipped.values())} "
                        f"elapsed={time.monotonic()-t0:.1f}s",
                        flush=True,
                    )

    if not examples:
        raise RuntimeError("pack_direct_codes_pt produced 0 usable examples")

    out_path = pathlib.Path(VOL_PATH) / "processed" / f"{run_id}.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    speakers = sorted({e["speaker"] for e in examples})
    total_hours = sum(e["duration"] for e in examples) / 3600.0
    payload = {
        "examples": examples,
        "metadata": {
            "source": str(clean_manifest),
            "base_model": str(base_model),
            "audio_codec": model_cfg["audio_codec"],
            "speaker_embedding_codec": model_cfg["speaker_embedding_codec"],
            "language": "en_us",
            "normalized": False,
            "direct_codes": True,
            "sample_rate": CODEC_RATE,
            "frame_rate": CODEC_RATE / FRAME_HOP,
            "hours": total_hours,
            "speakers": len(speakers),
        },
    }
    torch.save(payload, out_path)

    # Verify reload via ZONOS3_finetuning/data.py
    import data as zdata  # noqa: E402

    tok_cfg = zdata.TokenConfig.from_params(params)
    max_seq = max(zdata.example_length(e, tok_cfg, speaker_row=True) for e in examples)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    vol.commit()

    elapsed = time.monotonic() - t0
    summary = {
        "schema": "voiceai.pack_report/1",
        "run_id": run_id,
        "pt_path": str(out_path),
        "pt_size_mb": round(size_mb, 2),
        "examples": len(examples),
        "skipped": skipped,
        "hours": round(total_hours, 4),
        "speakers": len(speakers),
        "max_seq_len": int(max_seq),
        "direct_codes": True,
        "normalized": False,
        "elapsed_s": round(elapsed, 1),
        "est_l4_usd": round((elapsed / 3600.0) * L4_HOURLY_USD, 3),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Stage 1.3: Non-Hopper A100-40GB student training
# ---------------------------------------------------------------------------

@app.function(
    image=train_image,
    gpu="A100-40GB",
    cpu=8.0,
    memory=32768,
    volumes={VOL_PATH: vol},
    timeout=7200,
    max_containers=1,
    scaledown_window=60,
    retries=0,
)
def train_student(
    run_id: str,
    pt_path: str,
    toml_text: str,
    ckpt_name: str,
) -> dict[str, Any]:
    import os

    import torch

    t0 = time.monotonic()
    cap = torch.cuda.get_device_capability(0)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[train] gpu={gpu_name} compute_capability={cap} ckpt={ckpt_name}", flush=True)
    # Council Kill-Switch #3: block Hopper sm_90 FLA Triton GDN backward bug
    if cap == (9, 0):
        raise RuntimeError(
            f"KILL-SWITCH 3: Refusing to run ZONOS3_finetuning on Hopper {gpu_name} (sm_90)!"
        )

    os.environ["HF_HOME"] = f"{VOL_PATH}/hf_cache"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    base_model = pathlib.Path(VOL_PATH) / "zonos3_mini" / "lm" / "zonos3_mini"
    if not (base_model / "model.pth").is_file():
        raise FileNotFoundError(f"Base Mini checkpoint missing: {base_model}")
    if not pathlib.Path(pt_path).is_file():
        raise FileNotFoundError(f"Dataset .pt missing: {pt_path}")

    recipe_path = pathlib.Path("/tmp/recipe.toml")
    recipe_path.write_text(toml_text, encoding="utf-8")

    run_dir = pathlib.Path(VOL_PATH) / "checkpoints" / ckpt_name
    ckpt_dir = run_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "torchrun",
        "--standalone",
        "--nproc-per-node=1",
        "/opt/ZONOS3_finetuning/finetune.py",
        "--config",
        str(recipe_path),
        "--base-model",
        str(base_model),
        "--data",
        str(pt_path),
        "--output",
        str(ckpt_dir),
    ]
    print(f"[train] cmd={' '.join(cmd)}", flush=True)

    proc = subprocess.Popen(
        cmd,
        cwd="/opt/ZONOS3_finetuning",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    nan_streak = 0
    grad_exploded = False
    tail_lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        tail_lines.append(line.rstrip())
        if len(tail_lines) > 80:
            tail_lines.pop(0)
        # Live stability monitor matching finetune.py log format
        m_loss = re.search(r"\bloss=([0-9eE.+\-naninf]+)", line)
        if m_loss:
            try:
                val = float(m_loss.group(1))
                if not math.isfinite(val):
                    nan_streak += 1
                else:
                    nan_streak = 0
            except ValueError:
                nan_streak += 1
            if nan_streak >= MAX_NAN_STREAK:
                proc.terminate()
                raise RuntimeError(f"KILL-SWITCH: {nan_streak}x consecutive NaN/Inf loss in {ckpt_name}")
        m_gn = re.search(r"\bgrad_norm=([0-9eE.+\-naninf]+)", line)
        if m_gn:
            try:
                gn = float(m_gn.group(1))
                if not math.isfinite(gn) or gn > MAX_GRAD_NORM:
                    print(f"[train] WARNING grad_norm={gn} > {MAX_GRAD_NORM}", flush=True)
                    if not math.isfinite(gn):
                        grad_exploded = True
            except ValueError:
                grad_exploded = True

    rc = proc.wait()
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"torchrun failed (rc={rc}) for {ckpt_name}; tail:\n" + "\n".join(tail_lines[-20:]))

    # Parse run_dir/metrics.jsonl (finetune.py writes to args.output.parent)
    metrics_rows: list[dict[str, Any]] = []
    metrics_path = run_dir / "metrics.jsonl"
    if metrics_path.is_file():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                metrics_rows.append(json.loads(line))
    # Verify merged artifacts exist under ckpt_dir
    model_pth = ckpt_dir / "model.pth"
    params_json = ckpt_dir / "params.json"
    tok_dir = ckpt_dir / "tokenizer"
    artifacts = {
        "model_pth": model_pth.is_file(),
        "model_pth_mb": round(model_pth.stat().st_size / (1024 * 1024), 2) if model_pth.is_file() else 0.0,
        "params_json": params_json.is_file(),
        "tokenizer_dir": tok_dir.is_dir(),
        "adapter_model_pt": (ckpt_dir / "adapter_model.pt").is_file(),
    }
    if not (artifacts["model_pth"] and artifacts["params_json"]):
        raise RuntimeError(f"Missing required merged artifacts in {ckpt_dir}: {artifacts}")

    val_points = [
        {
            "step": m.get("step"),
            "train": round(float(m["training_loss"]), 4) if m.get("training_loss") is not None else None,
            "val": round(float(m["validation_loss"]), 4),
        }
        for m in metrics_rows
        if "validation_loss" in m and m.get("validation_loss") is not None
    ]
    train_losses = [float(m["training_loss"]) for m in metrics_rows if m.get("training_loss") is not None]
    best_val = min(val_points, key=lambda x: x["val"]) if val_points else None
    step0_val = next((p["val"] for p in val_points if p.get("step") == 0), None)
    elapsed = time.monotonic() - t0
    summary = {
        "schema": "voiceai.train_report/1",
        "run_id": run_id,
        "ckpt_name": ckpt_name,
        "run_dir": str(run_dir),
        "out_dir": str(ckpt_dir),
        "gpu": gpu_name,
        "compute_capability": list(cap),
        "steps_logged": len(train_losses),
        "metrics_rows_total": len(metrics_rows),
        "step0_val_loss": step0_val,
        "first_train_loss": round(train_losses[0], 4) if train_losses else None,
        "last_train_loss": round(train_losses[-1], 4) if train_losses else None,
        "min_train_loss": round(min(train_losses), 4) if train_losses else None,
        "best_val": best_val,
        "val_curve": val_points,
        "grad_nonfinite_seen": grad_exploded,
        "artifacts": artifacts,
        "elapsed_s": round(elapsed, 1),
        "est_a100_usd": round((elapsed / 3600.0) * A100_40_HOURLY_USD, 3),
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Stage 1.4: CPU-only GGUF exporter on Modal
# ---------------------------------------------------------------------------

@app.function(
    image=convert_image,
    cpu=8.0,
    memory=16384,
    volumes={VOL_PATH: vol},
    timeout=1200,
    max_containers=1,
    scaledown_window=60,
    retries=0,
)
def export_gguf_cpu(ckpt_name: str, outtype: str = "q4_0-exp-q8_0-mix") -> dict[str, Any]:
    import hashlib
    import os
    import shutil

    t0 = time.monotonic()
    ckpt_dir = pathlib.Path(VOL_PATH) / "checkpoints" / ckpt_name / "checkpoint"
    model_pth = ckpt_dir / "model.pth"
    params_json = ckpt_dir / "params.json"
    tok_src = pathlib.Path(VOL_PATH) / "zonos3_mini" / "lm" / "zonos3_mini" / "tokenizer"
    silence_frame = (
        pathlib.Path(VOL_PATH)
        / "zonos3_mini"
        / "registries"
        / "silence_frame_opus_dual_3n_600k_sched600k_r4096_step600000.json"
    )
    phoneme_rows = (
        pathlib.Path(VOL_PATH)
        / "zonos3_mini"
        / "lm"
        / "zonos3_mini"
        / "text_rows"
        / "pause_tokens_s5000.pt"
    )
    for req in (model_pth, params_json, tok_src, silence_frame, phoneme_rows):
        if not req.exists():
            raise FileNotFoundError(f"Missing export input: {req}")

    stage_dir = pathlib.Path("/tmp/lm_export")
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(str(model_pth), str(stage_dir / "model.pth"))
    os.symlink(str(params_json), str(stage_dir / "params.json"))
    os.symlink(str(tok_src), str(stage_dir / "tokenizer"))

    out_dir = pathlib.Path(VOL_PATH) / "gguf"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_gguf = out_dir / f"{ckpt_name}-{outtype}.gguf"
    if out_gguf.exists():
        out_gguf.unlink()

    cmd = [
        sys.executable,
        "/opt/ZONOS3-Mini/tools/convert_gguf.py",
        "lm",
        str(stage_dir),
        "--outtype",
        outtype,
        "--silence-frame",
        str(silence_frame),
        "--phoneme-rows",
        str(phoneme_rows),
        "-o",
        str(out_gguf),
    ]
    print(f"[export] cmd={' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd="/opt/ZONOS3-Mini", capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout, flush=True)
    if proc.stderr:
        print(proc.stderr, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"convert_gguf.py failed (rc={proc.returncode})")
    if not out_gguf.is_file():
        raise RuntimeError(f"Expected GGUF output missing: {out_gguf}")

    h = hashlib.sha256()
    with out_gguf.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    size_mb = out_gguf.stat().st_size / (1024 * 1024)
    vol.commit()
    elapsed = time.monotonic() - t0
    summary = {
        "schema": "voiceai.gguf_export/1",
        "ckpt_name": ckpt_name,
        "outtype": outtype,
        "gguf_vol_path": f"/gguf/{out_gguf.name}",
        "gguf_size_mb": round(size_mb, 2),
        "sha256": h.hexdigest(),
        "elapsed_s": round(elapsed, 1),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Local CLI entrypoint
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main(
    action: str,
    run_id: str = "stage1_pilot_v1",
    config: str = "",
    ckpt_name: str = "",
    outtype: str = "q4_0-exp-q8_0-mix",
) -> None:
    if action == "qc":
        res = qc_stage1_gpu.remote(run_id=run_id)
    elif action == "pack":
        res = pack_direct_codes_pt.remote(run_id=run_id)
    elif action == "train":
        if not config or not ckpt_name:
            raise ValueError("--action train requires --config <toml> and --ckpt-name <name>")
        toml_text = pathlib.Path(config).read_text(encoding="utf-8")
        pt_path = f"{VOL_PATH}/processed/{run_id}.pt"
        res = train_student.remote(run_id=run_id, pt_path=pt_path, toml_text=toml_text, ckpt_name=ckpt_name)
    elif action == "export":
        if not ckpt_name:
            raise ValueError("--action export requires --ckpt-name <name>")
        res = export_gguf_cpu.remote(ckpt_name=ckpt_name, outtype=outtype)
    else:
        raise ValueError(f"Unknown --action {action!r}; expected qc|pack|train|export")
    out_dir = pathlib.Path("benchmarks/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{run_id}_{action}" + (f"_{ckpt_name}" if ckpt_name else "")
    out_file = out_dir / f"{tag}.json"
    out_file.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[local] wrote {out_file}")
