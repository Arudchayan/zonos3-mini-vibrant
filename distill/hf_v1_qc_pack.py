"""Self-contained HF Jobs L40S QC + Direct-Codes .pt Packer for ZONOS3-Mini V1.

Downloads/reads tarred shards (`v1_teacher/synth_anchors.tar` and `v1_teacher/shard_00..08.tar`)
from `${ZONOS3_STAGING_REPO}` onto local NVMe (`/tmp/v1_raw/`), then runs:

  Step A (GPU QC on L40S, 8 vCPU):
    - faster-whisper large-v3-turbo (CUDA fp16, num_workers=6) + WeSpeaker ResNet34 ONNX (CPU, 1 thread/call)
    - Strict per-bucket gates: short_ack <= 2.2s (others <= 25.0s), min 0.35s, peak in [0.001, 0.999),
      |dc| < 0.01, valid raw int16[F,10] codes, missing-anchor reject, WER 0.0 (short_ack/literal_negative)
      or <= 0.05 (others), tag_leak/drop/literal checks, WeSpk floors 0.45 / 0.60 / 0.65.
    - Hard yield gate: yield_pct >= 55.0 and clean_audio_hours >= 18.0.

  Step B (Direct-Codes .pt Pack + short_ack Tail-Trim + 2x Upsampling):
    - Trims trailing dead silence (<-50 dBFS RMS) on every kept short_ack clip to
      `keep_f = min(codes.shape[0], max(6, last_voiced_f + 2))` (slicing both codes and audio44).
    - Packs `v1_expansion.pt` (all kept clips + 2nd copy of every kept short_ack with fresh segment_id).
    - Packs `v1_polish_eoa.pt` (50% trimmed short_ack <=2500, 30% adversarial <=1500,
      10% expressive <=500, 10% literal_negative <=500; seed 20261226).
    - Verifies both .pt files via ZONOS3_finetuning/data.py.

Uploads `v1/v1_qc_report.json`, `v1/v1_pack_report.json`, `v1/v1_expansion.pt`, `v1/v1_polish_eoa.pt`
to `${ZONOS3_STAGING_REPO}`.

Local validation (zero spend):
    python -m py_compile distill/hf_v1_qc_pack.py
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import gc
import glob
import json
import math
import os
import pathlib
import random
import re
import site
import sys
import tarfile
import time
from collections import Counter
from typing import Any

STAGING_REPO = os.environ.get("ZONOS3_STAGING_REPO", "")
MINI_REPO = "Zyphra/ZONOS3-Mini"
L40S_HOURLY_USD = 1.80

# QC thresholds
MIN_DUR_S = 0.35
MAX_DUR_S = 25.0
MAX_DUR_SHORT_ACK_S = 2.2
MAX_WER_GENERAL = 0.05
MIN_WESPK_NORMAL = 0.65
MIN_WESPK_EXPRESSIVE = 0.60
MIN_WESPK_SHORT_ACK = 0.45
SHORT_ACK_DUR_CUTOFF_S = 1.8
FRAME_HOP = 2940
CODEC_RATE = 44100

# short_ack dead-silence tail trim (-50 dBFS frame RMS)
SILENCE_RMS_THRESH = 10.0 ** (-50.0 / 20.0)
SHORT_ACK_MIN_KEEP_FRAMES = 6

# V1 yield gate
GATE_MIN_YIELD_PCT = 55.0
GATE_MIN_CLEAN_HOURS = 18.0

# Stage 2B polish dataset caps (seed 20261226)
POLISH_SEED = 20261226
POLISH_CAPS = {
    "short_ack": 2500,
    "adversarial": 1500,
    "expressive": 500,
    "literal_negative": 500,
}

# ---------------------------------------------------------------------------
# Pure text/QC helpers (matched to modal_stage1_pipeline.py & eval_v1_metrics.py)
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
    missing_anchor: bool,
    asr_checked: bool = True,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    bucket = row.get("bucket", "neutral")
    if row.get("empty"):
        reasons.append("teacher_empty")
    if row.get("runaway"):
        reasons.append("teacher_runaway")
    if duration_s < MIN_DUR_S or peak < 0.001:
        reasons.append("empty_or_too_short")
    max_dur = MAX_DUR_SHORT_ACK_S if bucket == "short_ack" else MAX_DUR_S
    if duration_s > max_dur:
        reasons.append("too_long_short_ack" if bucket == "short_ack" else "too_long_runaway")
    if peak >= 0.999:
        reasons.append("clipped")
    if abs(dc_offset) >= 0.01:
        reasons.append("dc_offset")
    if not codes_ok:
        reasons.append(codes_err or "codes_invalid")
    if missing_anchor:
        reasons.append("missing_anchor")

    wer_limit = 0.0 if bucket in ("short_ack", "literal_negative") else MAX_WER_GENERAL
    if asr_checked and wer_w > wer_limit:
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


def trim_short_ack_tail(
    codes: Any,
    audio44: Any,
    *,
    frame_hop: int = FRAME_HOP,
    rms_thresh: float = SILENCE_RMS_THRESH,
    min_keep_frames: int = SHORT_ACK_MIN_KEEP_FRAMES,
) -> tuple[Any, Any, int]:
    """Trim trailing dead silence (<-50 dBFS frame RMS) on a short_ack clip.

    Returns (trimmed_codes, trimmed_audio44, frames_trimmed).
    """
    import numpy as np

    orig_f = int(codes.shape[0])
    n_audio_f = int(math.ceil(audio44.shape[0] / frame_hop)) if audio44.size else 0
    scan_f = min(orig_f, n_audio_f)
    if scan_f <= min_keep_frames:
        return codes, audio44, 0

    last_voiced_f = -1
    for f in range(scan_f):
        s0 = f * frame_hop
        s1 = min(int(audio44.shape[0]), s0 + frame_hop)
        if s1 <= s0:
            continue
        chunk = audio44[s0:s1]
        rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))
        if rms >= rms_thresh:
            last_voiced_f = f

    if last_voiced_f < 0:
        return codes, audio44, 0

    keep_f = min(orig_f, max(min_keep_frames, last_voiced_f + 2))
    if keep_f >= orig_f:
        return codes, audio44, 0

    trimmed_codes = np.ascontiguousarray(codes[:keep_f])
    keep_samples = min(int(audio44.shape[0]), keep_f * frame_hop)
    trimmed_audio = np.ascontiguousarray(audio44[:keep_samples], dtype=np.float32)
    return trimmed_codes, trimmed_audio, orig_f - keep_f


def _upload_file(api: Any, local_path: pathlib.Path, remote_path: str, msg: str) -> None:
    for attempt in range(4):
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=remote_path,
                repo_id=STAGING_REPO,
                repo_type="dataset",
                commit_message=msg,
            )
            print(f"[upload] COMMITTED {remote_path} ({local_path.stat().st_size / (1024*1024):.2f} MB)", flush=True)
            return
        except Exception as exc:
            print(f"[upload] retry {attempt+1}/4 for {remote_path}: {exc}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Failed to upload {remote_path} after 4 attempts")


def _extract_raw_shards(staging: pathlib.Path, raw_root: pathlib.Path, api: Any, token: str) -> tuple[pathlib.Path, list[dict[str, Any]], list[str]]:
    """Extract synth_anchors.tar and all available v1_teacher/shard_XX.tar to local NVMe."""
    from huggingface_hub import hf_hub_download

    raw_root.mkdir(parents=True, exist_ok=True)
    anc_dir = raw_root / "synth_anchors"
    anc_dir.mkdir(parents=True, exist_ok=True)

    def _get_tar(rel: str) -> pathlib.Path:
        mounted = staging / rel
        if mounted.is_file():
            return mounted
        print(f"[extract] downloading {rel} via hf_hub_download...", flush=True)
        return pathlib.Path(
            hf_hub_download(repo_id=STAGING_REPO, filename=rel, repo_type="dataset", token=token)
        )

    t0 = time.monotonic()
    anc_tar = _get_tar("v1_teacher/synth_anchors.tar")
    with tarfile.open(anc_tar, "r") as tf:
        tf.extractall(anc_dir)
    n_anc = len(list(anc_dir.glob("*.wav")))
    print(f"[extract] synth_anchors: {n_anc} wavs in {time.monotonic() - t0:.1f}s", flush=True)

    remote_files = set(api.list_repo_files(repo_id=STAGING_REPO, repo_type="dataset"))
    shard_rels = sorted(
        f for f in remote_files if re.match(r"^v1_teacher/shard_\d{2}\.tar$", f)
    )
    if not shard_rels:
        raise RuntimeError("No v1_teacher/shard_XX.tar files found in staging repo!")
    print(f"[extract] found {len(shard_rels)} shards: {shard_rels}", flush=True)

    rows: list[dict[str, Any]] = []
    shard_names: list[str] = []
    for srel in shard_rels:
        sname = pathlib.Path(srel).stem
        shard_names.append(sname)
        sdir = raw_root / sname
        sdir.mkdir(parents=True, exist_ok=True)
        t_s = time.monotonic()
        star = _get_tar(srel)
        with tarfile.open(star, "r") as tf:
            tf.extractall(sdir)
        mpath = sdir / "manifest_raw.jsonl"
        if not mpath.is_file():
            raise FileNotFoundError(f"Missing manifest_raw.jsonl in {sdir}")
        count = 0
        for line in mpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            r["shard"] = sname
            if r.get("audio"):
                r["audio"] = f"{sname}/{r['audio']}"
            if r.get("codes"):
                r["codes"] = f"{sname}/{r['codes']}"
            rows.append(r)
            count += 1
        print(f"[extract] {sname}: {count} rows in {time.monotonic() - t_s:.1f}s", flush=True)

    print(f"[extract] TOTAL {len(rows)} rows across {len(shard_names)} shards in {time.monotonic() - t0:.1f}s", flush=True)
    return anc_dir, rows, shard_names


def run_qc(
    raw_root: pathlib.Path,
    staging: pathlib.Path,
    anc_dir: pathlib.Path,
    rows: list[dict[str, Any]],
    shard_names: list[str],
    out_dir: pathlib.Path,
    whisper_workers: int,
) -> tuple[pathlib.Path, dict[str, Any]]:
    import numpy as np
    import onnxruntime as ort
    import soundfile as sf
    import torch
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly

    t0 = time.monotonic()
    _preload_nvidia_libs()
    out_dir.mkdir(parents=True, exist_ok=True)

    wespk_path = staging / "eval" / "wespeaker.onnx"
    if not wespk_path.is_file():
        raise FileNotFoundError(f"Missing WeSpeaker ONNX: {wespk_path}")
    print(f"[qc] starting GPU QC on {len(rows)} rows; gpu={torch.cuda.get_device_name(0)} whisper_workers={whisper_workers}", flush=True)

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

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    ort_sess = ort.InferenceSession(str(wespk_path), sess_options=so, providers=["CPUExecutionProvider"])
    in_name = ort_sess.get_inputs()[0].name
    out_name = ort_sess.get_outputs()[0].name

    def embed_audio(audio: np.ndarray, sr: int) -> np.ndarray:
        feats = kaldi_fbank_80(audio, sr=sr)
        return np.asarray(ort_sess.run([out_name], {in_name: feats[None, :, :]})[0][0], dtype=np.float32)

    anchor_embs: dict[str, np.ndarray] = {}
    for ref_wav in sorted((staging / "refs").glob("*.wav")):
        a, sr = sf.read(ref_wav, dtype="float32", always_2d=False)
        if a.ndim == 2:
            a = a.mean(axis=1)
        anchor_embs[ref_wav.stem] = embed_audio(a, sr)
    for swav in sorted(anc_dir.glob("*.wav")):
        a, sr = sf.read(swav, dtype="float32", always_2d=False)
        if a.ndim == 2:
            a = a.mean(axis=1)
        anchor_embs[swav.stem] = embed_audio(a, sr)
    print(f"[qc] loaded {len(anchor_embs)} speaker anchors", flush=True)

    whisper_cache = pathlib.Path("/tmp/hf_cache/whisper")
    whisper_cache.mkdir(parents=True, exist_ok=True)
    t_load = time.monotonic()
    whisper = WhisperModel(
        "large-v3-turbo",
        device="cuda",
        compute_type="float16",
        num_workers=whisper_workers,
        download_root=str(whisper_cache),
    )
    print(f"[qc] loaded Whisper large-v3-turbo CUDA fp16 (num_workers={whisper_workers}) in {time.monotonic() - t_load:.1f}s", flush=True)

    def _process_clip(r: dict[str, Any]) -> dict[str, Any]:
        audio_path = raw_root / r["audio"]
        codes_name = r.get("codes")
        codes_path = (raw_root / codes_name) if codes_name else None
        if not audio_path.is_file():
            return {"row": r, "missing_audio": True}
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

        bucket = r.get("bucket", "neutral")
        max_dur = MAX_DUR_SHORT_ACK_S if bucket == "short_ack" else MAX_DUR_S
        voice = r.get("voice", "")
        missing_anc = voice not in anchor_embs
        pre_fail = (
            bool(r.get("empty"))
            or bool(r.get("runaway"))
            or dur < MIN_DUR_S
            or dur > max_dur
            or peak < 0.001
            or not codes_ok
            or missing_anc
        )
        hyp_w = ""
        wer_w = 1.0
        tag_leak = False
        drop = False
        literal_ok: bool | None = None
        wespk_val: float | None = None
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
            t_s = time.monotonic()
            emb = embed_audio(x16, 16000)
            t_ws = time.monotonic() - t_s
            wespk_val = round(cos_sim(emb, anchor_embs[voice]), 4)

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
            missing_anchor=missing_anc,
            asr_checked=not pre_fail,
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

    clean_rows: list[str] = []
    reject_counts: dict[str, int] = {}
    bucket_stats: dict[str, dict[str, int]] = {}
    speaker_type_stats: dict[str, dict[str, int]] = {}
    wespk_by_bucket: dict[str, list[float]] = {}
    missing_anchor_voices: set[str] = set()
    kept = 0
    kept_s = 0.0
    total_raw_s = 0.0
    missing_anchor_count = 0
    t_wh_sum = 0.0
    t_ws_sum = 0.0

    t_loop = time.monotonic()
    idx = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(8, whisper_workers + 2)) as pool:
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
                continue

            dur = item["dur"]
            total_raw_s += dur
            t_wh_sum += item["t_wh"]
            t_ws_sum += item["t_ws"]
            if item["missing_anc"]:
                missing_anchor_count += 1
                missing_anchor_voices.add(str(r.get("voice", "")))
            if item["wespk_val"] is not None:
                wespk_by_bucket.setdefault(bucket, []).append(item["wespk_val"])

            if item["ok"]:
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
                for rs in item["reasons"]:
                    base = rs.split("(", 1)[0]
                    reject_counts[base] = reject_counts.get(base, 0) + 1

            if idx in (1, 50, 250) or idx % 1000 == 0 or idx == len(rows):
                el = max(1e-6, time.monotonic() - t_loop)
                rate = idx / el
                eta = (len(rows) - idx) / max(1e-6, rate)
                print(
                    f"[qc] {idx}/{len(rows)} kept={kept} ({kept/idx*100:.1f}%) clean_h={kept_s/3600:.2f} "
                    f"rate={rate:.1f}/s eta={eta:.0f}s [cpu_wh={t_wh_sum:.0f}s cpu_ws={t_ws_sum:.0f}s]",
                    flush=True,
                )

    del whisper
    gc.collect()
    torch.cuda.empty_cache()

    total = len(rows)
    yield_pct = (kept / total * 100.0) if total else 0.0
    clean_hours = kept_s / 3600.0
    elapsed_total = time.monotonic() - t0
    report = {
        "schema": "voiceai.qc_report/3",
        "run_id": "v1_expansion",
        "gpu": torch.cuda.get_device_name(0),
        "shards": shard_names,
        "asr_model": f"faster-whisper large-v3-turbo (fp16, num_workers={whisper_workers})",
        "anchors_loaded": len(anchor_embs),
        "thresholds": {
            "min_dur_s": MIN_DUR_S,
            "max_dur_s": MAX_DUR_S,
            "max_dur_short_ack_s": MAX_DUR_SHORT_ACK_S,
            "max_wer_general": MAX_WER_GENERAL,
            "max_wer_short_ack_and_literal": 0.0,
            "min_wespk_normal": MIN_WESPK_NORMAL,
            "min_wespk_expressive": MIN_WESPK_EXPRESSIVE,
            "min_wespk_short_ack_lt_1p8s": MIN_WESPK_SHORT_ACK,
            "reject_missing_anchor": True,
        },
        "total": total,
        "kept": kept,
        "rejected": total - kept,
        "yield_pct": round(yield_pct, 2),
        "raw_audio_hours": round(total_raw_s / 3600.0, 4),
        "clean_audio_hours": round(clean_hours, 4),
        "yield_gate_pass": (yield_pct >= GATE_MIN_YIELD_PCT and clean_hours >= GATE_MIN_CLEAN_HOURS),
        "missing_anchor_count": missing_anchor_count,
        "missing_anchor_voices": sorted(missing_anchor_voices),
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
        "est_l40s_usd": round((elapsed_total / 3600.0) * L40S_HOURLY_USD, 3),
    }
    clean_manifest = out_dir / "manifest_clean.jsonl"
    clean_manifest.write_text("\n".join(clean_rows) + ("\n" if clean_rows else ""), encoding="utf-8")
    (out_dir / "v1_qc_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return clean_manifest, report


def run_pack(
    raw_root: pathlib.Path,
    clean_manifest: pathlib.Path,
    out_dir: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path, dict[str, Any]]:
    import numpy as np
    import soundfile as sf
    import soxr
    import torch
    from huggingface_hub import snapshot_download

    t0 = time.monotonic()
    mini_root = pathlib.Path("/tmp/zonos3_mini")
    base_model = mini_root / "lm" / "zonos3_mini"
    if not (base_model / "model.pth").is_file() or not (base_model / "params.json").is_file():
        print("[pack] downloading Zyphra/ZONOS3-Mini LM + speaker_encoders + registries...", flush=True)
        snapshot_download(
            repo_id=MINI_REPO,
            allow_patterns=["lm/zonos3_mini/*", "speaker_encoders/*", "registries/*"],
            local_dir=str(mini_root),
        )
        print(f"[pack] downloaded base Mini in {time.monotonic() - t0:.1f}s", flush=True)

    reg_path = mini_root / "registries" / "speaker_encoder_registry.json"
    if reg_path.is_file():
        os.environ["ZONOS3_SPEAKER_ENCODER_REGISTRY"] = str(reg_path)

    sys.path.insert(0, "/opt/ZONOS3_finetuning")
    import data as zdata  # noqa: E402
    import preprocess as pp  # noqa: E402
    from zonos3.models.mect_speaker import MECTFbankSpeakerEmbedding, registry_entry  # noqa: E402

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

    base_examples: list[dict[str, Any]] = []
    base_buckets: list[str] = []
    skipped: dict[str, int] = {}
    sa_frames_trimmed: list[int] = []
    sa_orig_frames: list[int] = []
    sa_trimmed_durs: list[float] = []

    def skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    def _load_item(r: dict[str, Any]) -> dict[str, Any]:
        text = (r.get("text") or "").strip()
        if not text:
            return {"skip": "empty_text"}
        text_norm = " ".join(text.split())
        text_ids = [t + offset for t in tokenizer.encode(text_norm, add_special_tokens=False).ids]
        if not text_ids:
            return {"skip": "empty_text_ids"}
        audio_path = raw_root / r["audio"]
        codes_path = raw_root / r["codes"]
        if not audio_path.is_file() or not codes_path.is_file():
            return {"skip": "missing_file"}
        codes = np.load(codes_path, allow_pickle=False)
        if codes.ndim != 2 or codes.shape[1] != 10 or codes.size == 0:
            return {"skip": "codes_bad_shape"}
        if int(codes.min()) < 0 or int(codes.max()) >= 4096:
            return {"skip": "codes_bad_range"}
        wav, sr = sf.read(audio_path, dtype="float32", always_2d=False)
        mono = wav.mean(axis=1).astype(np.float32) if wav.ndim == 2 else np.asarray(wav, dtype=np.float32)
        orig_dur = mono.shape[0] / sr if sr else 0.0
        bucket = str(r.get("bucket", "neutral"))
        max_dur = MAX_DUR_SHORT_ACK_S if bucket == "short_ack" else MAX_DUR_S
        if orig_dur < MIN_DUR_S or orig_dur > max_dur:
            return {"skip": "duration_out_of_bounds"}
        audio44 = soxr.resample(mono, sr, CODEC_RATE, quality="HQ") if sr != CODEC_RATE else mono
        audio44 = np.ascontiguousarray(audio44, dtype=np.float32)
        peak = float(np.max(np.abs(audio44))) if audio44.size else 0.0
        if peak > 1.0:
            audio44 = audio44 / peak
        expected_frames = math.ceil(audio44.shape[0] / FRAME_HOP)
        if abs(int(codes.shape[0]) - expected_frames) > 1:
            return {"skip": "frame_mismatch"}

        orig_f = int(codes.shape[0])
        frames_trimmed = 0
        if bucket == "short_ack":
            codes, audio44, frames_trimmed = trim_short_ack_tail(codes, audio44)

        duration = audio44.shape[0] / float(CODEC_RATE)
        if duration < 0.25:
            return {"skip": "duration_after_trim_too_short"}

        measurements = {
            "loudness": pp.integrated_loudness(audio44, CODEC_RATE),
            "fmax": pp.bandwidth_60db(audio44, CODEC_RATE),
            "speaking_rate": len(text_norm.encode("utf-8")) / duration,
        }
        conditions = pp.condition_buckets(measurements, params)
        return {
            "r": r,
            "bucket": bucket,
            "audio_name": audio_path.name,
            "text": text,
            "text_norm": text_norm,
            "text_ids": text_ids,
            "codes": codes,
            "audio44": audio44,
            "duration": duration,
            "orig_f": orig_f,
            "frames_trimmed": frames_trimmed,
            "measurements": measurements,
            "conditions": conditions,
        }

    idx = 0
    with torch.inference_mode(), concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(rows), 64):
            items = list(pool.map(_load_item, rows[start : start + 64]))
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
                bucket = item["bucket"]
                if bucket == "short_ack":
                    sa_orig_frames.append(item["orig_f"])
                    sa_frames_trimmed.append(item["frames_trimmed"])
                    sa_trimmed_durs.append(item["duration"])
                base_examples.append(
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
                        "segment_id": len(base_examples),
                        "source": str(r.get("prompt_id") or item["audio_name"]),
                    }
                )
                base_buckets.append(bucket)
                if idx in (1, 50, 250) or idx % 2000 == 0 or idx == len(rows):
                    print(
                        f"[pack] {idx}/{len(rows)} packed={len(base_examples)} skipped={sum(skipped.values())} "
                        f"elapsed={time.monotonic()-t0:.1f}s",
                        flush=True,
                    )

    if not base_examples:
        raise RuntimeError("run_pack produced 0 usable examples")

    # Build v1_expansion.pt: all kept clips + 2nd copy of every kept short_ack with fresh segment_id
    exp_examples: list[dict[str, Any]] = []
    exp_bucket_counts: dict[str, int] = {}
    for ex, bk in zip(base_examples, base_buckets):
        ex["segment_id"] = len(exp_examples)
        exp_examples.append(ex)
        exp_bucket_counts[bk] = exp_bucket_counts.get(bk, 0) + 1
    sa_upsampled_added = 0
    for ex, bk in zip(base_examples, base_buckets):
        if bk == "short_ack":
            dup = {
                **ex,
                "codes": ex["codes"].clone(),
                "speaker_embedding": ex["speaker_embedding"].clone(),
                "segment_id": len(exp_examples),
                "source": f"{ex['source']}#dup2",
            }
            exp_examples.append(dup)
            exp_bucket_counts[bk] = exp_bucket_counts.get(bk, 0) + 1
            sa_upsampled_added += 1

    # Build v1_polish_eoa.pt: deterministic stratified subset (50% short_ack, 30% adv, 10% exp, 10% lit)
    rng = random.Random(POLISH_SEED)
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    for ex, bk in zip(base_examples, base_buckets):
        by_bucket.setdefault(bk, []).append(ex)
    polish_examples: list[dict[str, Any]] = []
    polish_bucket_counts: dict[str, int] = {}
    for bk, cap in POLISH_CAPS.items():
        pool_bk = list(by_bucket.get(bk, []))
        rng.shuffle(pool_bk)
        chosen = pool_bk[:cap]
        polish_bucket_counts[bk] = len(chosen)
        for ex in chosen:
            polish_examples.append(
                {
                    **ex,
                    "codes": ex["codes"].clone(),
                    "speaker_embedding": ex["speaker_embedding"].clone(),
                    "segment_id": len(polish_examples),
                }
            )
    rng.shuffle(polish_examples)
    for i, ex in enumerate(polish_examples):
        ex["segment_id"] = i

    def _save_and_verify(exs: list[dict[str, Any]], path: pathlib.Path, tag: str) -> dict[str, Any]:
        speakers = sorted({e["speaker"] for e in exs})
        hours = sum(e["duration"] for e in exs) / 3600.0
        payload = {
            "examples": exs,
            "metadata": {
                "source": str(clean_manifest),
                "tag": tag,
                "base_model": str(base_model),
                "audio_codec": model_cfg["audio_codec"],
                "speaker_embedding_codec": model_cfg["speaker_embedding_codec"],
                "language": "en_us",
                "normalized": False,
                "direct_codes": True,
                "short_ack_tail_trimmed": True,
                "sample_rate": CODEC_RATE,
                "frame_rate": CODEC_RATE / FRAME_HOP,
                "hours": hours,
                "speakers": len(speakers),
            },
        }
        torch.save(payload, path)
        tok_cfg = zdata.TokenConfig.from_params(params)
        max_seq = max(zdata.example_length(e, tok_cfg, speaker_row=True) for e in exs)
        reloaded = torch.load(path, map_location="cpu", weights_only=False)
        assert len(reloaded["examples"]) == len(exs), f"Reload count mismatch for {path}"
        return {
            "filename": path.name,
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "examples": len(exs),
            "hours": round(hours, 4),
            "speakers": len(speakers),
            "max_seq_len": int(max_seq),
        }

    exp_pt = out_dir / "v1_expansion.pt"
    pol_pt = out_dir / "v1_polish_eoa.pt"
    exp_stats = _save_and_verify(exp_examples, exp_pt, "v1_expansion_2x_short_ack")
    pol_stats = _save_and_verify(polish_examples, pol_pt, "v1_polish_eoa")

    elapsed = time.monotonic() - t0
    report = {
        "schema": "voiceai.pack_report/2",
        "run_id": "v1_expansion",
        "base_examples": len(base_examples),
        "skipped": skipped,
        "base_bucket_counts": dict(sorted({k: len(v) for k, v in by_bucket.items()}.items())),
        "short_ack_tail_trim": {
            "threshold_dbfs": -50.0,
            "formula": "keep_f = min(codes.shape[0], max(6, last_voiced_f + 2))",
            "short_ack_count": len(sa_frames_trimmed),
            "short_ack_orig_frames_mean": round(float(np.mean(sa_orig_frames)), 3) if sa_orig_frames else 0.0,
            "short_ack_frames_trimmed_mean": round(float(np.mean(sa_frames_trimmed)), 3) if sa_frames_trimmed else 0.0,
            "short_ack_frames_trimmed_max": int(max(sa_frames_trimmed)) if sa_frames_trimmed else 0,
            "short_ack_clips_trimmed": sum(1 for x in sa_frames_trimmed if x > 0),
            "short_ack_trimmed_dur_mean_s": round(float(np.mean(sa_trimmed_durs)), 4) if sa_trimmed_durs else 0.0,
        },
        "v1_expansion": {
            **exp_stats,
            "short_ack_upsampled_added": sa_upsampled_added,
            "bucket_counts": dict(sorted(exp_bucket_counts.items())),
        },
        "v1_polish_eoa": {
            **pol_stats,
            "seed": POLISH_SEED,
            "bucket_counts": dict(sorted(polish_bucket_counts.items())),
        },
        "direct_codes": True,
        "normalized": False,
        "elapsed_s": round(elapsed, 1),
        "est_l40s_usd": round((elapsed / 3600.0) * L40S_HOURLY_USD, 3),
    }
    (out_dir / "v1_pack_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return exp_pt, pol_pt, report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--staging-dir", default="/staging")
    p.add_argument("--whisper-workers", type=int, default=6)
    p.add_argument("--skip-gate-check", action="store_true")
    args = p.parse_args()

    from huggingface_hub import HfApi

    t_boot = time.monotonic()
    token = os.environ.get("HF_TOKEN") or None
    if not token:
        raise RuntimeError("HF_TOKEN secret is required to upload outputs to private repo.")
    api = HfApi(token=token)
    staging = pathlib.Path(args.staging_dir)
    raw_root = pathlib.Path("/tmp/v1_raw")
    out_dir = pathlib.Path("/tmp/v1_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    anc_dir, rows, shard_names = _extract_raw_shards(staging, raw_root, api, token)
    clean_manifest, qc_report = run_qc(raw_root, staging, anc_dir, rows, shard_names, out_dir, args.whisper_workers)
    _upload_file(api, out_dir / "v1_qc_report.json", "v1/v1_qc_report.json", "upload v1_qc_report.json")

    if not qc_report["yield_gate_pass"] and not args.skip_gate_check:
        raise RuntimeError(
            f"QC YIELD GATE FAILED: yield_pct={qc_report['yield_pct']}% (min {GATE_MIN_YIELD_PCT}%), "
            f"clean_audio_hours={qc_report['clean_audio_hours']}h (min {GATE_MIN_CLEAN_HOURS}h)"
        )

    exp_pt, pol_pt, pack_report = run_pack(raw_root, clean_manifest, out_dir)
    _upload_file(api, out_dir / "v1_pack_report.json", "v1/v1_pack_report.json", "upload v1_pack_report.json")
    _upload_file(api, exp_pt, "v1/v1_expansion.pt", "upload v1_expansion.pt")
    _upload_file(api, pol_pt, "v1/v1_polish_eoa.pt", "upload v1_polish_eoa.pt")

    elapsed = time.monotonic() - t_boot
    print(
        f"[hf-qc-pack] ALL DONE in {elapsed:.1f}s (est L40S ${(elapsed/3600.0)*L40S_HOURLY_USD:.2f}) "
        f"kept={qc_report['kept']}/{qc_report['total']} ({qc_report['yield_pct']}%) "
        f"clean_h={qc_report['clean_audio_hours']}h "
        f"sa_trimmed_mean={pack_report['short_ack_tail_trim']['short_ack_frames_trimmed_mean']}f",
        flush=True,
    )


if __name__ == "__main__":
    main()
