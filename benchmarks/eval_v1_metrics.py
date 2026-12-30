"""Reusable offline metrics and verifiers for benchmarks/bench_eval_v1.py.

Includes:
- Pure NumPy/SciPy Kaldi-compatible 80-dim Fbank + WeSpeaker ResNet34 ONNX verifier
- MECT speaker similarity wrapper (spk-encoder-cli.exe)
- Local offline faster-whisper ASR wrapper
- Deterministic tag-leak, literal-word retention, clause/repeat drop, LUFS, and breath-floor metrics
"""
from __future__ import annotations

import math
import os
import pathlib
import re
import subprocess
import tempfile
from collections import Counter
from typing import Any

import numpy as np
import onnxruntime as ort
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import resample_poly

from utils import normalize_text

DEFAULT_WESPEAKER_ONNX = pathlib.Path(
    r"E:\C-overflow\voiceai-bench\models\eval\wespeaker_en_voxceleb_resnet34.onnx"
)
DEFAULT_WHISPER_DIR = pathlib.Path(
    r"C:\Users\DELL\.codex\visualizations\2026\12\24\01a2a8ea-1c71-7953-92ef-3f021aa32d51\whisper-public-small-en"
)
DEFAULT_SPK_CLI = pathlib.Path(
    r"E:\C-overflow\zonos3-mini\servers\ggml\build\spk-encoder-cli.exe"
)
DEFAULT_SPK_GGUF = pathlib.Path(
    r"E:\C-overflow\voiceai-bench\models\zonos3-mini\gguf\spk-encoder.gguf"
)

_NON_WORD_TOKENS = re.compile(r"[^a-z0-9]+")
_PAUSE_TAG_RE = re.compile(r"^\s*pause\s*:", re.I)
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "for", "with",
        "very", "almost", "really", "just", "bit",
    }
)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if orig_sr == target_sr or arr.size == 0:
        return arr
    g = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    return np.asarray(resample_poly(arr, up, down), dtype=np.float32)


def _hz_to_mel_kaldi(hz: np.ndarray | float) -> np.ndarray | float:
    return 1127.0 * np.log(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz_kaldi(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (np.exp(np.asarray(mel, dtype=np.float64) / 1127.0) - 1.0)


def _kaldi_mel_filterbank(
    sr: int = 16000,
    n_fft: int = 512,
    n_mels: int = 80,
    low_freq: float = 20.0,
    high_freq: float = 7600.0,
) -> np.ndarray:
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float64)
    low_mel = float(_hz_to_mel_kaldi(low_freq))
    high_mel = float(_hz_to_mel_kaldi(high_freq))
    mels = np.linspace(low_mel, high_mel, n_mels + 2, dtype=np.float64)
    hz = _mel_to_hz_kaldi(mels)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(n_mels):
        left, center, right = hz[m], hz[m + 1], hz[m + 2]
        if center > left:
            up = (fft_freqs - left) / (center - left)
        else:
            up = np.zeros_like(fft_freqs)
        if right > center:
            down = (right - fft_freqs) / (right - center)
        else:
            down = np.zeros_like(fft_freqs)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb


_FBANK_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def kaldi_fbank_80(audio_16k: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Compute Kaldi-compatible 80-dim log-Mel Fbank with CMN for WeSpeaker ONNX."""
    x = np.asarray(audio_16k, dtype=np.float64).reshape(-1)
    if sr != 16000:
        x = resample_audio(x.astype(np.float32), sr, 16000).astype(np.float64)
        sr = 16000
    # Match Kaldi waveform scale (int16 range) so pre-emphasis & log energy match training.
    x = np.clip(x, -1.0, 1.0) * 32768.0
    frame_len = 400  # 25 ms @ 16 kHz
    frame_hop = 160  # 10 ms @ 16 kHz
    n_fft = 512
    if x.size < frame_len:
        x = np.pad(x, (0, frame_len - x.size))
    n_frames = 1 + (x.size - frame_len) // frame_hop
    idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * frame_hop)[:, None]
    frames = x[idx].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    # Pre-emphasis (0.97)
    pre = np.empty_like(frames)
    pre[:, 0] = frames[:, 0] * (1.0 - 0.97)
    pre[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]
    # Povey window (Hann^0.85)
    window = np.hanning(frame_len) ** 0.85
    pre *= window[None, :]
    spec = np.fft.rfft(pre, n=n_fft, axis=1)
    power = (spec.real ** 2) + (spec.imag ** 2)
    key = (sr, n_fft, 80)
    fb = _FBANK_CACHE.get(key)
    if fb is None:
        fb = _kaldi_mel_filterbank(sr=sr, n_fft=n_fft, n_mels=80)
        _FBANK_CACHE[key] = fb
    mel_energy = np.maximum(power @ fb.T, np.finfo(np.float64).eps)
    feats = np.log(mel_energy)
    # Per-utterance cepstral mean normalization (expected by WeSpeaker VoxCeleb ONNX).
    feats -= feats.mean(axis=0, keepdims=True)
    return feats.astype(np.float32)


class WeSpeakerVerifier:
    """Independent cross-engine 256-d speaker embedding verifier (Apache-2.0 ONNX)."""

    def __init__(self, model_path: pathlib.Path = DEFAULT_WESPEAKER_ONNX) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"WeSpeaker ONNX model not found: {model_path}")
        self.model_path = model_path
        self._sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self._in_name = self._sess.get_inputs()[0].name
        self._out_name = self._sess.get_outputs()[0].name

    def embed(self, audio: np.ndarray, sr: int) -> np.ndarray:
        feats = kaldi_fbank_80(audio, sr=sr)
        out = self._sess.run([self._out_name], {self._in_name: feats[None, :, :]})[0]
        return np.asarray(out[0], dtype=np.float32)

    def embed_file(self, path: pathlib.Path) -> np.ndarray:
        audio, sr = sf.read(path, dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        return self.embed(audio, sr)


class MectVerifier:
    """In-family ZONOS3-Mini 192-d MECT speaker verifier via spk-encoder-cli.exe."""

    def __init__(
        self,
        cli_path: pathlib.Path = DEFAULT_SPK_CLI,
        gguf_path: pathlib.Path = DEFAULT_SPK_GGUF,
    ) -> None:
        if not cli_path.is_file() or not gguf_path.is_file():
            raise FileNotFoundError(f"MECT encoder missing: {cli_path} / {gguf_path}")
        self.cli_path = cli_path
        self.gguf_path = gguf_path

    def embed_file(self, audio_path: pathlib.Path) -> np.ndarray:
        with tempfile.TemporaryDirectory(prefix="mect_") as td:
            out_npy = pathlib.Path(td) / "emb.npy"
            env = os.environ.copy()
            dll_dir = self.cli_path.parent / "bin"
            if dll_dir.is_dir():
                env["PATH"] = str(dll_dir) + os.pathsep + env.get("PATH", "")
            proc = subprocess.run(
                [str(self.cli_path), str(self.gguf_path), "--audio", str(audio_path), str(out_npy), "--cpu"],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode != 0 or not out_npy.is_file():
                raise RuntimeError(f"spk-encoder-cli failed ({proc.returncode}): {proc.stderr.strip()}")
            return np.load(out_npy, allow_pickle=False).astype(np.float32).reshape(-1)


class WhisperLocalASR:
    """Offline faster-whisper wrapper using the locally cached small.en checkpoint."""

    def __init__(self, model_dir: pathlib.Path = DEFAULT_WHISPER_DIR, cpu_threads: int = 2) -> None:
        from faster_whisper import WhisperModel

        if not model_dir.is_dir():
            raise FileNotFoundError(f"Local Whisper model dir not found: {model_dir}")
        self.model_dir = model_dir
        self._model = WhisperModel(
            str(model_dir),
            device="cpu",
            compute_type="int8",
            local_files_only=True,
            cpu_threads=cpu_threads,
        )

    def transcribe(self, audio: np.ndarray, sr: int) -> str:
        x16 = resample_audio(audio, sr, 16000)
        if x16.size == 0:
            return ""
        segments, _ = self._model.transcribe(
            x16,
            language="en",
            beam_size=1,
            temperature=0.0,
            vad_filter=False,
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()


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


_PAUSE_NUM_WORDS = {
    "1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
    "6": "six", "7": "seven", "8": "eight", "9": "nine", "0": "zero",
}


def _pause_spoken_patterns(tags: list[str], plain_text: str) -> list[re.Pattern[str]]:
    """Detect spoken numeric read-aloud of [pause:0.x] / [pause:x.y] tags."""
    plain_low = plain_text.lower()
    pats: list[re.Pattern[str]] = []
    for tag in tags:
        inner = tag.strip()[1:-1].strip()
        m = re.match(r"^\s*pause\s*:\s*(\d+)(?:\.(\d+))?\s*$", inner, re.I)
        if not m:
            continue
        whole, frac = m.group(1), m.group(2)
        candidates: list[str] = []
        if frac is not None:
            dec = f"{whole}.{frac}"
            candidates.append(rf"(?<!\d){re.escape(dec)}(?!\d)")
            if whole == "0" and len(frac) == 1 and frac in _PAUSE_NUM_WORDS:
                w = _PAUSE_NUM_WORDS[frac]
                candidates.append(rf"\b(?:zero|oh)\s+point\s+{w}\b")
                candidates.append(rf"\bpoint\s+{w}\b")
                candidates.append(rf"\bzero\s+{frac}\b")
            elif whole in _PAUSE_NUM_WORDS and frac in _PAUSE_NUM_WORDS:
                candidates.append(rf"\b{_PAUSE_NUM_WORDS[whole]}\s+point\s+{_PAUSE_NUM_WORDS[frac]}\b")
        else:
            candidates.append(rf"\b{re.escape(whole)}\b")
        for pat in candidates:
            if not re.search(pat, plain_low, re.I):
                pats.append(re.compile(pat, re.I))
    return pats


def compute_tag_read_aloud(tags: list[str], plain_text: str, *hyps: str) -> bool:
    """Return True if any non-pause tag cue word OR spoken [pause:0.x] number was read aloud."""
    if not tags:
        return False
    plain_tokens = set(normalize_text(plain_text).split())
    cue_words = _tag_cue_words(tags) - plain_tokens
    pause_pats = _pause_spoken_patterns(tags, plain_text)
    if not cue_words and not pause_pats:
        return False
    for hyp in hyps:
        if cue_words:
            hyp_tokens = set(normalize_text(hyp).split())
            if cue_words & hyp_tokens:
                return True
        if pause_pats:
            hlow = hyp.lower()
            for pat in pause_pats:
                if pat.search(hlow):
                    return True
    return False


def compute_literal_word_retained(target_words: list[str], *hyps: str) -> bool | None:
    """For literal_negative prompts, return True iff every target word appears in ASR."""
    if not target_words:
        return None
    targets = [w.lower().strip() for w in target_words if w.strip()]
    for hyp in hyps:
        toks = set(normalize_text(hyp).split())
        if not all(t in toks for t in targets):
            return False
    return True


def compute_clause_or_repeat_drop(plain_text: str, hyp: str) -> bool:
    """Heuristic flagging severe omission (>30% word drop) or lost deliberate repeat."""
    ref_toks = normalize_text(plain_text).split()
    hyp_toks = normalize_text(hyp).split()
    if not ref_toks:
        return False
    if len(hyp_toks) < math.ceil(len(ref_toks) * 0.7):
        return True
    ref_counts = Counter(ref_toks)
    hyp_counts = Counter(hyp_toks)
    # Check consecutive repeated words in reference (e.g. "wait, wait", "no, no", "stop, stop").
    for i in range(len(ref_toks) - 1):
        w = ref_toks[i]
        if ref_toks[i + 1] == w and hyp_counts[w] < ref_counts[w]:
            return True
    return False


def _frame_rms_dbfs(audio: np.ndarray, sr: int, frame_ms: float = 10.0) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    n_frame = max(1, int(round(sr * frame_ms / 1000.0)))
    n_frames = arr.size // n_frame
    if n_frames == 0:
        return np.empty(0, dtype=np.float32)
    frames = arr[: n_frames * n_frame].reshape(n_frames, n_frame)
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    return (20.0 * np.log10(np.maximum(rms, 1e-9))).astype(np.float32)


def compute_ttfa_audible_ms(
    audio: np.ndarray,
    sr: int,
    ttfa_raw_ms: float,
    threshold_dbfs: float = -45.0,
) -> float:
    """Estimate time to first audible 10 ms frame (>= -45 dBFS) from request start."""
    db = _frame_rms_dbfs(audio, sr, frame_ms=10.0)
    if db.size == 0:
        return float(ttfa_raw_ms)
    idx = np.flatnonzero(db >= threshold_dbfs)
    if idx.size == 0:
        return float(ttfa_raw_ms + (len(audio) / sr) * 1000.0)
    return round(float(ttfa_raw_ms + idx[0] * 10.0), 2)


def compute_soft_breath_floor_ratio(
    audio: np.ndarray,
    sr: int,
    low_db: float = -58.0,
    high_db: float = -42.0,
) -> float:
    """Fraction of 10 ms frames whose RMS sits in the soft breath/whisper tail band."""
    db = _frame_rms_dbfs(audio, sr, frame_ms=10.0)
    if db.size == 0:
        return 0.0
    in_band = (db >= low_db) & (db <= high_db)
    return round(float(np.mean(in_band)), 5)


def compute_quiet_gaps(audio: np.ndarray, sr: int, silence_db: float = -45.0) -> dict[str, int]:
    """Count internal quiet runs (< silence_db) longer than 180, 240, and 500 ms."""
    db = _frame_rms_dbfs(audio, sr, frame_ms=10.0)
    active = np.flatnonzero(db >= silence_db)
    if active.size < 2:
        return {"gt180ms": 0, "gt240ms": 0, "gt500ms": 0}
    start, end = int(active[0]), int(active[-1])
    gt180 = gt240 = gt500 = 0
    run_ms = 0
    for val in db[start : end + 1]:
        if val < silence_db:
            run_ms += 10
        else:
            if run_ms > 180:
                gt180 += 1
            if run_ms > 240:
                gt240 += 1
            if run_ms > 500:
                gt500 += 1
            run_ms = 0
    return {"gt180ms": gt180, "gt240ms": gt240, "gt500ms": gt500}


def compute_lufs(audio: np.ndarray, sr: int) -> float | None:
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size < int(sr * 0.4):
        return None
    try:
        meter = pyln.Meter(sr)
        val = float(meter.integrated_loudness(arr))
        return round(val, 2) if math.isfinite(val) else None
    except Exception:
        return None


def normalize_lufs(
    audio: np.ndarray,
    sr: int,
    target_lufs: float = -23.0,
    peak_ceiling: float = 0.98,
) -> np.ndarray:
    """Loudness-match audio to target_lufs with peak-safe limiting (never clips)."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    measured = compute_lufs(arr, sr)
    if measured is None:
        # Very short acks (<400 ms) fall back to RMS-equivalent gain capped by peak_ceiling.
        rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
        if rms <= 1e-8:
            return arr.copy()
        target_rms = 10.0 ** (target_lufs / 20.0)
        gain = target_rms / rms
    else:
        gain = 10.0 ** ((target_lufs - measured) / 20.0)
    peak = float(np.max(np.abs(arr)))
    if peak > 1e-8:
        gain = min(gain, peak_ceiling / peak)
    return np.ascontiguousarray(np.clip(arr * gain, -peak_ceiling, peak_ceiling), dtype=np.float32)


def _has_post_gap_rebound(
    audio: np.ndarray,
    sr: int,
    gap_db: float = -45.0,
    min_gap_ms: int = 280,
    rebound_db: float = -32.0,
    min_rebound_ms: int = 60,
) -> bool:
    """Detect trailing micro-babble (e.g. 'Um') after a dead-air gap inside short_ack clips."""
    db = _frame_rms_dbfs(audio, sr, frame_ms=10.0)
    active = np.flatnonzero(db >= gap_db)
    if active.size < 2:
        return False
    start, end = int(active[0]), int(active[-1])
    min_gap_f = max(1, min_gap_ms // 10)
    min_reb_f = max(1, min_rebound_ms // 10)
    seg = db[start : end + 1]
    i = 0
    while i < seg.size:
        if seg[i] < gap_db:
            j = i
            while j < seg.size and seg[j] < gap_db:
                j += 1
            if (j - i) >= min_gap_f and j < seg.size:
                reb = int(np.sum(seg[j:] >= rebound_db))
                if reb >= min_reb_f:
                    return True
            i = j
        else:
            i += 1
    return False


def compute_babble_or_runaway(
    plain_text: str,
    hyp_w: str,
    audio_s: float,
    hit_cap: bool,
    bucket: str = "",
    *,
    hyp_p: str = "",
    audio: np.ndarray | None = None,
    sr: int = 44100,
) -> bool:
    """Flag classic long runaways and short-ack/short-utterance trailing babble.

    Checks BOTH Whisper (`hyp_w`) and Parakeet (`hyp_p`, which retains fillers like 'Um'),
    tight short-ack duration limits, and optional post-gap voiced rebound detection.
    """
    ref_toks = normalize_text(plain_text).split()
    hyp_w_toks = normalize_text(hyp_w).split()
    hyp_p_toks = normalize_text(hyp_p).split() if hyp_p else []
    max_hyp_len = max(len(hyp_w_toks), len(hyp_p_toks))
    classic = (
        audio_s > max(6.0, len(plain_text) * 0.28)
        or audio_s > max(6.0, len(plain_text) * 0.16 + 3.0)
        or (len(plain_text) <= 25 and hit_cap)
    )
    if classic:
        return True
    if bucket == "short_ack" or (ref_toks and len(ref_toks) <= 4):
        if (
            audio_s > max(1.8, len(ref_toks) * 0.6 + 0.5)
            or max_hyp_len >= len(ref_toks) + 1
            or hit_cap
        ):
            return True
        if audio is not None and audio.size > 0 and _has_post_gap_rebound(audio, sr):
            return True
    return False


def compute_prosody_features(
    audio: np.ndarray,
    sr: int,
    plain_text: str,
) -> dict[str, Any]:
    """Compute loudness-invariant prosody & acoustic metrics on -23 LUFS normalized audio."""
    norm = normalize_lufs(audio, sr, target_lufs=-23.0)
    db10 = _frame_rms_dbfs(norm, sr, frame_ms=10.0)
    breath_norm = compute_soft_breath_floor_ratio(norm, sr)
    gaps_norm = compute_quiet_gaps(norm, sr)
    ref_toks = normalize_text(plain_text).split()

    active_idx = np.flatnonzero(db10 >= -45.0)
    if active_idx.size >= 4:
        active_db = db10[active_idx]
        rms_dr = round(float(np.percentile(active_db, 95) - np.percentile(active_db, 10)), 3)
    else:
        rms_dr = 0.0

    if active_idx.size >= 2:
        span_frames = db10[int(active_idx[0]) : int(active_idx[-1]) + 1]
        active_span_s = span_frames.size * 0.01
        pause_ratio = round(float(np.mean(span_frames < -45.0)), 4)
        speaking_rate_wps = round(float(len(ref_toks) / max(0.1, active_span_s)), 3)
    else:
        pause_ratio = 0.0
        speaking_rate_wps = 0.0

    x16 = resample_audio(norm, sr, 16000) if sr != 16000 else np.asarray(norm, dtype=np.float32).reshape(-1)
    sr16 = 16000
    frame_len = 640  # 40 ms @ 16 kHz
    hop = 160        # 10 ms @ 16 kHz
    n_fft = 1024
    f0_vals: list[float] = []
    tilt_vals: list[float] = []
    if x16.size >= frame_len:
        n_frames = 1 + (x16.size - frame_len) // hop
        win = np.hanning(frame_len).astype(np.float64)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr16)
        low_mask = (freqs >= 0.0) & (freqs < 1000.0)
        high_mask = (freqs >= 1000.0) & (freqs <= 4000.0)
        min_lag = int(round(sr16 / 400.0))  # 40 -> 400 Hz
        max_lag = int(round(sr16 / 60.0))   # 267 -> 60 Hz
        min_lag = max(1, min_lag)
        for fi in range(n_frames):
            s0 = fi * hop
            seg = x16[s0 : s0 + frame_len].astype(np.float64)
            rms = math.sqrt(float(np.mean(seg * seg)))
            frame_db = 20.0 * math.log10(max(rms, 1e-9))
            if frame_db < -45.0:
                continue
            seg_zm = (seg - seg.mean()) * win
            spec = np.fft.rfft(seg_zm, n=n_fft)
            power = (spec.real ** 2) + (spec.imag ** 2)
            e_low = float(np.sum(power[low_mask]))
            e_high = float(np.sum(power[high_mask]))
            tilt_vals.append(10.0 * math.log10((e_low + 1e-12) / (e_high + 1e-12)))

            ac = np.fft.irfft(power, n=n_fft)
            ac0 = float(ac[0])
            if ac0 <= 1e-12:
                continue
            ac_norm = ac[: max_lag + 1] / ac0
            search = ac_norm[min_lag : max_lag + 1]
            if search.size == 0:
                continue
            rel_idx = int(np.argmax(search))
            peak = float(search[rel_idx])
            if peak >= 0.55:
                lag = min_lag + rel_idx
                f0_vals.append(sr16 / float(lag))

    if len(f0_vals) >= 3:
        f0_arr = np.asarray(f0_vals, dtype=np.float64)
        f0_med: float | None = round(float(np.median(f0_arr)), 2)
        q25 = float(np.percentile(f0_arr, 25))
        q75 = float(np.percentile(f0_arr, 75))
        f0_iqr: float | None = round(float(12.0 * math.log2(q75 / q25)), 3) if q25 > 0 else None
    else:
        f0_med = None
        f0_iqr = None

    spectral_tilt = round(float(np.mean(tilt_vals)), 3) if tilt_vals else 0.0
    return {
        "breath_floor_norm": breath_norm,
        "quiet_gaps_norm": gaps_norm,
        "rms_dynamic_range_db": rms_dr,
        "spectral_tilt_db": spectral_tilt,
        "f0_median_hz": f0_med,
        "f0_iqr_semitones": f0_iqr,
        "speaking_rate_wps": speaking_rate_wps,
        "pause_ratio": pause_ratio,
    }


def paired_bootstrap_ci(
    vals_a: list[float] | np.ndarray,
    vals_b: list[float] | np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Paired bootstrap mean difference (a - b) and 95% percentile confidence interval."""
    a = np.asarray(vals_a, dtype=np.float64).reshape(-1)
    b = np.asarray(vals_b, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        raise ValueError(f"paired_bootstrap_ci length mismatch: {a.size} vs {b.size}")
    if a.size == 0:
        return {"n": 0, "mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    diffs = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_resamples, diffs.size))
    boot_means = diffs[idx].mean(axis=1)
    return {
        "n": int(diffs.size),
        "mean_diff": round(float(np.mean(diffs)), 6),
        "ci_low": round(float(np.percentile(boot_means, 2.5)), 6),
        "ci_high": round(float(np.percentile(boot_means, 97.5)), 6),
    }


def wilcoxon_pvalue(
    vals_a: list[float] | np.ndarray,
    vals_b: list[float] | np.ndarray,
) -> float | None:
    """Two-sided paired Wilcoxon signed-rank p-value (None if n < 5 or all diffs zero)."""
    from scipy.stats import wilcoxon

    a = np.asarray(vals_a, dtype=np.float64).reshape(-1)
    b = np.asarray(vals_b, dtype=np.float64).reshape(-1)
    if a.size != b.size or a.size < 5:
        return None
    diffs = a - b
    if np.allclose(diffs, 0.0):
        return None
    try:
        res = wilcoxon(diffs)
        val = float(res.pvalue)
        return round(val, 6) if math.isfinite(val) else None
    except Exception:
        return None


def simulate_playout_120ms(
    chunk_times_ms: list[tuple[float, int]],
    sample_rate: int,
    buffer_ms: float = 120.0,
) -> tuple[float, int]:
    """Simulate a 120 ms jitter buffer over streamed (arrival_ms, n_samples) chunks."""
    if not chunk_times_ms:
        return 0.0, 0
    buf_samples = 0.0
    target_samples = sample_rate * (buffer_ms / 1000.0)
    started = False
    start_ms = 0.0
    play_end_ms = 0.0
    stalls = 0
    for arrival_ms, n_samples in chunk_times_ms:
        dur_ms = (n_samples / sample_rate) * 1000.0
        if not started:
            buf_samples += n_samples
            if buf_samples >= target_samples:
                started = True
                start_ms = arrival_ms
                play_end_ms = arrival_ms + (buf_samples / sample_rate) * 1000.0
        else:
            if arrival_ms > play_end_ms + 0.5:
                stalls += 1
                play_end_ms = arrival_ms + dur_ms
            else:
                play_end_ms += dur_ms
    if not started:
        start_ms = chunk_times_ms[-1][0]
    return round(float(start_ms), 2), stalls
