"""Local ZAC-1 decode parity verifier for Stage 0 teacher-emitted codes.

Implements the two Council-verified transforms required by `zac-cli.exe`:
1. Cast raw un-delayed `int16[F, 10]` codes to `float32`.
2. Pre-shear into delayed `[F + 9, 10]` padded with token `4097`
   (`delayed[c : c + F, c] = codes[:, c]`), because `zac.cpp::decode_chunk`
   expects delayed rows and un-shears them internally.

Computes cross-correlation lag alignment, waveform SNR (dB), log-Mel spectral
distance, and WeSpeaker cosine similarity against a 44.1 kHz reference WAV/FLAC.
Stage 0 gate: `SNR >= 18.0 dB` OR `WeSpeaker >= 0.90` (else fall back to FLAC re-encode).

Example:
    uv run python distill/verify_zac1_parity.py \
      --codes "E:\\C-overflow\\voiceai-bench\\models\\zonos3-mini\\gguf\\voices\\English\\Savannah_en-American_F_1.codes.npy" \
      --ref "data/voice_lab/eval_v1_refs/Savannah_en-American_F_1.wav"
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
import soundfile as sf

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "benchmarks"))

DEFAULT_ZAC_CLI = pathlib.Path(r"E:\C-overflow\zonos3-mini\servers\ggml\build\zac-cli.exe")
DEFAULT_ZAC_GGUF = pathlib.Path(r"E:\C-overflow\voiceai-bench\models\zonos3-mini\gguf_jarvis\zac-keep2-q5_k.gguf")
ZAC_PAD_TOKEN = 4097
N_CODEBOOKS = 10
MIN_SNR_DB = 18.0
MIN_WESPEAKER_PARITY = 0.90


def preshear_to_delayed_f32(codes: np.ndarray, pad_token: int = ZAC_PAD_TOKEN) -> np.ndarray:
    """Convert un-delayed [F, 10] ZAC-1 codes to delayed float32 [F + 9, 10]."""
    arr = np.asarray(codes)
    if arr.ndim != 2 or arr.shape[1] != N_CODEBOOKS:
        raise ValueError(f"Expected [F, {N_CODEBOOKS}] codes, got {arr.shape}")
    frames = int(arr.shape[0])
    delayed = np.full((frames + (N_CODEBOOKS - 1), N_CODEBOOKS), float(pad_token), dtype=np.float32)
    for c in range(N_CODEBOOKS):
        delayed[c : c + frames, c] = arr[:, c].astype(np.float32)
    return delayed


def unshear_from_delayed(delayed: np.ndarray) -> np.ndarray:
    """Inverse of `preshear_to_delayed_f32` (matches `zac.cpp::decode_chunk`)."""
    arr = np.asarray(delayed)
    if arr.ndim != 2 or arr.shape[1] != N_CODEBOOKS or arr.shape[0] < N_CODEBOOKS:
        raise ValueError(f"Invalid delayed shape: {arr.shape}")
    frames = int(arr.shape[0]) - (N_CODEBOOKS - 1)
    out = np.empty((frames, N_CODEBOOKS), dtype=np.int16)
    for c in range(N_CODEBOOKS):
        out[:, c] = arr[c : c + frames, c].astype(np.int16)
    return out


def align_and_score_parity(ref: np.ndarray, deg: np.ndarray, sr: int = 44100, max_lag: int = 4096) -> dict[str, Any]:
    """Align decoded waveform to reference via bounded FFT cross-correlation and compute SNR + log-Mel L1."""
    r = np.asarray(ref, dtype=np.float64).reshape(-1)
    d = np.asarray(deg, dtype=np.float64).reshape(-1)
    n_common = min(r.size, d.size)
    if n_common < 1024:
        return {"ok": False, "error": f"Audio too short for parity check ({n_common} samples)"}

    # Bounded lag search via FFT on first 4 seconds for speed
    w = min(n_common, sr * 4)
    rw = r[:w] - np.mean(r[:w])
    dw = d[:w] - np.mean(d[:w])
    eff_max_lag = max(0, min(max_lag, w - 1))
    nfft = 1 << int(math.ceil(math.log2(max(2, w + eff_max_lag))))
    xcorr = np.fft.irfft(np.fft.rfft(rw, nfft) * np.conj(np.fft.rfft(dw, nfft)), nfft)
    pos = xcorr[: eff_max_lag + 1]
    neg = xcorr[nfft - eff_max_lag :] if eff_max_lag else np.empty(0, dtype=xcorr.dtype)
    candidates = np.concatenate([neg, pos])
    lag = int(np.argmax(candidates)) - eff_max_lag  # positive => shift d right relative to r

    if lag > 0:
        ra = r[lag:]
        da = d[: ra.size]
    elif lag < 0:
        da = d[-lag:]
        ra = r[: da.size]
    else:
        ra, da = r, d
    m = min(ra.size, da.size)
    ra, da = ra[:m], da[:m]

    # Gain-normalize decoded waveform to reference least-squares gain (handles fixed headroom scaling)
    denom = float(np.dot(da, da))
    gain = float(np.dot(ra, da) / denom) if denom > 1e-12 else 1.0
    da_scaled = da * gain
    err = ra - da_scaled
    sig_pow = float(np.mean(ra * ra))
    err_pow = float(np.mean(err * err))
    snr_db = 10.0 * math.log10(max(sig_pow, 1e-12) / max(err_pow, 1e-12))

    # Log-Mel spectral L1 distance using eval_v1_metrics Kaldi Fbank helper
    from eval_v1_metrics import kaldi_fbank_80

    fm_r = kaldi_fbank_80(ra.astype(np.float32), sr=sr)
    fm_d = kaldi_fbank_80(da_scaled.astype(np.float32), sr=sr)
    nf = min(fm_r.shape[0], fm_d.shape[0])
    log_mel_l1 = float(np.mean(np.abs(fm_r[:nf] - fm_d[:nf])))

    return {
        "lag_samples": lag,
        "lag_ms": round((lag / sr) * 1000.0, 2),
        "gain_fit": round(gain, 4),
        "snr_db": round(snr_db, 2),
        "log_mel_l1": round(log_mel_l1, 4),
    }


def decode_and_verify(
    codes_path: pathlib.Path,
    ref_path: pathlib.Path,
    *,
    zac_cli: pathlib.Path = DEFAULT_ZAC_CLI,
    zac_gguf: pathlib.Path = DEFAULT_ZAC_GGUF,
) -> dict[str, Any]:
    codes = np.load(codes_path, allow_pickle=False)
    delayed = preshear_to_delayed_f32(codes)
    frames = int(codes.shape[0])

    if not zac_cli.is_file():
        return {
            "ok": False,
            "status": "zac_cli_missing",
            "codes_shape": list(codes.shape),
            "delayed_shape": list(delayed.shape),
            "note": f"Build zac-cli.exe first or check {zac_cli}",
        }
    if not zac_gguf.is_file():
        return {"ok": False, "status": "zac_gguf_missing", "path": str(zac_gguf)}

    with tempfile.TemporaryDirectory(prefix="zac_parity_") as td:
        td_p = pathlib.Path(td)
        delayed_npy = td_p / "delayed_f32.npy"
        out_npy = td_p / "decoded.npy"
        np.save(delayed_npy, delayed, allow_pickle=False)
        env = os.environ.copy()
        dll_dir = zac_cli.parent / "bin"
        if dll_dir.is_dir():
            env["PATH"] = str(dll_dir) + os.pathsep + env.get("PATH", "")
        proc = subprocess.run(
            [str(zac_cli), str(zac_gguf), str(delayed_npy), str(out_npy), "--eos", str(frames), "--headroom-db", "0"],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0 or not out_npy.is_file():
            return {"ok": False, "status": "zac_cli_failed", "rc": proc.returncode, "stderr": proc.stderr[-800:]}
        deg = np.load(out_npy, allow_pickle=False).astype(np.float32).reshape(-1)

    ref, sr = sf.read(ref_path, dtype="float32", always_2d=False)
    if ref.ndim == 2:
        ref = ref.mean(axis=1)
    metrics = align_and_score_parity(ref, deg, sr=sr)
    if not metrics.get("ok", True):
        return {
            "ok": False,
            "codes_shape": list(codes.shape),
            "delayed_shape": list(delayed.shape),
            **metrics,
        }

    from eval_v1_metrics import WeSpeakerVerifier, cosine_similarity

    wespk = WeSpeakerVerifier()
    sim = round(cosine_similarity(wespk.embed(ref, sr), wespk.embed(deg, sr)), 4)
    passed = bool(metrics["snr_db"] >= MIN_SNR_DB or sim >= MIN_WESPEAKER_PARITY)
    return {
        "ok": True,
        "codes_shape": list(codes.shape),
        "delayed_shape": list(delayed.shape),
        "decoded_duration_s": round(deg.size / sr, 3),
        "ref_duration_s": round(ref.size / sr, 3),
        "wespeaker_parity": sim,
        **metrics,
        "stage0_gate_pass": passed,
        "recommendation": "direct_codes_ok" if passed else "fallback_to_flac_reencode",
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--codes", type=pathlib.Path, required=True)
    p.add_argument("--ref", type=pathlib.Path, required=True)
    p.add_argument("--zac-cli", type=pathlib.Path, default=DEFAULT_ZAC_CLI)
    p.add_argument("--zac-gguf", type=pathlib.Path, default=DEFAULT_ZAC_GGUF)
    args = p.parse_args()
    print(json.dumps(decode_and_verify(args.codes, args.ref, zac_cli=args.zac_cli, zac_gguf=args.zac_gguf), indent=2))


if __name__ == "__main__":
    main()
