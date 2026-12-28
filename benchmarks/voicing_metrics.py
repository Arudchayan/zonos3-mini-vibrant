"""Pure NumPy/SciPy acoustic voicing, periodicity, and whisper DSP metrics.

Metrics (all computed at 16 kHz mono on speech-active frames):
  - `voiced_frac`: YIN CMNDF (`min d'(tau) < 0.15`, F0 70-350 Hz) voiced frame fraction.
  - `hnr_db`: Boersma (1993) autocorrelation HNR `10 * log10(r_max / (1 - r_max))`, median over active frames.
  - `cpp_db`: Hillenbrand (1994) Cepstral Peak Prominence (dB above linear regression of log-power real cepstrum over quefrencies `1/350..1/70 s`), median over active frames.
  - `band_ratio_db`: `10 * log10(E_<1kHz / E_1-4kHz)` computed over whole-utterance Welch/FFT power spectrum.
  - `lufs`: Integrated ITU-R BS.1770 loudness via `eval_v1_metrics.compute_lufs`.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.signal import resample_poly

TARGET_SR = 16000
FRAME_MS = 40.0
HOP_MS = 10.0
F0_MIN_HZ = 70.0
F0_MAX_HZ = 350.0
YIN_THRESH = 0.15


def _resample_to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    a = np.asarray(wav, dtype=np.float64).reshape(-1)
    if a.size == 0 or sr == TARGET_SR:
        return a
    g = math.gcd(int(sr), TARGET_SR)
    return np.asarray(resample_poly(a, TARGET_SR // g, int(sr) // g), dtype=np.float64)


def _compute_yin_cmndf_min(frame: np.ndarray, min_lag: int, max_lag: int) -> float:
    """Fast FFT-based YIN CMNDF minimum over [min_lag, max_lag]."""
    n = frame.size
    w = n - max_lag
    if w <= 16:
        return 1.0
    # Compute difference function d(tau) = sum_{j=0}^{w-1} (x[j] - x[j+tau])^2
    # = E0 + E_tau - 2 * r(tau)
    n_fft = 1 << int(math.ceil(math.log2(n + w)))
    x0 = np.zeros(n_fft, dtype=np.float64)
    x0[:w] = frame[:w]
    xf = np.fft.rfft(frame, n=n_fft)
    x0f = np.fft.rfft(x0, n=n_fft)
    corr = np.fft.irfft(xf * np.conj(x0f), n=n_fft)[: max_lag + 1]

    sq = frame * frame
    cs = np.concatenate(([0.0], np.cumsum(sq)))
    e0 = cs[w]
    e_tau = cs[w : w + max_lag + 1] - cs[: max_lag + 1]
    d = np.maximum(0.0, e0 + e_tau - 2.0 * corr)
    d[0] = 0.0

    # Cumulative mean normalized difference function
    cumsum_d = np.cumsum(d[1:])
    lags = np.arange(1, max_lag + 1, dtype=np.float64)
    cmndf = np.ones(max_lag + 1, dtype=np.float64)
    denom = cumsum_d
    nz = denom > 1e-12
    cmndf[1:][nz] = d[1:][nz] * lags[nz] / denom[nz]
    return float(np.min(cmndf[min_lag : max_lag + 1]))


def _compute_frame_hnr_db(frame: np.ndarray, min_lag: int, max_lag: int, win_ac: np.ndarray) -> float:
    """Boersma (1993) normalized autocorrelation HNR in dB."""
    w_frame = frame * np.hanning(frame.size)
    e0 = float(np.dot(w_frame, w_frame))
    if e0 < 1e-10:
        return -40.0
    n_fft = 1 << int(math.ceil(math.log2(2 * frame.size)))
    spec = np.fft.rfft(w_frame, n=n_fft)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: max_lag + 1]
    ac = ac / (ac[0] + 1e-12)
    # Divide by window autocorrelation per Boersma (1993)
    norm_ac = ac[min_lag : max_lag + 1] / np.maximum(win_ac[min_lag : max_lag + 1], 1e-3)
    r_max = float(np.clip(np.max(norm_ac), 1e-4, 0.9999))
    return float(10.0 * math.log10(r_max / (1.0 - r_max)))


def _compute_cpp_db(frame: np.ndarray, min_lag: int, max_lag: int) -> float:
    """Hillenbrand (1994) Cepstral Peak Prominence in dB.

    Applies a -60 dB spectral floor relative to the frame peak so sparse harmonic
    signals never collapse into log-zero artifacts, and reports the peak prominence
    of the real power cepstrum (`20*log10(|S|)` -> `irfft` -> `20*log10(|c|)` or
    linear regression on `c` in dB). Here we use Praat/Hillenbrand convention:
    real cepstrum of log-magnitude spectrum in dB (`cep = irfft(20*log10(|S|))`),
    with peak prominence `max(cep[q]) - (slope*q_pk + intercept)` scaled by `2` for
    real positive-quefrency folding (`c[q] + c[N-q]`).
    """
    w_frame = frame * np.hanning(frame.size)
    n_fft = 1024
    mag = np.abs(np.fft.rfft(w_frame, n=n_fft))
    mag_max = float(np.max(mag))
    if mag_max < 1e-10:
        return 0.0
    # Dynamic range floor (-60 dB below frame peak) matching standard voice-analysis tools
    mag = np.maximum(mag, mag_max * 1e-3)
    log_mag_db = 20.0 * np.log10(mag)
    cep = 2.0 * np.fft.irfft(log_mag_db, n=n_fft)
    seg = cep[min_lag : max_lag + 1]
    q_idx = np.arange(min_lag, max_lag + 1, dtype=np.float64)
    slope, intercept = np.polyfit(q_idx, seg, 1)
    peak_i = int(np.argmax(seg))
    return float(seg[peak_i] - (slope * q_idx[peak_i] + intercept))


def compute_voicing_metrics(wav: np.ndarray, sr: int, lufs_fn=None) -> dict[str, Any]:
    """Compute acoustic voicing, periodicity, spectral band ratio, and loudness metrics."""
    x = _resample_to_16k(wav, sr)
    if x.size < 640:
        return {
            "active_frames": 0,
            "voiced_frac": 0.0,
            "hnr_db": None,
            "cpp_db": None,
            "band_ratio_db": None,
            "lufs": None,
            "yin_min_median": None,
        }

    # DC remove
    x = x - float(np.mean(x))
    win_len = int(round(TARGET_SR * FRAME_MS / 1000.0))  # 640
    hop_len = int(round(TARGET_SR * HOP_MS / 1000.0))    # 160
    min_lag = int(math.floor(TARGET_SR / F0_MAX_HZ))     # 45
    max_lag = int(math.ceil(TARGET_SR / F0_MIN_HZ))      # 229

    # Precompute Hann window autocorrelation for Boersma HNR normalization
    hw = np.hanning(win_len)
    n_fft_w = 1 << int(math.ceil(math.log2(2 * win_len)))
    hwf = np.fft.rfft(hw, n=n_fft_w)
    win_ac = np.fft.irfft(hwf * np.conj(hwf), n=n_fft_w)[: max_lag + 1]
    win_ac = win_ac / (win_ac[0] + 1e-12)

    frames = []
    rmss = []
    for st in range(0, x.size - win_len + 1, hop_len):
        fr = x[st : st + win_len]
        r = float(np.sqrt(np.mean(fr * fr)))
        frames.append(fr)
        rmss.append(r)

    if not frames:
        return {
            "active_frames": 0,
            "voiced_frac": 0.0,
            "hnr_db": None,
            "cpp_db": None,
            "band_ratio_db": None,
            "lufs": None,
            "yin_min_median": None,
        }

    rmss_arr = np.asarray(rmss, dtype=np.float64)
    max_rms = float(np.max(rmss_arr))
    abs_floor = 10.0 ** (-45.0 / 20.0)
    active_thresh = max(abs_floor, 0.05 * max_rms)
    active_idx = np.flatnonzero(rmss_arr >= active_thresh)

    yin_mins: list[float] = []
    hnrs: list[float] = []
    cpps: list[float] = []
    for idx in active_idx:
        fr = frames[int(idx)]
        yin_mins.append(_compute_yin_cmndf_min(fr, min_lag, max_lag))
        hnrs.append(_compute_frame_hnr_db(fr, min_lag, max_lag, win_ac))
        cpps.append(_compute_cpp_db(fr, min_lag, max_lag))

    # Band ratio: <1 kHz / 1-4 kHz energy over active signal
    active_cat = np.concatenate([frames[int(i)] * np.hanning(win_len) for i in active_idx]) if active_idx.size else x
    spec = np.abs(np.fft.rfft(active_cat)) ** 2
    freqs = np.fft.rfftfreq(active_cat.size, d=1.0 / TARGET_SR)
    e_low = float(np.sum(spec[(freqs >= 60.0) & (freqs < 1000.0)]))
    e_mid = float(np.sum(spec[(freqs >= 1000.0) & (freqs <= 4000.0)]))
    band_ratio_db = float(10.0 * math.log10((e_low + 1e-12) / (e_mid + 1e-12)))

    lufs_val = None
    if lufs_fn is not None:
        lufs_raw = lufs_fn(np.asarray(wav, dtype=np.float32), int(sr))
        lufs_val = round(float(lufs_raw), 3) if lufs_raw is not None and math.isfinite(float(lufs_raw)) else None

    if not yin_mins:
        return {
            "active_frames": 0,
            "voiced_frac": 0.0,
            "hnr_db": None,
            "cpp_db": None,
            "band_ratio_db": round(band_ratio_db, 3),
            "lufs": lufs_val,
            "yin_min_median": None,
        }

    yin_arr = np.asarray(yin_mins, dtype=np.float64)
    return {
        "active_frames": int(active_idx.size),
        "voiced_frac": round(float(np.mean(yin_arr < YIN_THRESH)), 4),
        "yin_min_median": round(float(np.median(yin_arr)), 4),
        "hnr_db": round(float(np.median(hnrs)), 3),
        "cpp_db": round(float(np.median(cpps)), 3),
        "band_ratio_db": round(band_ratio_db, 3),
        "lufs": lufs_val,
    }


def _self_test() -> None:
    """Sanity check voicing metrics on 8 LibriSpeech normal refs vs synthetic white noise."""
    import json
    import pathlib
    import soundfile as sf

    rh = json.loads(pathlib.Path("data/voice_lab/distill_runs/v1_eval/real_human_20/manifest.json").read_text(encoding="utf-8"))
    ref_ids = {"ls_7729", "ls_7176", "ls_8230", "ls_1320", "ls_2961", "ls_1995", "ls_3575", "ls_260"}
    normal_metrics = []
    for s in rh["speakers"]:
        if s["speaker_id"] in ref_ids:
            wav, sr = sf.read(s["wav"], dtype="float32")
            m = compute_voicing_metrics(wav, sr)
            normal_metrics.append(m)
            print(f"  {s['speaker_id']:8s}: voiced={m['voiced_frac']:.3f} hnr={m['hnr_db']:6.2f} dB cpp={m['cpp_db']:5.2f} dB band={m['band_ratio_db']:+6.2f} dB")

    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 0.1, size=TARGET_SR * 3).astype(np.float32)
    nm = compute_voicing_metrics(noise, TARGET_SR)
    print(f"  WHITE_N : voiced={nm['voiced_frac']:.3f} hnr={nm['hnr_db']:6.2f} dB cpp={nm['cpp_db']:5.2f} dB band={nm['band_ratio_db']:+6.2f} dB")

    # Quick check on a rich periodic glottal-like harmonic pulse train (150 Hz)
    t = np.arange(TARGET_SR * 2, dtype=np.float64) / TARGET_SR
    tone = sum((0.3 / k) * np.sin(2 * np.pi * 150 * k * t) for k in range(1, 25)).astype(np.float32)
    tm = compute_voicing_metrics(tone, TARGET_SR)
    print(f"  PULSE150: voiced={tm['voiced_frac']:.3f} hnr={tm['hnr_db']:6.2f} dB cpp={tm['cpp_db']:5.2f} dB band={tm['band_ratio_db']:+6.2f} dB")

    mean_voiced = float(np.mean([m["voiced_frac"] for m in normal_metrics]))
    assert mean_voiced > 0.40 and nm["voiced_frac"] < 0.02, f"Bad separation: normal={mean_voiced}, noise={nm['voiced_frac']}"
    assert tm["voiced_frac"] > 0.99 and tm["hnr_db"] > 15.0 and tm["cpp_db"] > nm["cpp_db"] + 1.0
    print(f"[voicing_metrics] SELF-TEST OK (mean_normal_voiced={mean_voiced:.3f}, white_noise={nm['voiced_frac']:.3f})")


if __name__ == "__main__":
    _self_test()
