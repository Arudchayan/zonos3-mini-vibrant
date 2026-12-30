"""Self-contained HF Jobs L40S V1.5 QC + Balanced Direct-Codes Packer.

Processes ALL raw shards in `${ZONOS3_STAGING_REPO}`:
  - `v1_teacher/shard_00..08.tar` (22,500 clips)
  - `v15_teacher/v15_extra_*.tar` (3,750 clips, 150 brand-new speakers + heavy [whisper]/ITN/short_ack)
  - Anchors: `refs/*.wav` (6 VoiceAI), `v1_teacher/synth_anchors.tar`,
    `v15_teacher/v1_anchor_repairs.tar`, `v15_teacher/v15_synth_anchors.tar`

Five surgical V1.5 fixes baked in:
  1. **ITN-Aware Adversarial QC:** Normalizes currency ($418.75), times (06:45 AM), dates (2026-12-26),
     decimals/units (44.1 kHz, 24.0 V DC), hyphenated SKUs/phones, percentages, and common spoken words;
     requires digit-sequence recall >= 95% AND normalized WER <= 0.15 for `adversarial` (keeps strict
     WER 0.0 on `short_ack`/`literal_negative`, <= 0.05 on `neutral`/`expressive`).
  2. **Anchor-Conditioned MECT at pack time:** Computes 192-d MECT on every clean neutral anchor.
     Replaces clip self-MECT with that speaker's neutral anchor MECT at p=1.00 on `expressive` and
     `short_ack`, and p=0.30 on `neutral`/`adversarial`/`literal_negative` (seed 20261227).
     (Avoids random noisy sibling collapse while fixing same-clip leakage!)
  3. **Kill [whisper]/expressive conditioning shortcut:** On 100% of clips containing inline `[...]`
     tags, sets `conditions = None` (mapped by `ZONOS3_finetuning/data.py` to all `unknown_ids`)
     so the LM cannot explain away `[whisper]` via loudness/fmax buckets.
  4. **Cap 6 VoiceAI refs to <= 2,200 base clips (~366/voice) before upsampling**, stratified
     across buckets (prioritizing [whisper], custom cues, short_ack, adversarial, literal_negative).
     Because upsampling duplicates rows afterward, VoiceAI's share of the final mix can exceed 8%.
  5. **short_ack tail-trim (-50 dBFS)** with no short_ack upsampling; non-whisper expressive 1.5x
     and `[whisper]` 2.5x upsampling so weak V1 buckets get stronger balanced gradient share.

Outputs uploaded to `${ZONOS3_STAGING_REPO}`:
  - `v15/v15_qc_report.json`
  - `v15/v15_pack_report.json`
  - `v15/v15_synth_balanced.pt`

Local validation:
    python -m py_compile distill/hf_v15_qc_pack.py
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

MIN_DUR_S = 0.35
MAX_DUR_S = 25.0
MAX_DUR_SHORT_ACK_S = 1.8
MAX_WER_GENERAL = 0.05
MAX_WER_ADVERSARIAL_ITN = 0.15
MIN_DIGIT_RECALL_ADV = 0.95
MIN_WESPK_NORMAL = 0.65
MIN_WESPK_EXPRESSIVE = 0.60
MIN_WESPK_SHORT_ACK = 0.45
SHORT_ACK_DUR_CUTOFF_S = 1.8
FRAME_HOP = 2940
CODEC_RATE = 44100

SILENCE_RMS_THRESH = 10.0 ** (-50.0 / 20.0)
SHORT_ACK_MIN_KEEP_FRAMES = 6

MAX_VOICEAI_TOTAL = 2200
ANCHOR_SWAP_EXPRESSIVE_SHORT = 1.00
ANCHOR_SWAP_OTHER = 0.30
SEED = 20261227

_TAG_RE = re.compile(r"\[[^\]]+\]")
_NON_WORD_TOKENS = re.compile(r"[^a-z0-9]+")
_PAUSE_TAG_RE = re.compile(r"^\s*pause\s*:", re.I)
_STOPWORDS = frozenset({"a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "for", "with", "very", "almost", "really", "just", "bit"})

_SPOKEN_NUM_MAP = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19",
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60",
    "seventy": "70", "eighty": "80", "ninety": "90",
}
_NUM_UNITS = {w: int(v) for w, v in _SPOKEN_NUM_MAP.items() if int(v) <= 19}
_NUM_TENS = {w: int(v) for w, v in _SPOKEN_NUM_MAP.items() if 20 <= int(v) <= 90}
_NUM_SCALES = {"thousand": 1000, "million": 1000000}
_MONTH_MAP = {
    "jan": "1", "january": "1", "feb": "2", "february": "2", "mar": "3", "march": "3",
    "apr": "4", "april": "4", "may": "5", "jun": "6", "june": "6", "jul": "7", "july": "7",
    "aug": "8", "august": "8", "sep": "9", "sept": "9", "september": "9",
    "oct": "10", "october": "10", "nov": "11", "november": "11", "dec": "12", "december": "12",
}


def _normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _parse_under_100(tokens: list[str], start: int) -> tuple[int | None, int]:
    if start >= len(tokens):
        return None, start
    tok = tokens[start]
    if tok in _NUM_TENS:
        val = _NUM_TENS[tok]
        nxt = start + 1
        if nxt < len(tokens) and tokens[nxt] in _NUM_UNITS and 1 <= _NUM_UNITS[tokens[nxt]] <= 9:
            val += _NUM_UNITS[tokens[nxt]]
            nxt += 1
        return val, nxt
    if tok in _NUM_UNITS and _NUM_UNITS[tok] < 20:
        return _NUM_UNITS[tok], start + 1
    return None, start


def _parse_under_1000(tokens: list[str], start: int) -> tuple[int | None, int]:
    val, j = _parse_under_100(tokens, start)
    if j < len(tokens) and tokens[j] == "hundred" and val is not None:
        val *= 100
        j += 1
        if j < len(tokens) and tokens[j] == "and":
            j += 1
        rem, k = _parse_under_100(tokens, j)
        if rem is not None:
            val += rem
            j = k
        return val, j
    return val, j


def _parse_spoken_number(tokens: list[str], start: int) -> tuple[str | None, int]:
    """Parse the longest valid English integer phrase at `start` (no digit-by-digit merge)."""
    val, j = _parse_under_1000(tokens, start)
    if val is None:
        return None, start
    while j < len(tokens) and tokens[j] in _NUM_SCALES:
        val *= _NUM_SCALES[tokens[j]]
        j += 1
        if j < len(tokens) and tokens[j] == "and":
            j += 1
        rem, k = _parse_under_1000(tokens, j)
        if rem is not None:
            val += rem
            j = k
    return str(val), j


def _normalize_for_itn_qc(text: str) -> str:
    """Normalize raw-LLM punctuation/symbols/formatting so valid spoken ITN isn't penalized."""
    t = text.lower()
    # Remove thousands commas inside numbers
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    # Convert ISO dates YYYY-MM-DD -> MM DD YYYY so Whisper "December 26th, 2026" aligns
    t = re.sub(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b", r"\2 \3 \1", t)
    # Separate attached am/pm from digits (6.45am -> 6 45 am)
    t = re.sub(r"(\d)(am|pm)\b", r"\1 \2", t)
    # Currency/unit symbol expansion -> strip or map to neutral word token
    t = t.replace("$", " dollars ").replace("€", " euros ").replace("£", " pounds ")
    t = t.replace("%", " percent ").replace("°c", " c ").replace("°", " degrees ")
    t = t.replace("+", " plus ").replace("@", " at ").replace("#", " number ")
    t = t.replace("/", " ").replace("-", " ").replace(":", " ").replace(".", " ")
    # Collapse leading zeros on numeric tokens (06 -> 6, 07u -> 7u)
    t = re.sub(r"\b0+(\d+)\b", r"\1", t)
    # Collapse ordinal suffixes (26th -> 26, 1st -> 1)
    t = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", r"\1", t)
    # Remove filler words Whisper emits inconsistently on symbols
    drop_toks = {"dollars", "dollar", "euros", "euro", "pounds", "pound", "cents", "cent", "pence", "percent", "point", "dot", "dash", "slash", "number", "and", "o"}
    raw_toks = re.sub(r"[^a-z0-9\s]", " ", t).split()
    toks: list[str] = []
    i = 0
    while i < len(raw_toks):
        tok = raw_toks[i]
        num, j = _parse_spoken_number(raw_toks, i)
        if num is not None:
            toks.append(num)
            if j < len(raw_toks) and raw_toks[j] == "point":
                k = j + 1
                frac: list[str] = []
                while k < len(raw_toks):
                    fv = _NUM_UNITS.get(raw_toks[k])
                    if fv is None or fv > 9:
                        break
                    frac.append(str(fv))
                    k += 1
                if frac:
                    toks.append("".join(frac))
                    j = k
            i = j
            continue
        i += 1
        if tok in drop_toks:
            continue
        if tok in _MONTH_MAP:
            toks.append(_MONTH_MAP[tok])
        elif tok in ("am", "pm"):
            toks.append(tok)
        else:
            toks.append(tok)
    return " ".join(toks)


def _digit_groups(text: str) -> list[str]:
    clean = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    # Strip trailing :00 on clock times (9:00 PM -> 9 PM) so Whisper "9pm" gets 100% digit recall
    clean = re.sub(r"\b(\d{1,2}):00\b", r"\1", clean)
    groups = re.findall(r"\d+", clean)
    return [g.lstrip("0") or "0" for g in groups if g]


def _match_digit_group(expected: str, hyp_groups: list[str], used: list[bool]) -> bool:
    for i in range(len(hyp_groups)):
        if used[i]:
            continue
        acc = ""
        for j in range(i, len(hyp_groups)):
            if used[j]:
                break
            acc += hyp_groups[j]
            if acc == expected:
                for k in range(i, j + 1):
                    used[k] = True
                return True
            if len(acc) >= len(expected):
                break
    return False


def _digit_recall(ref: str, hyp: str) -> float:
    exp = _digit_groups(ref)
    if not exp:
        return 1.0
    hyp_norm = _normalize_for_itn_qc(hyp)
    hyp_groups = _digit_groups(hyp_norm)
    used = [False] * len(hyp_groups)
    hits = 0
    for g in sorted(exp, key=len, reverse=True):
        if _match_digit_group(g, hyp_groups, used):
            hits += 1
    return round(hits / len(exp), 4)


def _compute_wer(ref: str, hyp: str, itn: bool = False) -> float:
    from jiwer import wer

    nr = _normalize_for_itn_qc(ref) if itn else _normalize_text(ref)
    nh = _normalize_for_itn_qc(hyp) if itn else _normalize_text(hyp)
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


def _compute_tag_read_aloud(tags: list[str], plain_text: str, hyp: str) -> bool:
    if not tags:
        return False
    cue_words = _tag_cue_words(tags) - set(_normalize_text(plain_text).split())
    if not cue_words:
        return False
    return bool(cue_words & set(_normalize_text(hyp).split()))


def _compute_literal_ok(target_words: list[str], hyp: str) -> bool | None:
    if not target_words:
        return None
    toks = set(_normalize_text(hyp).split())
    return all(w.lower().strip() in toks for w in target_words if w.strip())


def _compute_clause_drop(plain_text: str, hyp: str, itn: bool = False) -> bool:
    ref_toks = (_normalize_for_itn_qc(plain_text) if itn else _normalize_text(plain_text)).split()
    hyp_toks = (_normalize_for_itn_qc(hyp) if itn else _normalize_text(hyp)).split()
    if not ref_toks:
        return False
    if len(hyp_toks) < math.ceil(len(ref_toks) * 0.65):
        return True
    if not itn:
        rc, hc = Counter(ref_toks), Counter(hyp_toks)
        for i in range(len(ref_toks) - 1):
            w = ref_toks[i]
            if ref_toks[i + 1] == w and hc[w] < rc[w]:
                return True
    return False


def _has_post_gap_babble(audio: Any, sr: int) -> bool:
    """Detect trailing micro-babble (e.g. 'Okay, stop. [500ms gap] Um') on short_ack clips.

    Computes 20 ms frame RMS dBFS; finds first active frame (>= -32 dBFS), then returns True
    if any contiguous quiet gap >= 280 ms (< -45 dBFS, >= 14 frames) is followed by a voiced
    rebound >= -32 dBFS lasting >= 60 ms (>= 3 frames).
    """
    import numpy as np

    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    hop = max(1, int(sr * 0.020))
    nf = arr.size // hop
    if nf < 20:
        return False
    rms = np.sqrt(np.mean(np.square(arr[: nf * hop].reshape(nf, hop), dtype=np.float64), axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-9))
    active = np.flatnonzero(db >= -32.0)
    if active.size == 0:
        return False
    i = int(active[0])
    while i < nf:
        if db[i] < -45.0:
            gap_start = i
            while i < nf and db[i] < -45.0:
                i += 1
            if (i - gap_start) >= 14:  # >= 280 ms contiguous gap
                # Look for voiced rebound >= -32 dBFS lasting >= 3 contiguous frames (60 ms)
                run = 0
                for j in range(i, nf):
                    if db[j] >= -32.0:
                        run += 1
                        if run >= 3:
                            return True
                    else:
                        run = 0
        else:
            i += 1
    return False


def trim_short_ack_tail(codes: Any, audio44: Any) -> tuple[Any, Any, int]:
    import numpy as np

    orig_f = int(codes.shape[0])
    n_audio_f = int(math.ceil(audio44.shape[0] / FRAME_HOP)) if audio44.size else 0
    scan_f = min(orig_f, n_audio_f)
    if scan_f <= SHORT_ACK_MIN_KEEP_FRAMES:
        return codes, audio44, 0
    last_voiced_f = -1
    for f in range(scan_f):
        s0 = f * FRAME_HOP
        s1 = min(int(audio44.shape[0]), s0 + FRAME_HOP)
        if s1 <= s0:
            continue
        rms = float(np.sqrt(np.mean(np.square(audio44[s0:s1], dtype=np.float64))))
        if rms >= SILENCE_RMS_THRESH:
            last_voiced_f = f
    if last_voiced_f < 0:
        return codes, audio44, 0
    keep_f = min(orig_f, max(SHORT_ACK_MIN_KEEP_FRAMES, last_voiced_f + 3))
    if keep_f >= orig_f:
        return codes, audio44, 0
    return (
        np.ascontiguousarray(codes[:keep_f]),
        np.ascontiguousarray(audio44[: min(int(audio44.shape[0]), keep_f * FRAME_HOP)], dtype=np.float32),
        orig_f - keep_f,
    )


def _preload_nvidia_libs() -> None:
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


def _extract_all(staging: pathlib.Path, raw_root: pathlib.Path, api: Any, token: str) -> tuple[pathlib.Path, list[dict[str, Any]], list[str]]:
    from huggingface_hub import hf_hub_download

    raw_root.mkdir(parents=True, exist_ok=True)
    anc_dir = raw_root / "all_anchors"
    anc_dir.mkdir(parents=True, exist_ok=True)

    def _get_tar(rel: str) -> pathlib.Path:
        mounted = staging / rel
        if mounted.is_file():
            return mounted
        print(f"[extract] downloading {rel}...", flush=True)
        return pathlib.Path(hf_hub_download(repo_id=STAGING_REPO, filename=rel, repo_type="dataset", token=token))

    remote_files = set(api.list_repo_files(repo_id=STAGING_REPO, repo_type="dataset"))
    # Extract all anchor tars (v1 + repairs + v15)
    for anc_rel in ("v1_teacher/synth_anchors.tar", "v15_teacher/v1_anchor_repairs.tar", "v15_teacher/v15_synth_anchors.tar"):
        if anc_rel in remote_files:
            with tarfile.open(_get_tar(anc_rel), "r") as tf:
                tf.extractall(anc_dir)
    n_anc = len(list(anc_dir.glob("*.wav")))
    print(f"[extract] merged synthetic anchors: {n_anc} wavs", flush=True)

    shard_rels = sorted(
        f for f in remote_files
        if re.match(r"^v1_teacher/shard_\d{2}\.tar$", f) or re.match(r"^v15_teacher/v15_extra_\d{2}\.tar$", f)
    )
    print(f"[extract] found {len(shard_rels)} shards: {shard_rels}", flush=True)

    rows: list[dict[str, Any]] = []
    shard_names: list[str] = []
    for srel in shard_rels:
        sname = pathlib.Path(srel).stem
        shard_names.append(sname)
        sdir = raw_root / sname
        sdir.mkdir(parents=True, exist_ok=True)
        t_s = time.monotonic()
        with tarfile.open(_get_tar(srel), "r") as tf:
            tf.extractall(sdir)
        mpath = sdir / "manifest_raw.jsonl"
        if not mpath.is_file():
            raise FileNotFoundError(f"Missing manifest_raw.jsonl in {sdir}")
        cnt = 0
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
            cnt += 1
        print(f"[extract] {sname}: {cnt} rows in {time.monotonic()-t_s:.1f}s", flush=True)
    print(f"[extract] TOTAL {len(rows)} rows across {len(shard_names)} shards", flush=True)
    return anc_dir, rows, shard_names


def _stratified_cap_voiceai(rows: list[dict[str, Any]], max_total: int, seed: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rng = random.Random(seed)
    voiceai = [r for r in rows if r.get("speaker_type") == "voiceai_ref"]
    synth = [r for r in rows if r.get("speaker_type") != "voiceai_ref"]
    if len(voiceai) <= max_total:
        return rows, {"kept": len(voiceai), "dropped": 0}
    by_spk: dict[str, list[dict[str, Any]]] = {}
    for r in voiceai:
        by_spk.setdefault(r["speaker"], []).append(r)
    per_spk = max_total // max(1, len(by_spk))
    kept_v: list[dict[str, Any]] = []
    for spk, lst in sorted(by_spk.items()):
        # Prioritize whisper > custom expressive > adversarial > short_ack > literal > neutral
        wh = [r for r in lst if "[whisper]" in (r.get("text") or "")]
        other = [r for r in lst if "[whisper]" not in (r.get("text") or "")]
        rng.shuffle(wh)
        rng.shuffle(other)
        by_bk: dict[str, list[dict[str, Any]]] = {}
        for r in other:
            by_bk.setdefault(r.get("bucket", "neutral"), []).append(r)
        picked = list(wh[: min(len(wh), per_spk // 4)])
        rem = per_spk - len(picked)
        # Round-robin across buckets for balanced VoiceAI representation
        bk_keys = sorted(by_bk)
        cursors = {k: 0 for k in bk_keys}
        while rem > 0 and bk_keys:
            progressed = False
            for k in bk_keys:
                if rem <= 0:
                    break
                if cursors[k] < len(by_bk[k]):
                    picked.append(by_bk[k][cursors[k]])
                    cursors[k] += 1
                    rem -= 1
                    progressed = True
            if not progressed:
                break
        kept_v.extend(picked)
    return synth + kept_v, {"kept": len(kept_v), "dropped": len(voiceai) - len(kept_v), "per_spk_cap": per_spk}


def run_qc(raw_root: pathlib.Path, staging: pathlib.Path, anc_dir: pathlib.Path, rows: list[dict[str, Any]], shard_names: list[str], out_dir: pathlib.Path, whisper_workers: int) -> tuple[pathlib.Path, dict[str, Any]]:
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

    def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if orig_sr == target_sr or arr.size == 0:
            return arr
        g = math.gcd(int(orig_sr), int(target_sr))
        return np.asarray(resample_poly(arr, int(target_sr) // g, int(orig_sr) // g), dtype=np.float32)

    def kaldi_mel_fb(sr: int = 16000, n_fft: int = 512, n_mels: int = 80) -> np.ndarray:
        freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float64)
        lm, hm = 1127.0 * np.log(1.0 + 20.0 / 700.0), 1127.0 * np.log(1.0 + 7600.0 / 700.0)
        hz = 700.0 * (np.exp(np.linspace(lm, hm, n_mels + 2, dtype=np.float64) / 1127.0) - 1.0)
        fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
        for m in range(n_mels):
            l, c, r_ = hz[m], hz[m + 1], hz[m + 2]
            up = (freqs - l) / (c - l) if c > l else np.zeros_like(freqs)
            dn = (r_ - freqs) / (r_ - c) if r_ > c else np.zeros_like(freqs)
            fb[m] = np.maximum(0.0, np.minimum(up, dn))
        return fb

    fb_80 = kaldi_mel_fb()

    def fbank_80(audio_16k: np.ndarray, sr: int = 16000) -> np.ndarray:
        x = np.clip(np.asarray(audio_16k, dtype=np.float64).reshape(-1), -1.0, 1.0) * 32768.0
        fl, fh = 400, 160
        if x.size < fl:
            x = np.pad(x, (0, fl - x.size))
        nf = 1 + (x.size - fl) // fh
        frames = x[np.arange(fl)[None, :] + (np.arange(nf) * fh)[:, None]].copy()
        frames -= frames.mean(axis=1, keepdims=True)
        pre = np.empty_like(frames)
        pre[:, 0] = frames[:, 0] * 0.03
        pre[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]
        pre *= (np.hanning(fl) ** 0.85)[None, :]
        spec = np.fft.rfft(pre, n=512, axis=1)
        feats = np.log(np.maximum(((spec.real ** 2) + (spec.imag ** 2)) @ fb_80.T, np.finfo(np.float64).eps))
        feats -= feats.mean(axis=0, keepdims=True)
        return feats.astype(np.float32)

    def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        return 0.0 if (na <= 1e-12 or nb <= 1e-12) else float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb))

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(wespk_path), sess_options=so, providers=["CPUExecutionProvider"])
    in_n, out_n = sess.get_inputs()[0].name, sess.get_outputs()[0].name

    def embed_wesp(x16: np.ndarray) -> np.ndarray:
        return np.asarray(sess.run([out_n], {in_n: fbank_80(x16)[None, :, :]})[0][0], dtype=np.float32)

    wesp_anchors: dict[str, np.ndarray] = {}
    for d in (staging / "refs", anc_dir):
        for wp in sorted(d.glob("*.wav")):
            a, sr = sf.read(wp, dtype="float32", always_2d=False)
            if a.ndim == 2:
                a = a.mean(axis=1)
            wesp_anchors[wp.stem] = embed_wesp(resample_audio(a, sr, 16000))
    print(f"[qc] loaded {len(wesp_anchors)} WeSpeaker anchors", flush=True)

    whisper = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16", num_workers=whisper_workers, download_root="/tmp/hf_cache/whisper")

    def _one(r: dict[str, Any]) -> dict[str, Any]:
        ap = raw_root / r["audio"]
        cp = (raw_root / r["codes"]) if r.get("codes") else None
        if not ap.is_file():
            return {"row": r, "ok": False, "reasons": ["missing_audio"], "dur": 0.0, "wer_w": 1.0, "wespk": None, "dig_rec": None}
        audio, sr = sf.read(ap, dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        dur = audio.size / sr if sr else 0.0
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        dc = float(np.mean(audio)) if audio.size else 0.0
        codes_ok, codes_err = False, None
        if cp is None or not cp.is_file():
            codes_err = "missing_codes"
        else:
            try:
                c = np.load(cp, allow_pickle=False)
                ef = math.ceil(audio.size / FRAME_HOP) if audio.size else 0
                if c.ndim != 2 or c.shape[1] != 10 or c.size == 0 or int(c.min()) < 0 or int(c.max()) >= 4096:
                    codes_err = "codes_bad"
                elif abs(int(c.shape[0]) - ef) > 1:
                    codes_err = "codes_len_mismatch"
                else:
                    codes_ok = True
            except Exception:
                codes_err = "codes_load_err"

        bucket = r.get("bucket", "neutral")
        voice = r.get("voice", "")
        max_dur = MAX_DUR_SHORT_ACK_S if bucket == "short_ack" else MAX_DUR_S
        missing_anc = voice not in wesp_anchors
        reasons: list[str] = []
        if r.get("empty"):
            reasons.append("teacher_empty")
        if r.get("runaway"):
            reasons.append("teacher_runaway")
        if dur < MIN_DUR_S or peak < 0.001:
            reasons.append("empty_or_too_short")
        if dur > max_dur:
            reasons.append("too_long_short_ack" if bucket == "short_ack" else "too_long_runaway")
        if bucket == "short_ack" and _has_post_gap_babble(audio, sr):
            reasons.append("short_ack_post_gap_babble")
        if peak >= 0.999:
            reasons.append("clipped")
        if abs(dc) >= 0.01:
            reasons.append("dc_offset")
        if not codes_ok:
            reasons.append(codes_err or "codes_invalid")
        if missing_anc:
            reasons.append("missing_anchor")

        wer_w, wespk_val, dig_rec = 1.0, None, None
        if not reasons:
            x16 = resample_audio(audio, sr, 16000)
            segs, _ = whisper.transcribe(x16, language="en", beam_size=1, temperature=0.0, vad_filter=False, without_timestamps=True, condition_on_previous_text=False)
            hyp_w = " ".join(s.text.strip() for s in segs if s.text.strip()).strip()
            is_adv = bucket == "adversarial"
            wer_w = _compute_wer(r["plain_text"], hyp_w, itn=is_adv)
            if is_adv:
                dig_rec = _digit_recall(r["plain_text"], hyp_w)
                if dig_rec < MIN_DIGIT_RECALL_ADV:
                    reasons.append(f"adv_digit_recall({dig_rec:.2f})")
                if wer_w > MAX_WER_ADVERSARIAL_ITN:
                    reasons.append(f"wer_exceeded_itn({wer_w:.3f})")
            else:
                wer_lim = 0.0 if bucket in ("short_ack", "literal_negative") else MAX_WER_GENERAL
                if wer_w > wer_lim:
                    reasons.append(f"wer_exceeded({wer_w:.3f})")
            if _compute_tag_read_aloud(r.get("tags") or [], r["plain_text"], hyp_w):
                reasons.append("tag_read_aloud")
            if _compute_clause_drop(r["plain_text"], hyp_w, itn=is_adv):
                reasons.append("clause_or_repeat_drop")
            if _compute_literal_ok(r.get("target_literal_words") or [], hyp_w) is False:
                reasons.append("literal_word_missing")
            wespk_val = round(cos_sim(embed_wesp(x16), wesp_anchors[voice]), 4)
            floor = MIN_WESPK_SHORT_ACK if (bucket == "short_ack" and dur < SHORT_ACK_DUR_CUTOFF_S) else (MIN_WESPK_EXPRESSIVE if bucket == "expressive" else MIN_WESPK_NORMAL)
            # Note: genuine unvoiced [whisper] naturally lowers WeSpeaker speaker sim vs voiced neutral anchor!
            if "[whisper]" in (r.get("text") or ""):
                floor = min(floor, 0.35)
            if wespk_val < floor:
                reasons.append(f"low_wespk({wespk_val:.3f}<{floor:.2f})")
        return {"row": r, "ok": len(reasons) == 0, "reasons": reasons, "dur": dur, "wer_w": wer_w, "wespk": wespk_val, "dig_rec": dig_rec}

    clean_rows: list[str] = []
    reject_counts: dict[str, int] = {}
    bucket_stats: dict[str, dict[str, int]] = {}
    whisper_kept = 0
    kept = 0
    kept_s = 0.0
    t_loop = time.monotonic()

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(8, whisper_workers + 2)) as pool:
        for i, item in enumerate(pool.map(_one, rows, chunksize=8), 1):
            r = item["row"]
            bk = r.get("bucket", "neutral")
            bs = bucket_stats.setdefault(bk, {"total": 0, "kept": 0})
            bs["total"] += 1
            if item["ok"]:
                kept += 1
                kept_s += item["dur"]
                bs["kept"] += 1
                if "[whisper]" in (r.get("text") or ""):
                    whisper_kept += 1
                clean_rows.append(json.dumps({
                    "prompt_id": r.get("prompt_id"),
                    "audio": r["audio"],
                    "codes": r["codes"],
                    "text": r["text"],
                    "plain_text": r["plain_text"],
                    "speaker": r["voice"],
                    "speaker_type": r.get("speaker_type", "unknown"),
                    "bucket": bk,
                    "duration_s": round(item["dur"], 4),
                    "wer_w": item["wer_w"],
                    "wespk": item["wespk"],
                    "digit_recall": item["dig_rec"],
                }, ensure_ascii=False))
            else:
                for rs in item["reasons"]:
                    b = rs.split("(", 1)[0]
                    reject_counts[b] = reject_counts.get(b, 0) + 1
            if i in (1, 100) or i % 2000 == 0 or i == len(rows):
                el = max(1e-6, time.monotonic() - t_loop)
                print(f"[qc] {i}/{len(rows)} kept={kept} ({kept/i*100:.1f}%) wh_kept={whisper_kept} clean_h={kept_s/3600:.2f} rate={i/el:.1f}/s", flush=True)

    del whisper
    gc.collect()
    torch.cuda.empty_cache()

    el = time.monotonic() - t0
    report = {
        "schema": "voiceai.v15_qc_report/1",
        "shards": shard_names,
        "anchors_loaded": len(wesp_anchors),
        "total": len(rows),
        "kept": kept,
        "yield_pct": round(kept / max(1, len(rows)) * 100.0, 2),
        "whisper_kept": whisper_kept,
        "clean_audio_hours": round(kept_s / 3600.0, 4),
        "bucket_stats": {k: {**v, "yield_pct": round(v["kept"] / max(1, v["total"]) * 100.0, 2)} for k, v in sorted(bucket_stats.items())},
        "reject_counts": dict(sorted(reject_counts.items(), key=lambda kv: -kv[1])),
        "elapsed_s": round(el, 1),
        "est_l40s_usd": round((el / 3600.0) * L40S_HOURLY_USD, 3),
    }
    clean_p = out_dir / "manifest_clean_v15.jsonl"
    clean_p.write_text("\n".join(clean_rows) + ("\n" if clean_rows else ""), encoding="utf-8")
    (out_dir / "v15_qc_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return clean_p, report


def run_pack(raw_root: pathlib.Path, staging: pathlib.Path, anc_dir: pathlib.Path, clean_manifest: pathlib.Path, out_dir: pathlib.Path) -> tuple[pathlib.Path, dict[str, Any]]:
    import numpy as np
    import soundfile as sf
    import soxr
    import torch
    from huggingface_hub import snapshot_download

    t0 = time.monotonic()
    rng = random.Random(SEED)
    mini_root = pathlib.Path("/tmp/zonos3_mini")
    base_model = mini_root / "lm" / "zonos3_mini"
    snapshot_download(repo_id=MINI_REPO, allow_patterns=["lm/zonos3_mini/*", "speaker_encoders/*", "registries/*"], local_dir=str(mini_root))
    reg_path = mini_root / "registries" / "speaker_encoder_registry.json"
    if reg_path.is_file():
        os.environ["ZONOS3_SPEAKER_ENCODER_REGISTRY"] = str(reg_path)

    sys.path.insert(0, "/opt/ZONOS3_finetuning")
    import data as zdata  # noqa: E402
    import preprocess as pp  # noqa: E402
    from zonos3.models.mect_speaker import MECTFbankSpeakerEmbedding, registry_entry  # noqa: E402

    rows = [json.loads(l) for l in clean_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows, cap_stats = _stratified_cap_voiceai(rows, MAX_VOICEAI_TOTAL, SEED)
    print(f"[pack] after VoiceAI cap ({MAX_VOICEAI_TOTAL}): {len(rows)} clips | cap_stats={cap_stats}", flush=True)

    params = json.loads((base_model / "params.json").read_text(encoding="utf-8"))
    model_cfg = params.get("model", params)
    tokenizer, offset = pp.load_tokenizer(base_model, params)

    entry = registry_entry(model_cfg["speaker_embedding_codec"])
    ckpt_rel = str(entry.get("checkpoint", ""))
    if ckpt_rel and not ckpt_rel.startswith("hf://") and not pathlib.Path(ckpt_rel).is_absolute():
        entry["checkpoint"] = str(mini_root / ckpt_rel)
    os.chdir(str(mini_root))
    spk_enc = MECTFbankSpeakerEmbedding(entry, device="cuda:0")
    spk_enc.eval()

    # Precompute 192-d MECT for EVERY clean neutral anchor (VoiceAI + synthetic!)
    anchor_mect: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        for d in (staging / "refs", anc_dir):
            for wp in sorted(d.glob("*.wav")):
                w, sr = sf.read(wp, dtype="float32", always_2d=False)
                mono = w.mean(axis=1).astype(np.float32) if w.ndim == 2 else np.asarray(w, dtype=np.float32)
                a44 = soxr.resample(mono, sr, CODEC_RATE, quality="HQ") if sr != CODEC_RATE else mono
                emb = spk_enc(torch.from_numpy(np.ascontiguousarray(a44, dtype=np.float32)), CODEC_RATE).reshape(-1).cpu().float()
                if emb.shape == (192,) and torch.isfinite(emb).all():
                    anchor_mect[wp.stem] = emb
    print(f"[pack] precomputed {len(anchor_mect)} neutral anchor MECT embeddings", flush=True)

    base_examples: list[dict[str, Any]] = []
    base_meta: list[tuple[str, bool]] = []  # (bucket, is_whisper)
    skipped: dict[str, int] = {}
    anchor_swaps = 0
    cond_cleared = 0
    sa_trimmed = 0

    def _load(r: dict[str, Any]) -> dict[str, Any]:
        text = (r.get("text") or "").strip()
        if not text:
            return {"skip": "empty_text"}
        text_norm = " ".join(text.split())
        text_ids = [t + offset for t in tokenizer.encode(text_norm, add_special_tokens=False).ids]
        if not text_ids:
            return {"skip": "empty_text_ids"}
        ap, cp = raw_root / r["audio"], raw_root / r["codes"]
        if not ap.is_file() or not cp.is_file():
            return {"skip": "missing_file"}
        codes = np.load(cp, allow_pickle=False)
        if codes.ndim != 2 or codes.shape[1] != 10 or codes.size == 0 or int(codes.min()) < 0 or int(codes.max()) >= 4096:
            return {"skip": "codes_bad"}
        wav, sr = sf.read(ap, dtype="float32", always_2d=False)
        mono = wav.mean(axis=1).astype(np.float32) if wav.ndim == 2 else np.asarray(wav, dtype=np.float32)
        audio44 = soxr.resample(mono, sr, CODEC_RATE, quality="HQ") if sr != CODEC_RATE else mono
        audio44 = np.ascontiguousarray(audio44, dtype=np.float32)
        pk = float(np.max(np.abs(audio44))) if audio44.size else 0.0
        if pk > 1.0:
            audio44 = audio44 / pk
        if abs(int(codes.shape[0]) - math.ceil(audio44.shape[0] / FRAME_HOP)) > 1:
            return {"skip": "frame_mismatch"}
        bk = str(r.get("bucket", "neutral"))
        trimmed_f = 0
        if bk == "short_ack":
            codes, audio44, trimmed_f = trim_short_ack_tail(codes, audio44)
        dur = audio44.shape[0] / float(CODEC_RATE)
        if dur < 0.25:
            return {"skip": "too_short_after_trim"}
        has_tags = bool(_TAG_RE.search(text_norm))
        # Kill [whisper]/expressive conditioning shortcut: set conditions=None on 100% of tagged clips!
        if has_tags:
            conditions = None
            meas = {}
        else:
            meas = {
                "loudness": pp.integrated_loudness(audio44, CODEC_RATE),
                "fmax": pp.bandwidth_60db(audio44, CODEC_RATE),
                "speaking_rate": len(text_norm.encode("utf-8")) / dur,
            }
            conditions = pp.condition_buckets(meas, params)
        return {
            "r": r, "bk": bk, "has_tags": has_tags, "is_whisper": "[whisper]" in text_norm,
            "text_norm": text_norm, "text_ids": text_ids, "codes": codes, "audio44": audio44,
            "dur": dur, "trimmed_f": trimmed_f, "conditions": conditions, "meas": meas,
        }

    with torch.inference_mode(), concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(rows), 64):
            for it in pool.map(_load, rows[start : start + 64]):
                if "skip" in it:
                    skipped[it["skip"]] = skipped.get(it["skip"], 0) + 1
                    continue
                r, bk = it["r"], it["bk"]
                spk = str(r["speaker"])
                swap_p = ANCHOR_SWAP_EXPRESSIVE_SHORT if bk in ("expressive", "short_ack") else ANCHOR_SWAP_OTHER
                if spk in anchor_mect and rng.random() < swap_p:
                    emb = anchor_mect[spk].clone()
                    anchor_swaps += 1
                else:
                    emb = spk_enc(torch.from_numpy(it["audio44"]), CODEC_RATE).reshape(-1).cpu().float()
                    if emb.shape != (192,) or not torch.isfinite(emb).all():
                        skipped["bad_emb"] = skipped.get("bad_emb", 0) + 1
                        continue
                if it["conditions"] is None:
                    cond_cleared += 1
                if it["trimmed_f"] > 0:
                    sa_trimmed += 1
                base_examples.append({
                    "codes": torch.from_numpy(np.ascontiguousarray(it["codes"], dtype=np.int16)),
                    "text": it["text_norm"],
                    "text_raw": r["text"],
                    "text_ids": it["text_ids"],
                    "speaker": spk,
                    "speaker_embedding": emb,
                    "conditions": it["conditions"],
                    "measurements": it["meas"],
                    "duration": float(it["dur"]),
                    "segment_id": len(base_examples),
                    "source": str(r.get("prompt_id") or r["audio"]),
                })
                base_meta.append((bk, it["is_whisper"]))

    # Upsample balance (Seat 1 fix): short_ack 1x (no dup!), non-whisper expressive 1.5x, [whisper] 2.5x
    final_exs: list[dict[str, Any]] = []
    bucket_counts: dict[str, int] = {}
    whisper_total = 0
    exp_added, wh_added = 0, 0
    for ex, (bk, is_wh) in zip(base_examples, base_meta):
        ex["segment_id"] = len(final_exs)
        final_exs.append(ex)
        bucket_counts[bk] = bucket_counts.get(bk, 0) + 1
        if is_wh:
            whisper_total += 1
        n_extra = 0
        if is_wh:
            # 2.5x total: +1 guaranteed + 50% chance of +1 more
            n_extra = 1 + (1 if rng.random() < 0.5 else 0)
        elif bk == "expressive":
            # 1.5x total: 50% chance of +1 extra copy
            n_extra = 1 if rng.random() < 0.5 else 0
        for ci in range(n_extra):
            dup_emb = anchor_mect[ex["speaker"]].clone() if ex["speaker"] in anchor_mect else ex["speaker_embedding"].clone()
            final_exs.append({
                **ex,
                "codes": ex["codes"].clone(),
                "speaker_embedding": dup_emb,
                "conditions": None,  # Ensure zero loudness/fmax shortcut on every expressive copy
                "segment_id": len(final_exs),
                "source": f"{ex['source']}#dup{ci+2}",
            })
            bucket_counts[bk] = bucket_counts.get(bk, 0) + 1
            if is_wh:
                wh_added += 1
                whisper_total += 1
            else:
                exp_added += 1

    out_pt = out_dir / "v15_synth_balanced.pt"
    n_spks = len({e["speaker"] for e in final_exs})
    hours = sum(e["duration"] for e in final_exs) / 3600.0
    voiceai_final = sum(1 for e in final_exs if not e["speaker"].startswith(("v1_syn_", "v15_syn_")))
    exp_total = bucket_counts.get("expressive", 0)
    payload = {
        "examples": final_exs,
        "metadata": {
            "tag": "v15_synth_balanced_v2",
            "base_model": str(base_model),
            "audio_codec": model_cfg["audio_codec"],
            "speaker_embedding_codec": model_cfg["speaker_embedding_codec"],
            "direct_codes": True,
            "normalized": False,
            "anchor_mect_swap": True,
            "anchor_swap_expressive_short": ANCHOR_SWAP_EXPRESSIVE_SHORT,
            "tagged_conditions_cleared": True,
            "post_gap_babble_filter": True,
            "short_ack_max_s": MAX_DUR_SHORT_ACK_S,
            "voiceai_cap": MAX_VOICEAI_TOTAL,
            "hours": hours,
            "speakers": n_spks,
        },
    }
    torch.save(payload, out_pt)
    tok_cfg = zdata.TokenConfig.from_params(params)
    max_seq = max(zdata.example_length(e, tok_cfg, speaker_row=True) for e in final_exs)
    el = time.monotonic() - t0
    report = {
        "schema": "voiceai.v15_pack_report/2",
        "pt_filename": out_pt.name,
        "size_mb": round(out_pt.stat().st_size / (1024 * 1024), 2),
        "base_examples": len(base_examples),
        "final_examples": len(final_exs),
        "voiceai_cap_stats": cap_stats,
        "voiceai_share_pct": round(voiceai_final / max(1, len(final_exs)) * 100.0, 2),
        "expressive_share_pct": round(exp_total / max(1, len(final_exs)) * 100.0, 2),
        "whisper_share_pct": round(whisper_total / max(1, len(final_exs)) * 100.0, 2),
        "speakers": n_spks,
        "hours": round(hours, 4),
        "max_seq_len": int(max_seq),
        "anchor_swaps": anchor_swaps,
        "anchor_swap_expressive_short": ANCHOR_SWAP_EXPRESSIVE_SHORT,
        "tagged_conditions_cleared": cond_cleared,
        "short_ack_clips_trimmed": sa_trimmed,
        "short_ack_upsampled_added": 0,
        "expressive_upsampled_added": exp_added,
        "whisper_upsampled_added": wh_added,
        "whisper_total_examples": whisper_total,
        "bucket_counts": dict(sorted(bucket_counts.items())),
        "skipped": skipped,
        "elapsed_s": round(el, 1),
        "est_l40s_usd": round((el / 3600.0) * L40S_HOURLY_USD, 3),
    }
    (out_dir / "v15_pack_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return out_pt, report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--staging-dir", default="/staging")
    p.add_argument("--whisper-workers", type=int, default=6)
    args = p.parse_args()

    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN") or None
    if not token:
        raise RuntimeError("HF_TOKEN secret is required.")
    api = HfApi(token=token)
    staging = pathlib.Path(args.staging_dir)
    raw_root = pathlib.Path("/tmp/v15_raw")
    out_dir = pathlib.Path("/tmp/v15_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    anc_dir, rows, shard_names = _extract_all(staging, raw_root, api, token)
    clean_p, qc_rep = run_qc(raw_root, staging, anc_dir, rows, shard_names, out_dir, args.whisper_workers)
    _upload_file(api, out_dir / "v15_qc_report.json", "v15/v15_qc_report.json", "upload v15_qc_report.json")
    out_pt, pack_rep = run_pack(raw_root, staging, anc_dir, clean_p, out_dir)
    _upload_file(api, out_dir / "v15_pack_report.json", "v15/v15_pack_report.json", "upload v15_pack_report.json")
    _upload_file(api, out_pt, "v15/v15_synth_balanced.pt", "upload v15_synth_balanced.pt")
    print(f"[hf-v15-qc-pack] ALL DONE kept={qc_rep['kept']} final={pack_rep['final_examples']} spks={pack_rep['speakers']} wh={pack_rep['whisper_total_examples']}", flush=True)


if __name__ == "__main__":
    main()
