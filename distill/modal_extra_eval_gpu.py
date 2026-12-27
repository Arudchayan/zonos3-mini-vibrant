"""Modal L4 Extra Evaluator: UTMOSv2 (with wget!) + real_human_20 + raw-vs-reencoded sweep36.

Runs 3 high-value eval tasks in a single L4 GPU boot (~$0.08):
  1. Re-score existing `/vol/eval_v1_bundle/v1_eval_bundle.tar` with `UTMOSv2` (primary MOS) so
     `v1_base_stock_p3`, `v1_s2a_mix_p3`, `v1_s2b_mix_p3`, `v1_s2a_q8_p3`, `v1_teacher_61b_ceiling`
     all have verified `UTMOSv2` scores alongside `utmos22_strong`.
  2. Score `/vol/eval_v1_bundle/extra_eval_bundle.tar`:
     - `real_human_20` (20 CC-BY-4.0 LibriSpeech speakers x 5 prompts x engines: Whisper-Turbo WER,
       WeSpk vs `refs/ls_*.wav`, -23 LUFS prosody incl. [whisper] spectral tilt/F0, UTMOSv2 + utmos22)
     - `reencoded_sw36` (`v1_s1b_reencoded_sw36` vs `v1_s1b_inline_sw36` matched sweep36 causal control!)

Usage:
    uvx --from modal modal run distill/modal_extra_eval_gpu.py --mode v1_utmosv2
    uvx --from modal modal run distill/modal_extra_eval_gpu.py --mode extra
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

APP_NAME = "voiceai-zonos3-extra-eval"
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


def _wer(refs: list[str], hyps: list[str]) -> float:
    from jiwer import wer

    pairs = [(_norm(r), _norm(h)) for r, h in zip(refs, hyps) if _norm(r)]
    if not pairs:
        return 0.0
    return round(float(wer([p[0] for p in pairs], [p[1] for p in pairs])), 4)


def _load_prosody_and_wesp(wespk_path: pathlib.Path):
    import numpy as np
    import onnxruntime as ort
    import pyloudnorm as pyln
    from scipy.signal import resample_poly

    def resample(audio: np.ndarray, sr0: int, sr1: int) -> np.ndarray:
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        if sr0 == sr1 or a.size == 0:
            return a
        g = math.gcd(int(sr0), int(sr1))
        return np.asarray(resample_poly(a, int(sr1) // g, int(sr0) // g), dtype=np.float32)

    def mel_fb(sr: int = 16000, n_fft: int = 512, n_mels: int = 80) -> np.ndarray:
        ff = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float64)
        lm, hm = 1127.0 * np.log(1.0 + 20.0 / 700.0), 1127.0 * np.log(1.0 + 7600.0 / 700.0)
        hz = 700.0 * (np.exp(np.linspace(lm, hm, n_mels + 2, dtype=np.float64) / 1127.0) - 1.0)
        fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
        for m in range(n_mels):
            l, c, r = hz[m], hz[m + 1], hz[m + 2]
            up = (ff - l) / (c - l) if c > l else np.zeros_like(ff)
            dn = (r - ff) / (r - c) if r > c else np.zeros_like(ff)
            fb[m] = np.maximum(0.0, np.minimum(up, dn))
        return fb

    fb80 = mel_fb()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(wespk_path), sess_options=so, providers=["CPUExecutionProvider"])
    in_n, out_n = sess.get_inputs()[0].name, sess.get_outputs()[0].name

    def embed_wesp(x16: np.ndarray) -> np.ndarray:
        x = np.clip(np.asarray(x16, dtype=np.float64).reshape(-1), -1.0, 1.0) * 32768.0
        fl, fh = 400, 160
        if x.size < fl:
            x = np.pad(x, (0, fl - x.size))
        nf = 1 + (x.size - fl) // fh
        fr = x[np.arange(fl)[None, :] + (np.arange(nf) * fh)[:, None]].copy()
        fr -= fr.mean(axis=1, keepdims=True)
        pre = np.empty_like(fr)
        pre[:, 0] = fr[:, 0] * 0.03
        pre[:, 1:] = fr[:, 1:] - 0.97 * fr[:, :-1]
        pre *= (np.hanning(fl) ** 0.85)[None, :]
        spec = np.fft.rfft(pre, n=512, axis=1)
        f = np.log(np.maximum(((spec.real ** 2) + (spec.imag ** 2)) @ fb80.T, np.finfo(np.float64).eps))
        f -= f.mean(axis=0, keepdims=True)
        return np.asarray(sess.run([out_n], {in_n: f.astype(np.float32)[None, :, :]})[0][0], dtype=np.float32)

    def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        return 0.0 if (na <= 1e-12 or nb <= 1e-12) else float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb))

    def prosody(audio: np.ndarray, sr: int) -> dict[str, Any]:
        """Unified -23 LUFS prosody matching benchmarks/eval_v1_metrics.py bit-for-bit."""
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return {"rms_dr_db": 0.0, "spectral_tilt_db": 0.0, "f0_iqr_st": None, "breath_floor_norm": 0.0, "lufs": None}
        lufs = None
        if arr.size >= int(sr * 0.4):
            try:
                val = float(pyln.Meter(sr).integrated_loudness(arr.astype(np.float64)))
                if math.isfinite(val):
                    lufs = val
            except Exception:
                lufs = None
        if lufs is None:
            rms0 = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
            gain = (10.0 ** (-23.0 / 20.0)) / max(rms0, 1e-8) if rms0 > 1e-8 else 1.0
        else:
            gain = 10.0 ** ((-23.0 - lufs) / 20.0)
        pk = float(np.max(np.abs(arr)))
        if pk > 1e-8:
            gain = min(gain, 0.98 / pk)
        norm = np.clip(arr * gain, -0.98, 0.98).astype(np.float32)

        hop10 = max(1, int(round(sr * 0.01)))
        nf10 = norm.size // hop10
        if nf10 == 0:
            return {"rms_dr_db": 0.0, "spectral_tilt_db": 0.0, "f0_iqr_st": None, "breath_floor_norm": 0.0, "lufs": round(lufs, 2) if lufs is not None else None}
        fr10 = norm[: nf10 * hop10].reshape(nf10, hop10)
        db = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(np.square(fr10, dtype=np.float64), axis=1)), 1e-9))
        active = db[db >= -45.0]
        rms_dr = float(np.percentile(active, 95) - np.percentile(active, 10)) if active.size >= 4 else 0.0
        breath = float(np.mean((db >= -58.0) & (db <= -42.0)))

        # Spectral tilt & F0 IQR @ 16 kHz (0-1000 Hz vs 1000-4000 Hz sum, exact match to eval_v1_metrics.py)
        x16 = resample(norm, sr, 16000) if sr != 16000 else norm
        sr16, fl, fh, n_fft = 16000, 640, 160, 1024
        tilt_vals: list[float] = []
        f0s: list[float] = []
        if x16.size >= fl:
            n_fr = 1 + (x16.size - fl) // fh
            win = np.hanning(fl).astype(np.float64)
            freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr16)
            low_m = (freqs >= 0.0) & (freqs < 1000.0)
            high_m = (freqs >= 1000.0) & (freqs <= 4000.0)
            min_lag, max_lag = max(1, int(round(sr16 / 400.0))), int(round(sr16 / 60.0))
            for fi in range(n_fr):
                s0 = fi * fh
                seg = x16[s0 : s0 + fl].astype(np.float64)
                if 20.0 * math.log10(max(math.sqrt(float(np.mean(seg * seg))), 1e-9)) < -45.0:
                    continue
                spec = np.fft.rfft((seg - seg.mean()) * win, n=n_fft)
                pwr = (spec.real ** 2) + (spec.imag ** 2)
                e_low, e_high = float(np.sum(pwr[low_m])), float(np.sum(pwr[high_m]))
                tilt_vals.append(10.0 * math.log10((e_low + 1e-12) / (e_high + 1e-12)))
                ac = np.fft.irfft(pwr, n=n_fft)
                if float(ac[0]) > 1e-12:
                    search = ac[min_lag : max_lag + 1] / float(ac[0])
                    if search.size > 0:
                        rel_i = int(np.argmax(search))
                        if float(search[rel_i]) >= 0.55:
                            f0s.append(sr16 / float(min_lag + rel_i))
        f0_iqr = None
        if len(f0s) >= 3:
            f0a = np.asarray(f0s, dtype=np.float64)
            q25, q75 = float(np.percentile(f0a, 25)), float(np.percentile(f0a, 75))
            f0_iqr = round(float(12.0 * math.log2(q75 / q25)), 4) if q25 > 0 else None
        tilt = float(np.mean(tilt_vals)) if tilt_vals else 0.0
        return {
            "lufs": round(lufs, 2) if lufs is not None else None,
            "rms_dr_db": round(rms_dr, 4),
            "spectral_tilt_db": round(tilt, 4),
            "f0_iqr_st": f0_iqr,
            "breath_floor_norm": round(breath, 5),
        }

    return resample, embed_wesp, cos_sim, prosody


def _score_mos_both(paths: list[tuple[str, pathlib.Path]]) -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, float]]]:
    import soundfile as sf
    import torch
    import utmosv2
    from scipy.signal import resample_poly

    t0 = time.monotonic()
    u2_map: dict[str, float] = {}
    u22_map: dict[str, float] = {}
    ab_map: dict[str, dict[str, float]] = {}
    m2 = utmosv2.create_model(pretrained=True, device="cuda")
    print(f"[mos] UTMOSv2 loaded in {time.monotonic()-t0:.1f}s; scoring {len(paths)} clips...", flush=True)
    for rel, wp in paths:
        sc = m2.predict(input_path=str(wp), verbose=False)
        if isinstance(sc, list) and sc and isinstance(sc[0], dict) and "predicted_mos" in sc[0]:
            u2_map[rel] = round(float(sc[0]["predicted_mos"]), 4)
        else:
            u2_map[rel] = round(float(sc), 4)
    del m2
    torch.cuda.empty_cache()
    print(f"[mos] UTMOSv2 done in {time.monotonic()-t0:.1f}s", flush=True)

    smos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).cuda().eval()
    with torch.inference_mode():
        for rel, wp in paths:
            wav, sr = sf.read(wp, dtype="float32", always_2d=False)
            if wav.ndim == 2:
                wav = wav.mean(axis=1)
            if sr != 16000:
                g = math.gcd(int(sr), 16000)
                wav = resample_poly(wav, 16000 // g, int(sr) // g).astype("float32")
            u22_map[rel] = round(float(smos(torch.from_numpy(wav).unsqueeze(0).cuda(), 16000).item()), 4)
    del smos
    torch.cuda.empty_cache()
    print(f"[mos] utmos22_strong done in {time.monotonic()-t0:.1f}s", flush=True)

    # Meta audiobox_aesthetics (CE = Content Enjoyment, PQ = Production Quality), batched via tensor under key "path" (no torchcodec!)
    import numpy as np
    from audiobox_aesthetics.infer import initialize_predictor

    pred = initialize_predictor()
    for i0 in range(0, len(paths), 24):
        chunk = paths[i0 : i0 + 24]
        items = []
        for _, wp in chunk:
            w, sr = sf.read(wp, dtype="float32", always_2d=False)
            if w.ndim == 2:
                w = w.mean(axis=1)
            w_t = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)).unsqueeze(0)
            items.append({"path": w_t, "sample_rate": int(sr)})
        preds = pred.forward(items)
        for (rel, _), pr in zip(chunk, preds):
            ab_map[rel] = {k: round(float(v), 4) for k, v in pr.items() if isinstance(v, (int, float))}
    print(f"[mos] audiobox_aesthetics done ({len(ab_map)}/{len(paths)} clips) in {time.monotonic()-t0:.1f}s", flush=True)
    if len(paths) > 0 and len(ab_map) == 0:
        raise RuntimeError(f"audiobox_aesthetics produced 0/{len(paths)} predictions; refusing silent null output")
    if len(paths) > 0 and not any("CE" in v and "PQ" in v for v in ab_map.values()):
        raise RuntimeError(f"audiobox_aesthetics predictions missing CE/PQ keys (sample={next(iter(ab_map.values()), None)})")
    return u2_map, u22_map, ab_map


@app.function(image=eval_image, gpu="L4", cpu=4, memory=16384, timeout=1800, volumes={VOL_PATH: vol})
def score_v1_utmosv2() -> dict[str, Any]:
    import numpy as np

    t0 = time.monotonic()
    tar_p = pathlib.Path(VOL_PATH) / "eval_v1_bundle" / "v1_eval_bundle.tar"
    work = pathlib.Path("/tmp/v1_u2")
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_p, "r") as tf:
        tf.extractall(work)
    eval_rows = {json.loads(l)["id"]: json.loads(l) for l in (work / "eval_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    meta = json.loads((work / "bundle_meta.json").read_text(encoding="utf-8"))

    paths: list[tuple[str, pathlib.Path]] = []
    for rid, rinfo in meta["runs"].items():
        for rec in rinfo["records"]:
            rel = rec.get("bundle_audio")
            if rel and (work / rel).is_file():
                paths.append((rel, work / rel))
    u2_map, u22_map, ab_map = _score_mos_both(paths)

    summaries: dict[str, Any] = {}
    for rid, rinfo in meta["runs"].items():
        by_b: dict[str, list[float]] = {}
        by_b_ce: dict[str, list[float]] = {}
        by_b_pq: dict[str, list[float]] = {}
        all_u2, all_u22, all_ce, all_pq = [], [], [], []
        for rec in rinfo["records"]:
            rel = rec.get("bundle_audio")
            bk = eval_rows[rec["id"]]["bucket"]
            if rel in u2_map:
                all_u2.append(u2_map[rel])
                all_u22.append(u22_map[rel])
                by_b.setdefault(bk, []).append(u2_map[rel])
            if rel in ab_map:
                if "CE" in ab_map[rel]:
                    all_ce.append(ab_map[rel]["CE"])
                    by_b_ce.setdefault(bk, []).append(ab_map[rel]["CE"])
                if "PQ" in ab_map[rel]:
                    all_pq.append(ab_map[rel]["PQ"])
                    by_b_pq.setdefault(bk, []).append(ab_map[rel]["PQ"])
        summaries[rid] = {
            "n_total": len(rinfo["records"]),
            "n": len(all_u2),
            "utmosv2_mean": round(float(np.mean(all_u2)), 4) if all_u2 else None,
            "utmos22_mean": round(float(np.mean(all_u22)), 4) if all_u22 else None,
            "audiobox_ce_mean": round(float(np.mean(all_ce)), 4) if all_ce else None,
            "audiobox_pq_mean": round(float(np.mean(all_pq)), 4) if all_pq else None,
            "utmosv2_by_bucket": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_b.items())},
            "audiobox_ce_by_bucket": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_b_ce.items())},
            "audiobox_pq_by_bucket": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_b_pq.items())},
        }
    el = time.monotonic() - t0
    return {"schema": "voiceai.v1_utmosv2/2", "elapsed_s": round(el, 1), "est_l4_usd": round((el / 3600.0) * L4_HOURLY_USD, 4), "summaries": summaries}


@app.function(image=eval_image, gpu="L4", cpu=4, memory=16384, timeout=2400, volumes={VOL_PATH: vol})
def score_extra_bundle(bundle_name: str = "extra_eval_bundle.tar") -> dict[str, Any]:
    import ctypes, glob, os, site
    import numpy as np
    import soundfile as sf
    import torch
    from faster_whisper import WhisperModel

    # preload nvidia libs for ctranslate2
    for base in site.getsitepackages():
        for sub in ("nvidia/cublas/lib", "nvidia/cudnn/lib"):
            d = pathlib.Path(base) / sub
            if d.is_dir():
                for pat in ("libcublasLt.so*", "libcublas.so*", "libcudnn*.so*"):
                    for so_f in sorted(glob.glob(f"{d}/{pat}")):
                        try:
                            ctypes.CDLL(so_f, mode=ctypes.RTLD_GLOBAL)
                        except OSError:
                            pass

    t0 = time.monotonic()
    tar_p = pathlib.Path(VOL_PATH) / "eval_v1_bundle" / bundle_name
    work = pathlib.Path("/tmp/extra_eval")
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_p, "r") as tf:
        tf.extractall(work)

    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    wespk_p = pathlib.Path(VOL_PATH) / "eval" / "wespeaker.onnx"
    if not wespk_p.is_file():
        wespk_p = work / "wespeaker.onnx"
    resample, embed_wesp, cos_sim, prosody = _load_prosody_and_wesp(wespk_p)

    # Anchor embeddings for real_human_20 + 6 VoiceAI voices + Seed-TTS-eval refs
    anchors: dict[str, np.ndarray] = {}
    for adir in (work / "rh_refs", work / "voiceai_refs", work / "seed_refs"):
        if adir.is_dir():
            for wp in sorted(adir.glob("*.wav")):
                w, sr = sf.read(wp, dtype="float32", always_2d=False)
                if w.ndim == 2:
                    w = w.mean(axis=1)
                anchors[wp.stem] = embed_wesp(resample(w, sr, 16000))

    whisper = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16", num_workers=4)

    all_items = list(manifest.get("real_human", [])) + list(manifest.get("reencoded_sw36", [])) + list(manifest.get("sota_public", []))
    mos_paths: list[tuple[str, pathlib.Path]] = []
    scored: dict[str, dict[str, Any]] = {}
    for it in all_items:
        rel = it.get("bundle_audio")
        if not rel or not (work / rel).is_file():
            continue
        wp = work / rel
        mos_paths.append((rel, wp))
        w, sr = sf.read(wp, dtype="float32", always_2d=False)
        if w.ndim == 2:
            w = w.mean(axis=1)
        x16 = resample(w, sr, 16000)
        segs, _ = whisper.transcribe(x16, language="en", beam_size=1, temperature=0.0, vad_filter=False, without_timestamps=True, condition_on_previous_text=False)
        hyp = " ".join(s.text.strip() for s in segs if s.text.strip()).strip()
        akey = it.get("anchor_key") or it.get("speaker_id") or it.get("voice")
        sim = round(cos_sim(embed_wesp(x16), anchors[akey]), 4) if akey in anchors else 0.0
        scored[rel] = {"hyp_w": hyp, "wespk": sim, "audio_s": round(w.size / sr, 3), "pros": prosody(w, sr)}

    del whisper
    torch.cuda.empty_cache()
    u2_map, u22_map, ab_map = _score_mos_both(mos_paths)

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        refs, hyps, wespks, u2s, u22s, ces, pqs, tilts, drs, f0s, breaths = [], [], [], [], [], [], [], [], [], [], []
        n_ok = n_empty = n_hit_cap = 0
        by_slot: dict[str, dict[str, list[Any]]] = {}
        clip_records: list[dict[str, Any]] = []
        for it in items:
            rel = it.get("bundle_audio")
            sc = scored.get(rel) if rel else None
            is_empty = bool(it.get("empty") or sc is None)
            if is_empty:
                n_empty += 1
            else:
                n_ok += 1
            if it.get("hit_cap"):
                n_hit_cap += 1
            refs.append(it["plain_text"])
            hyps.append(sc["hyp_w"] if sc else "")
            slot = it.get("slot") or it.get("category") or it.get("bucket") or "all"
            bs = by_slot.setdefault(slot, {"refs": [], "hyps": [], "wespk": [], "u2": [], "u22": [], "ce": [], "pq": [], "tilt": [], "dr": [], "f0": [], "breath": []})
            bs["refs"].append(it["plain_text"])
            bs["hyps"].append(sc["hyp_w"] if sc else "")
            clip_rec: dict[str, Any] = {"id": it["id"], "slot": slot, "empty": is_empty, "hit_cap": bool(it.get("hit_cap"))}
            if sc:
                wespks.append(sc["wespk"]); bs["wespk"].append(sc["wespk"])
                tilts.append(sc["pros"]["spectral_tilt_db"]); bs["tilt"].append(sc["pros"]["spectral_tilt_db"])
                drs.append(sc["pros"]["rms_dr_db"]); bs["dr"].append(sc["pros"]["rms_dr_db"])
                breaths.append(sc["pros"]["breath_floor_norm"]); bs["breath"].append(sc["pros"]["breath_floor_norm"])
                clip_rec.update({"hyp_w": sc["hyp_w"], "wespk": sc["wespk"], "audio_s": sc["audio_s"], "lufs": sc["pros"]["lufs"], "spectral_tilt_db": sc["pros"]["spectral_tilt_db"], "rms_dr_db": sc["pros"]["rms_dr_db"], "f0_iqr_st": sc["pros"]["f0_iqr_st"]})
                if sc["pros"]["f0_iqr_st"] is not None:
                    f0s.append(sc["pros"]["f0_iqr_st"]); bs["f0"].append(sc["pros"]["f0_iqr_st"])
                if rel in u2_map:
                    u2s.append(u2_map[rel]); bs["u2"].append(u2_map[rel]); clip_rec["utmosv2"] = u2_map[rel]
                if rel in u22_map:
                    u22s.append(u22_map[rel]); bs["u22"].append(u22_map[rel]); clip_rec["utmos22"] = u22_map[rel]
                if rel in ab_map:
                    if "CE" in ab_map[rel]:
                        ces.append(ab_map[rel]["CE"]); bs["ce"].append(ab_map[rel]["CE"]); clip_rec["audiobox_ce"] = ab_map[rel]["CE"]
                    if "PQ" in ab_map[rel]:
                        pqs.append(ab_map[rel]["PQ"]); bs["pq"].append(ab_map[rel]["PQ"]); clip_rec["audiobox_pq"] = ab_map[rel]["PQ"]
            clip_records.append(clip_rec)
        m = lambda xs: round(float(np.mean(xs)), 4) if xs else None
        return {
            "n_total": len(items),
            "n_ok": n_ok,
            "n_empty": n_empty,
            "n_hit_cap": n_hit_cap,
            "wer_whisper_turbo": _wer(refs, hyps),
            "wespk_mean": m(wespks),
            "utmosv2_mean": m(u2s),
            "utmos22_mean": m(u22s),
            "audiobox_ce_mean": m(ces),
            "audiobox_pq_mean": m(pqs),
            "rms_dr_db": m(drs),
            "spectral_tilt_db": m(tilts),
            "f0_iqr_st": m(f0s),
            "breath_floor_norm": m(breaths),
            "by_slot": {
                k: {
                    "n": len(v["refs"]), "wer": _wer(v["refs"], v["hyps"]),
                    "wespk": m(v["wespk"]), "utmosv2": m(v["u2"]), "utmos22": m(v["u22"]),
                    "audiobox_ce": m(v["ce"]), "audiobox_pq": m(v["pq"]),
                    "rms_dr_db": m(v["dr"]), "spectral_tilt_db": m(v["tilt"]),
                    "f0_iqr_st": m(v["f0"]), "breath_floor_norm": m(v["breath"]),
                }
                for k, v in sorted(by_slot.items())
            },
            "clips": clip_records,
        }

    def _paired_tests(suite_dict: dict[str, Any]) -> dict[str, Any]:
        from scipy.stats import wilcoxon
        engs = sorted(suite_dict.keys())
        if len(engs) < 2:
            return {}
        ref_e = "s1b_raw" if "s1b_raw" in suite_dict else ("stock" if "stock" in suite_dict else engs[0])
        out_p: dict[str, Any] = {}
        ref_map = {c["id"]: c for c in suite_dict[ref_e]["clips"] if not c["empty"]}
        for e in engs:
            if e == ref_e:
                continue
            cand_map = {c["id"]: c for c in suite_dict[e]["clips"] if not c["empty"]}
            common = sorted(set(ref_map) & set(cand_map))
            if len(common) < 6:
                continue
            comp: dict[str, Any] = {"n_paired": len(common)}
            for mk in ("wespk", "utmosv2", "utmos22", "audiobox_ce", "audiobox_pq"):
                pairs = [(cand_map[i][mk], ref_map[i][mk]) for i in common if isinstance(cand_map[i].get(mk), (int, float)) and isinstance(ref_map[i].get(mk), (int, float))]
                if len(pairs) >= 6:
                    diffs = np.asarray([a - b for a, b in pairs], dtype=np.float64)
                    rng = np.random.default_rng(42)
                    boots = np.mean(rng.choice(diffs, size=(2000, diffs.size), replace=True), axis=1)
                    try:
                        wp = float(wilcoxon(diffs, zero_method="wilcox").pvalue) if np.any(diffs != 0) else 1.0
                    except Exception:
                        wp = None
                    comp[mk] = {
                        "mean_diff": round(float(np.mean(diffs)), 4),
                        "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
                        "wilcoxon_p": round(wp, 5) if wp is not None else None,
                    }
            out_p[f"{e}_minus_{ref_e}"] = comp
        return out_p

    rh_out = {}
    for eng in sorted({x["engine"] for x in manifest.get("real_human", [])}):
        rh_out[eng] = _agg([x for x in manifest["real_human"] if x["engine"] == eng])
    rc_out = {}
    for eng in sorted({x["engine"] for x in manifest.get("reencoded_sw36", [])}):
        rc_out[eng] = _agg([x for x in manifest["reencoded_sw36"] if x["engine"] == eng])
    sota_out: dict[str, dict[str, Any]] = {}
    for suite in sorted({x["suite"] for x in manifest.get("sota_public", [])}):
        sota_out[suite] = {}
        for eng in sorted({x["engine"] for x in manifest["sota_public"] if x["suite"] == suite}):
            sota_out[suite][eng] = _agg([x for x in manifest["sota_public"] if x["suite"] == suite and x["engine"] == eng])

    el = time.monotonic() - t0
    return {
        "schema": "voiceai.extra_eval/2",
        "bundle": bundle_name,
        "elapsed_s": round(el, 1),
        "est_l4_usd": round((el / 3600.0) * L4_HOURLY_USD, 4),
        "real_human_20": rh_out,
        "real_human_20_paired": _paired_tests(rh_out),
        "reencoded_sw36": rc_out,
        "reencoded_sw36_paired": _paired_tests(rc_out),
        "sota_public": sota_out,
        "sota_public_paired": {k: _paired_tests(v) for k, v in sota_out.items()},
    }


@app.local_entrypoint()
def main(mode: str = "extra", bundle: str = "extra_eval_bundle.tar", out: str = "") -> None:
    if mode == "v1_utmosv2":
        res = score_v1_utmosv2.remote()
        out_p = pathlib.Path(out) if out else pathlib.Path("benchmarks/results/v1_utmosv2_scores.json")
    else:
        res = score_extra_bundle.remote(bundle_name=bundle)
        out_p = pathlib.Path(out) if out else pathlib.Path("benchmarks/results/extra_eval_comparison.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[local] wrote {out_p} (elapsed={res['elapsed_s']}s, est=${res['est_l4_usd']})")
