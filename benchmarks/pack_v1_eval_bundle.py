"""Run fast Parakeet-only pass on Teacher 120 clips and pack compact FLAC bundle for Modal L4.

Usage:
    uv run python benchmarks/pack_v1_eval_bundle.py
"""
from __future__ import annotations

import io
import json
import pathlib
import sys
import tarfile
import time
from typing import Any

import numpy as np
import soundfile as sf

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT_DIR / "benchmarks"
RUNS_DIR = ROOT_DIR / "data" / "voice_lab" / "eval_v1_runs"
V1_EVAL_DIR = ROOT_DIR / "data" / "voice_lab" / "distill_runs" / "v1_eval"
OUT_TAR = V1_EVAL_DIR / "v1_eval_bundle.tar"

sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from eval_v1_metrics import resample_audio  # noqa: E402
from eval_v1_spec import EVAL_JSONL, load_eval_v1  # noqa: E402
from utils import compute_wer  # noqa: E402
from voiceai.asr.parakeet import ParakeetTranscribeCppASR  # noqa: E402
from voiceai.config import DEFAULT_HEX_PARAKEET  # noqa: E402

EVAL_RUN_IDS = [
    "v1_base_stock_p3",
    "v1_s1b_inline_sw36",
    "v1_s2a_mix_p3",
    "v1_s2b_mix_p3",
    "v1_s2a_q8_p3",
]


def _add_bytes(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
    ti = tarfile.TarInfo(name=arcname)
    ti.size = len(data)
    tf.addfile(ti, io.BytesIO(data))


def _flac_bytes(wav_path: pathlib.Path) -> bytes:
    audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    buf = io.BytesIO()
    sf.write(buf, np.clip(audio, -1.0, 1.0), sr, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def main() -> None:
    t0 = time.monotonic()
    eval_rows = load_eval_v1()
    stress_manifest_p = RUNS_DIR / "v1_stress" / "manifest.json"
    if not stress_manifest_p.is_file():
        raise FileNotFoundError(f"Missing stress manifest: {stress_manifest_p}")
    stress_entries = json.loads(stress_manifest_p.read_text(encoding="utf-8"))["entries"]

    # 1) Fast Parakeet-only pass on the 120 Teacher clips (zero Whisper!)
    t_dir = V1_EVAL_DIR / "teacher_eval_v1"
    t_raw_rows = {
        r["prompt_id"]: r
        for r in (json.loads(l) for l in (t_dir / "manifest_raw.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    teacher_raw_dir = RUNS_DIR / "v1_teacher_61b_ceiling" / "raw"
    print("[pack] running Parakeet-only pass on 120 Teacher clips...", flush=True)
    parakeet = ParakeetTranscribeCppASR(model_path=DEFAULT_HEX_PARAKEET, backend="cpu", n_threads=4)
    teacher_records: list[dict[str, Any]] = []
    t_refs, t_hyps = [], []
    for row in eval_rows:
        wp = teacher_raw_dir / f"{row['id']}.wav"
        tr = t_raw_rows.get(row["id"]) or {}
        if wp.is_file():
            audio, sr = sf.read(wp, dtype="float32", always_2d=False)
            if audio.ndim == 2:
                audio = audio.mean(axis=1)
            empty = bool(audio.size == 0 or float(np.max(np.abs(audio))) < 0.001)
            hyp_p = parakeet._transcribe_blocking(resample_audio(audio, sr, 16000)).text if not empty else ""
        else:
            empty, hyp_p = True, ""
        t_refs.append(row["plain_text"])
        t_hyps.append("" if empty else hyp_p)
        teacher_records.append({
            "id": row["id"],
            "voice": row["voice"],
            "empty_or_silent": empty,
            "eos_runaway": bool(tr.get("runaway", False)),
            "hit_cap": False,
            "hyp_parakeet": hyp_p,
            "wer_parakeet": compute_wer([row["plain_text"]], ["" if empty else hyp_p]),
            "local_wav": str(wp) if (wp.is_file() and not empty) else "",
        })
    t_wer_p = compute_wer(t_refs, t_hyps)
    print(f"[pack] Teacher Parakeet WER (penalized) = {t_wer_p:.4f} in {time.monotonic()-t0:.1f}s", flush=True)

    # 2) Build compact FLAC tar bundle
    bundle_meta: dict[str, Any] = {"runs": {}}
    OUT_TAR.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(OUT_TAR, "w") as tf:
        tf.add(EVAL_JSONL, arcname="eval_v1.jsonl")

        for rid in EVAL_RUN_IDS:
            rjson = RUNS_DIR / rid / "results.json"
            if not rjson.is_file():
                raise FileNotFoundError(f"Missing eval run: {rjson}")
            payload = json.loads(rjson.read_text(encoding="utf-8"))
            s = payload["summary"]
            vm = s.get("vram_monitor") or {}
            recs_meta = []
            for r in payload["results"]:
                rel = ""
                wp = ROOT_DIR / r["raw_wav"]
                if not r.get("empty_or_silent") and wp.is_file():
                    rel = f"audio/eval/{rid}/{r['id']}.flac"
                    _add_bytes(tf, rel, _flac_bytes(wp))
                recs_meta.append({
                    "id": r["id"],
                    "voice": r["voice"],
                    "empty_or_silent": bool(r.get("empty_or_silent")),
                    "eos_runaway": bool(r.get("eos_runaway")),
                    "hit_cap": False,
                    "hyp_parakeet": r.get("hyp_parakeet", ""),
                    "wer_parakeet": r.get("wer_parakeet"),
                    "bundle_audio": rel,
                })
            bundle_meta["runs"][rid] = {
                "local_perf": {
                    "wer_parakeet": s.get("wer_parakeet"),
                    "wer_parakeet_ok_only": s.get("wer_parakeet_ok_only"),
                    "rtf_p50": s.get("rtf_p50"),
                    "rtf_p95": s.get("rtf_p95"),
                    "ttfa_raw_p50_ms": s.get("ttfa_raw_p50_ms"),
                    "ttfa_audible_p50_ms": s.get("ttfa_audible_p50_ms"),
                    "playout_stalls_total": s.get("playout_stalls_total"),
                    "host_cpu_p50_pct": s.get("host_cpu_p50_pct"),
                    "peak_rss_mib": s.get("peak_rss_mib"),
                    "wddm_dedicated_mib": vm.get("peak_dedicated_mib"),
                    "wddm_shared_mib": vm.get("peak_shared_mib"),
                    "sim_mect_mean": s.get("sim_mect_mean"),
                },
                "records": recs_meta,
            }

        # Teacher run
        t_meta = []
        for tr in teacher_records:
            rel = ""
            if tr["local_wav"]:
                wp = pathlib.Path(tr["local_wav"])
                rel = f"audio/eval/v1_teacher_61b_ceiling/{tr['id']}.flac"
                _add_bytes(tf, rel, _flac_bytes(wp))
            t_meta.append({k: v for k, v in tr.items() if k != "local_wav"} | {"bundle_audio": rel})
        bundle_meta["runs"]["v1_teacher_61b_ceiling"] = {
            "local_perf": {"wer_parakeet": t_wer_p, "rtf_p50": None, "ttfa_raw_p50_ms": None, "ttfa_audible_p50_ms": None, "peak_rss_mib": None, "wddm_dedicated_mib": None},
            "records": t_meta,
        }

        # Stress entries + unseen anchors
        packed_stress = []
        for ent in stress_entries:
            rel = ""
            ap = (ROOT_DIR / ent["audio_path"]) if ent.get("audio_path") else None
            if not ent.get("empty") and ap is not None and ap.is_file():
                rel = f"audio/stress/{ent['group']}/{ent['engine']}/{ent['id']}.flac"
                _add_bytes(tf, rel, _flac_bytes(ap))
            packed_stress.append({**ent, "bundle_audio": rel})

        anc_dir = V1_EVAL_DIR / "unseen_synth_150" / "synth_anchors"
        for ap in sorted(anc_dir.glob("*.wav")):
            tf.add(ap, arcname=f"unseen_anchors/{ap.name}")

        _add_bytes(tf, "bundle_meta.json", json.dumps(bundle_meta, indent=2).encode("utf-8"))
        _add_bytes(tf, "stress_manifest.json", json.dumps({"entries": packed_stress}, indent=2).encode("utf-8"))

    size_mb = OUT_TAR.stat().st_size / (1024 * 1024)
    print(f"[pack] DONE {OUT_TAR} ({size_mb:.2f} MB) in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
