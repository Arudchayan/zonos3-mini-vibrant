"""Pack real_human_20 (+ refs) and optional v1_s1b_reencoded_sw36 (+ inline raw baseline) into a FLAC tar bundle for Modal L4.

Uploads directly to Modal Volume `zonos3-distill-vol:/eval_v1_bundle/extra_eval_bundle.tar`.

Usage:
    uv run python benchmarks/pack_extra_eval_bundle.py
    uv run python benchmarks/pack_extra_eval_bundle.py --include-reencoded
"""
from __future__ import annotations

import argparse
import io
import json
import pathlib
import subprocess
import sys
import tarfile
import time
from typing import Any

import numpy as np
import soundfile as sf

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT_DIR / "data" / "voice_lab" / "eval_v1_runs"
RH_DIR = ROOT_DIR / "data" / "voice_lab" / "distill_runs" / "v1_eval" / "real_human_20"
WESPK_ONNX = pathlib.Path(r"E:\C-overflow\voiceai-bench\models\eval\wespeaker_en_voxceleb_resnet34.onnx")
SOTA_DIR = RUNS_DIR / "sota_public"
OUT_TAR = ROOT_DIR / "data" / "voice_lab" / "distill_runs" / "v1_eval" / "extra_eval_bundle.tar"

sys.path.insert(0, str(ROOT_DIR / "benchmarks"))
from eval_v1_spec import EVAL_MANIFEST, load_eval_v1  # noqa: E402


def _add_bytes(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
    ti = tarfile.TarInfo(name=arcname)
    ti.size = len(data)
    tf.addfile(ti, io.BytesIO(data))


def _flac_bytes(wav_path: pathlib.Path) -> bytes:
    w, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if w.ndim == 2:
        w = w.mean(axis=1)
    buf = io.BytesIO()
    sf.write(buf, np.clip(w, -1.0, 1.0), sr, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--include-reencoded", action="store_true")
    p.add_argument("--include-sota", action="store_true")
    p.add_argument("--bundle-name", default="extra_eval_bundle.tar")
    p.add_argument("--no-upload", action="store_true")
    args = p.parse_args()

    t0 = time.monotonic()
    rh_man_p = RUNS_DIR / "v1_real_human_20" / "manifest.json"
    if not rh_man_p.is_file():
        raise FileNotFoundError(f"Missing real_human_20 synth manifest: {rh_man_p}")
    rh_entries = json.loads(rh_man_p.read_text(encoding="utf-8"))["entries"]

    manifest_out: dict[str, Any] = {"real_human": [], "reencoded_sw36": [], "sota_public": []}
    out_tar = OUT_TAR.parent / args.bundle_name
    out_tar.parent.mkdir(parents=True, exist_ok=True)

    with tarfile.open(out_tar, "w") as tf:
        # WeSpeaker ONNX lives directly at /vol/eval/wespeaker.onnx on Modal Volume

        # Real human 20 refs
        for wp in sorted((RH_DIR / "refs").glob("*.wav")):
            tf.add(wp, arcname=f"rh_refs/{wp.name}")

        # VoiceAI 6 refs (for reencoded_sw36 WeSpk)
        ev_man = json.loads(EVAL_MANIFEST.read_text(encoding="utf-8"))
        for vname, vinfo in ev_man["voices"].items():
            rv = ROOT_DIR / vinfo["ref_wav"]
            if rv.is_file():
                tf.add(rv, arcname=f"voiceai_refs/{vname}.wav")

        # Real human synthesized clips
        for ent in rh_entries:
            rel = ""
            ap = (ROOT_DIR / ent["audio_path"]) if ent.get("audio_path") else None
            if not ent.get("empty") and ap is not None and ap.is_file():
                rel = f"audio/rh/{ent['engine']}/{ent['id']}.flac"
                _add_bytes(tf, rel, _flac_bytes(ap))
            manifest_out["real_human"].append({**ent, "anchor_key": ent["speaker_id"], "bundle_audio": rel})

        # Matched raw-vs-reencoded sweep36
        if args.include_reencoded:
            eval_by_id = {r["id"]: r for r in load_eval_v1()}
            for run_id, eng_label in (("v1_s1b_inline_sw36", "s1b_raw"), ("v1_s1b_reencoded_sw36", "s1b_reencoded")):
                rj = RUNS_DIR / run_id / "results.json"
                if not rj.is_file():
                    print(f"[pack-extra] WARN missing {rj}, skipping", flush=True)
                    continue
                payload = json.loads(rj.read_text(encoding="utf-8"))
                for rec in payload["results"]:
                    row = eval_by_id[rec["id"]]
                    rel = ""
                    wp = ROOT_DIR / rec["raw_wav"]
                    if not rec.get("empty_or_silent") and wp.is_file():
                        rel = f"audio/reenc/{eng_label}/{rec['id']}.flac"
                        _add_bytes(tf, rel, _flac_bytes(wp))
                    manifest_out["reencoded_sw36"].append({
                        "engine": eng_label,
                        "id": rec["id"],
                        "voice": rec["voice"],
                        "anchor_key": rec["voice"],
                        "bucket": row["bucket"],
                        "slot": row["bucket"],
                        "plain_text": row["plain_text"],
                        "text": row["text"],
                        "empty": bool(rec.get("empty_or_silent")),
                        "bundle_audio": rel,
                    })

        # Optional public SOTA suites (EmergentTTS-Eval 180 + Seed-TTS-eval EN 200)
        if args.include_sota:
            sota_man_p = SOTA_DIR / "manifest.json"
            if not sota_man_p.is_file():
                raise FileNotFoundError(f"Missing sota_public manifest: {sota_man_p}")
            sota_entries = json.loads(sota_man_p.read_text(encoding="utf-8"))["entries"]
            seed_refs = SOTA_DIR / "seed_refs"
            if seed_refs.is_dir():
                for wp in sorted(seed_refs.glob("*.wav")):
                    tf.add(wp, arcname=f"seed_refs/{wp.name}")
            for ent in sota_entries:
                rel = ""
                ap = (ROOT_DIR / ent["audio_path"]) if ent.get("audio_path") else None
                if not ent.get("empty") and ap is not None and ap.is_file():
                    rel = f"audio/sota/{ent['suite']}/{ent['engine']}/{ent['id']}.flac"
                    _add_bytes(tf, rel, _flac_bytes(ap))
                akey = ent.get("anchor_key") or ent.get("voice")
                manifest_out["sota_public"].append({**ent, "anchor_key": akey, "bundle_audio": rel})

        _add_bytes(tf, "manifest.json", json.dumps(manifest_out, indent=2).encode("utf-8"))

    size_mb = out_tar.stat().st_size / (1024 * 1024)
    print(f"[pack-extra] DONE {out_tar} ({size_mb:.2f} MB, rh={len(manifest_out['real_human'])}, reenc={len(manifest_out['reencoded_sw36'])}, sota={len(manifest_out['sota_public'])}) in {time.monotonic()-t0:.1f}s", flush=True)
    if not args.no_upload:
        remote_p = f"/eval_v1_bundle/{args.bundle_name}"
        cmd = ["uvx", "--from", "modal", "modal", "volume", "put", "-f", "zonos3-distill-vol", str(out_tar), remote_p]
        print(f"[pack-extra] uploading to Modal Volume: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
        print(f"[pack-extra] uploaded {remote_p}", flush=True)


if __name__ == "__main__":
    main()
