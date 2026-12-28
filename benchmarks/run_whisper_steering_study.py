"""Controlled Whisper Steering Study: Local Offline Synthesis Runner.

Synthesizes 8 held-out unseen LibriSpeech `test.clean` voices (4 low-F0 male, 4 high-F0 female)
x 6 semantically neutral sentences (48 items) across 7 controlled arms on the EXACT SAME
V1.5 checkpoint (`v15-q4_0-exp-q8_0-mix.gguf`), strictly offline via loopback HTTP.

Arms (816 clips total):
  1. `plain_neutral`                 : plain text, no steer (48 clips)
  2. `tag_only`                      : `[whisper] <text>`, no steer (48 clips)
  3. `plain_plus_student_L9_d100`    : plain text (NO tag) + student L9 dose 1.00 (48 clips)
  4. `upstream_L9`                   : `[whisper] <text>` + upstream `steer.gguf` (L9.attn, src=19)
                                       doses {0.50, 1.00, 1.45, 1.80} (192 clips)
                                       (1.45 ~= student 1.00 L2 norm; 1.80 ~= student 1.25 L2 norm)
  5. `student_L9`                    : `[whisper] <text>` + `steer_v15.gguf` (L9.attn, src=19)
                                       doses {0.50, 0.75, 1.00, 1.25} (192 clips)
  6. `student_L8`                    : `[whisper] <text>` + `steer_v15_L8.gguf` (L8.attn, src=17)
                                       doses {0.50, 0.75, 1.00, 1.25} (192 clips)
  7. `student_L7`                    : `[whisper] <text>` + `steer_v15_L7.gguf` (L7.attn, src=15)
                                       doses {0.75, 1.00} (96 clips)

Usage:
    uv run python benchmarks/run_whisper_steering_study.py
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import struct
import sys
import time
from typing import Any

import numpy as np
import psutil
import soundfile as sf

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT_DIR / "benchmarks"
RH_MANIFEST = ROOT_DIR / "data" / "voice_lab" / "distill_runs" / "v1_eval" / "real_human_20" / "manifest.json"
OUT_ROOT = ROOT_DIR / "data" / "voice_lab" / "eval_v1_runs" / "whisper_steering_study"
DISTILL_MODELS = pathlib.Path(r"E:\C-overflow\voiceai-bench\models\zonos3-mini\distill")
UPSTREAM_STEER = pathlib.Path(r"E:\C-overflow\voiceai-bench\models\zonos3-mini\gguf\steer.gguf")
BACKBONE_GGUF = DISTILL_MODELS / "v15-q4_0-exp-q8_0-mix.gguf"

sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from bench_eval_v1 import Zonos3LeanAdapter, _build_compressor  # noqa: E402
from eval_v1_metrics import MectVerifier, compute_lufs  # noqa: E402
from score_v1_suite import _emb_to_npy_b64  # noqa: E402
from voicing_metrics import compute_voicing_metrics  # noqa: E402

STUDY_SPEAKERS: list[tuple[str, str]] = [
    ("ls_7729", "male"),
    ("ls_7176", "male"),
    ("ls_8230", "male"),
    ("ls_1320", "male"),
    ("ls_2961", "female"),
    ("ls_1995", "female"),
    ("ls_3575", "female"),
    ("ls_260", "female"),
]

NEUTRAL_SENTENCES: list[tuple[str, str]] = [
    ("s1", "The train arrived right on schedule while the harbor cleared beneath a pale winter sky."),
    ("s2", "Please leave the spare keys beside the blue notebook on the kitchen counter."),
    ("s3", "The bakery on Fourth Street opens at seven every Tuesday and Thursday morning."),
    ("s4", "She checked the shipping manifest twice before signing the yellow carbon copy."),
    ("s5", "Three wooden crates were stacked neatly along the west wall of the garage."),
    ("s6", "The afternoon ferry departs from Pier Nine right after the mail truck unloads."),
]


def _count_stray_zonos() -> int:
    n = 0
    for proc in psutil.process_iter(["name"]):
        try:
            if "zonos3-server" in str(proc.info.get("name") or "").lower():
                n += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return n


def _wait_no_zonos(timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while _count_stray_zonos() > 0:
        if time.monotonic() > deadline:
            raise RuntimeError("Stray zonos3-server.exe still running after shutdown!")
        time.sleep(0.25)


def _read_whisper_vec_l2(gguf_path: pathlib.Path) -> tuple[float, int]:
    """Read L2 norm and source_index of `delivery.whisper` from a steering GGUF."""
    with gguf_path.open("rb") as f:
        f.read(4)
        _, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def rs() -> str:
            ln = struct.unpack("<Q", f.read(8))[0]
            return f.read(ln).decode("utf-8", "replace")

        def rv(vt: int) -> Any:
            if vt == 0: return struct.unpack("<B", f.read(1))[0]
            if vt == 1: return struct.unpack("<b", f.read(1))[0]
            if vt == 2: return struct.unpack("<H", f.read(2))[0]
            if vt == 3: return struct.unpack("<h", f.read(2))[0]
            if vt == 4: return struct.unpack("<I", f.read(4))[0]
            if vt == 5: return struct.unpack("<i", f.read(4))[0]
            if vt == 6: return struct.unpack("<f", f.read(4))[0]
            if vt == 7: return bool(struct.unpack("<B", f.read(1))[0])
            if vt == 8: return rs()
            if vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                return [rv(et) for _ in range(cnt)]
            if vt == 10: return struct.unpack("<Q", f.read(8))[0]
            if vt == 11: return struct.unpack("<q", f.read(8))[0]
            if vt == 12: return struct.unpack("<d", f.read(8))[0]
            raise ValueError(vt)

        kvs = {rs(): rv(struct.unpack("<I", f.read(4))[0]) for _ in range(n_kv)}
        tensors = []
        for _ in range(n_tensors):
            name = rs()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            ttype, off = struct.unpack("<IQ", f.read(12))
            tensors.append((name, dims, ttype, off))
        align = int(kvs.get("general.alignment", 32))
        pos = f.tell()
        ds = ((pos + align - 1) // align) * align

        ids = kvs["zonos3_steer.direction.ids"]
        idx = ids.index("delivery.whisper")
        set_name = "delivery"
        set_idx = kvs["zonos3_steer.set.names"].index(set_name)
        src_idx = int(kvs["zonos3_steer.set.sources"][set_idx])
        want = f"steer.dir.{idx}"
        for name, dims, ttype, off in tensors:
            if name == want:
                f.seek(ds + off)
                n = 1
                for d in dims:
                    n *= int(d)
                arr = np.frombuffer(f.read(n * 4), dtype=np.float32)
                return float(np.linalg.norm(arr)), src_idx
    raise KeyError(f"delivery.whisper not found in {gguf_path}")


def _synth_one(
    adapter: Zonos3LeanAdapter,
    *,
    text: str,
    emb_b64: str,
    spk_name: str,
    seed: int,
    max_tokens: int,
    whisper_dose: float | None,
) -> dict[str, Any]:
    assert adapter._client is not None
    sr = 44100
    payload: dict[str, Any] = {
        "text": text,
        "stream": True,
        "format": "pcm",
        "language": "en_us",
        "speaker_embedding_base64": emb_b64,
        "speaker_embedding_name": f"{spk_name}.npy",
        "speaker_mode": "embedding",
        "stream_decode": "prefix",
        "stream_codebooks": 1,
        "stream_codebooks_scope": "first",
        "decode_context": False,
        "silence_prefill_frames": 3,
        "temperature": 0.25,
        "seed": int(seed),
        "max_tokens": int(max_tokens),
    }
    if whisper_dose is not None and whisper_dose > 0.0:
        payload["controls"] = {"delivery.whisper": float(whisper_dose)}
        payload["steer_hold"] = 1.0

    comp = _build_compressor("relaxed", sr)
    chunks: list[np.ndarray] = []
    pending = bytearray()
    ttfa_ms = 0.0
    t0 = time.perf_counter()
    err: str | None = None
    try:
        with adapter._client.stream("POST", "/v2/generate", json=payload) as resp:
            if resp.status_code != 200:
                err = f"HTTP {resp.status_code}: {resp.read().decode('utf-8', 'replace')[:200]}"
            else:
                hdr_sr = resp.headers.get("X-Audio-Sample-Rate") or resp.headers.get("X-Sample-Rate")
                if hdr_sr and hdr_sr.isdigit():
                    sr = int(hdr_sr)
                for data in resp.iter_raw():
                    if not data:
                        continue
                    pending.extend(data)
                    aligned = (len(pending) // 4) * 4
                    if aligned <= 0:
                        continue
                    pcm = np.frombuffer(bytes(pending[:aligned]), dtype="<f4").copy()
                    del pending[:aligned]
                    if comp is not None:
                        pcm = comp.process(pcm, flush=False)
                    if pcm.size == 0:
                        continue
                    if not chunks:
                        ttfa_ms = (time.perf_counter() - t0) * 1000.0
                    chunks.append(pcm)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"

    if comp is not None and err is None:
        tail = comp.process(np.empty(0, dtype=np.float32), flush=True)
        if tail.size:
            chunks.append(tail)
    gen_ms = (time.perf_counter() - t0) * 1000.0
    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    dur_s = audio.size / float(sr) if sr else 0.0
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    empty = bool(audio.size == 0 or peak < 1e-3 or err is not None)
    hit_cap = bool(dur_s >= ((max_tokens - 9) / 15.0) - 0.15)
    return {
        "audio": audio,
        "sr": sr,
        "dur_s": round(dur_s, 4),
        "ttfa_ms": round(ttfa_ms, 2),
        "gen_ms": round(gen_ms, 2),
        "rtf": round((gen_ms / 1000.0) / dur_s, 4) if dur_s > 0 else 0.0,
        "peak": round(peak, 5),
        "empty": empty,
        "hit_cap": hit_cap,
        "error": err,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-root", type=pathlib.Path, default=OUT_ROOT)
    p.add_argument("--arms", nargs="*", default=None, help="Optional subset of server group names to run")
    p.add_argument("--resume", action="store_true", help="Skip existing non-empty WAVs")
    args = p.parse_args()

    out_root = args.out_root
    wav_root = out_root / "wavs"
    wav_root.mkdir(parents=True, exist_ok=True)

    # Load held-out speaker refs
    rh = json.loads(RH_MANIFEST.read_text(encoding="utf-8"))
    spk_lookup = {s["speaker_id"]: s for s in rh["speakers"]}
    print(f"[study] computing MECT embeddings for {len(STUDY_SPEAKERS)} held-out LibriSpeech speakers...", flush=True)
    mect = MectVerifier()
    emb_b64: dict[str, str] = {}
    ref_paths: dict[str, str] = {}
    for sid, _ in STUDY_SPEAKERS:
        wp = ROOT_DIR / spk_lookup[sid]["wav"]
        if not wp.is_file():
            raise FileNotFoundError(f"Missing ref WAV: {wp}")
        emb_b64[sid] = _emb_to_npy_b64(mect.embed_file(wp))
        ref_paths[sid] = spk_lookup[sid]["wav"]

    # Build 48 base items
    items: list[dict[str, Any]] = []
    for spk_idx, (sid, gender) in enumerate(STUDY_SPEAKERS):
        for sent_idx, (sent_id, plain_text) in enumerate(NEUTRAL_SENTENCES):
            items.append({
                "item_id": f"{sid}_{sent_id}",
                "speaker_id": sid,
                "gender": gender,
                "sentence_id": sent_id,
                "plain_text": plain_text,
                "seed": 42000 + spk_idx * 100 + sent_idx,
                "max_tokens": 220,
            })

    steer_l9 = DISTILL_MODELS / "steer_v15.gguf"
    steer_l8 = DISTILL_MODELS / "steer_v15_L8.gguf"
    steer_l7 = DISTILL_MODELS / "steer_v15_L7.gguf"

    # Server groups minimize restarts while ensuring clean --steer switching
    server_groups: list[dict[str, Any]] = [
        {
            "group": "nosteer",
            "use_steer": False,
            "steer_gguf": None,
            "arms": [
                {"arm": "plain_neutral", "tagged": False, "dose": 0.0},
                {"arm": "tag_only", "tagged": True, "dose": 0.0},
            ],
        },
        {
            "group": "student_L9",
            "use_steer": True,
            "steer_gguf": steer_l9,
            "arms": [
                {"arm": "plain_plus_student_L9_d100", "tagged": False, "dose": 1.00},
                {"arm": "student_L9_d050", "tagged": True, "dose": 0.50},
                {"arm": "student_L9_d075", "tagged": True, "dose": 0.75},
                {"arm": "student_L9_d100", "tagged": True, "dose": 1.00},
                {"arm": "student_L9_d125", "tagged": True, "dose": 1.25},
            ],
        },
        {
            "group": "upstream_L9",
            "use_steer": True,
            "steer_gguf": UPSTREAM_STEER,
            "arms": [
                {"arm": "upstream_L9_d050", "tagged": True, "dose": 0.50},
                {"arm": "upstream_L9_d100", "tagged": True, "dose": 1.00},
                {"arm": "upstream_L9_d145", "tagged": True, "dose": 1.45},
                {"arm": "upstream_L9_d180", "tagged": True, "dose": 1.80},
            ],
        },
        {
            "group": "student_L8",
            "use_steer": True,
            "steer_gguf": steer_l8,
            "arms": [
                {"arm": "student_L8_d050", "tagged": True, "dose": 0.50},
                {"arm": "student_L8_d075", "tagged": True, "dose": 0.75},
                {"arm": "student_L8_d100", "tagged": True, "dose": 1.00},
                {"arm": "student_L8_d125", "tagged": True, "dose": 1.25},
            ],
        },
        {
            "group": "student_L7",
            "use_steer": True,
            "steer_gguf": steer_l7,
            "arms": [
                {"arm": "student_L7_d075", "tagged": True, "dose": 0.75},
                {"arm": "student_L7_d100", "tagged": True, "dose": 1.00},
            ],
        },
    ]

    if args.arms:
        want = set(args.arms)
        server_groups = [g for g in server_groups if g["group"] in want]

    # Verify all required GGUFs exist before starting
    for g in server_groups:
        if g["use_steer"] and not g["steer_gguf"].is_file():
            raise FileNotFoundError(f"Missing steer GGUF for group {g['group']}: {g['steer_gguf']}")

    # Pre-read manifest if resuming
    manifest_path = out_root / "manifest.json"
    entries_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    if args.resume and manifest_path.is_file():
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        for e in prev.get("entries", []):
            entries_by_key[(e["arm"], e["item_id"])] = e

    t_all = time.monotonic()
    for g in server_groups:
        _wait_no_zonos()
        vec_l2 = 0.0
        src_idx = -1
        if g["use_steer"]:
            vec_l2, src_idx = _read_whisper_vec_l2(g["steer_gguf"])
            print(f"\n[study] === GROUP {g['group']} ({g['steer_gguf'].name}, src={src_idx}, whisper_l2={vec_l2:.5f}) ===", flush=True)
        else:
            print(f"\n[study] === GROUP {g['group']} (no steer) ===", flush=True)

        adapter = Zonos3LeanAdapter(
            gpu_decoder=True,
            compressor="relaxed",
            temperature=0.25,
            expressive_temperature=None,
            silence_prefill_frames=3,
            use_steer=g["use_steer"],
            steer_gguf=g["steer_gguf"],
            steer_mode="upstream",
            backbone_gguf=BACKBONE_GGUF,
            text_mode="inline",
        )
        t_g = time.monotonic()
        try:
            adapter.start()
            if g["use_steer"] and "delivery.whisper" not in adapter._control_ids:
                raise RuntimeError(f"Group {g['group']}: delivery.whisper not in /v2/controls! got={adapter.available_controls}")
            for arm_spec in g["arms"]:
                arm_name = arm_spec["arm"]
                tagged = bool(arm_spec["tagged"])
                dose = float(arm_spec["dose"])
                arm_dir = wav_root / arm_name
                arm_dir.mkdir(parents=True, exist_ok=True)
                n_emp = 0
                n_cap = 0
                t_a = time.monotonic()
                for it in items:
                    out_wav = arm_dir / f"{it['item_id']}.wav"
                    key = (arm_name, it["item_id"])
                    if args.resume and key in entries_by_key and out_wav.is_file() and out_wav.stat().st_size > 2000:
                        continue
                    send_text = f"[whisper] {it['plain_text']}" if tagged else it["plain_text"]
                    res = _synth_one(
                        adapter,
                        text=send_text,
                        emb_b64=emb_b64[it["speaker_id"]],
                        spk_name=it["speaker_id"],
                        seed=it["seed"],
                        max_tokens=it["max_tokens"],
                        whisper_dose=dose if dose > 0.0 else None,
                    )
                    if res["empty"]:
                        n_emp += 1
                    if res["hit_cap"]:
                        n_cap += 1
                    if res["audio"].size > 0:
                        sf.write(out_wav, np.clip(res["audio"], -1.0, 1.0), res["sr"], subtype="PCM_16")
                    vm = compute_voicing_metrics(res["audio"], res["sr"], lufs_fn=compute_lufs) if res["audio"].size > 0 else {}
                    entries_by_key[key] = {
                        "arm": arm_name,
                        "group": g["group"],
                        "item_id": it["item_id"],
                        "speaker_id": it["speaker_id"],
                        "gender": it["gender"],
                        "sentence_id": it["sentence_id"],
                        "tagged": tagged,
                        "text": send_text,
                        "plain_text": it["plain_text"],
                        "steer_gguf": str(g["steer_gguf"].name) if g["use_steer"] else None,
                        "source_index": src_idx,
                        "dose": dose,
                        "vec_l2": round(vec_l2, 6),
                        "perturbation_l2_norm": round(dose * vec_l2, 6),
                        "seed": it["seed"],
                        "wav": str(out_wav.relative_to(ROOT_DIR)).replace("\\", "/"),
                        "ref_wav": ref_paths[it["speaker_id"]],
                        "sr": res["sr"],
                        "dur_s": res["dur_s"],
                        "ttfa_ms": res["ttfa_ms"],
                        "gen_ms": res["gen_ms"],
                        "rtf": res["rtf"],
                        "peak": res["peak"],
                        "empty": res["empty"],
                        "hit_cap": res["hit_cap"],
                        "error": res["error"],
                        "voicing": vm,
                    }
                # Flush manifest after each arm for crash resilience
                all_entries = [entries_by_key[k] for k in sorted(entries_by_key)]
                arm_rows = [e for e in all_entries if e["arm"] == arm_name]
                vf_vals = [e["voicing"]["voiced_frac"] for e in arm_rows if e.get("voicing", {}).get("voiced_frac") is not None]
                cpp_vals = [e["voicing"]["cpp_db"] for e in arm_rows if e.get("voicing", {}).get("cpp_db") is not None]
                hnr_vals = [e["voicing"]["hnr_db"] for e in arm_rows if e.get("voicing", {}).get("hnr_db") is not None]
                br_vals = [e["voicing"]["band_ratio_db"] for e in arm_rows if e.get("voicing", {}).get("band_ratio_db") is not None]
                lf_vals = [e["voicing"]["lufs"] for e in arm_rows if e.get("voicing", {}).get("lufs") is not None]
                print(
                    f"  [{arm_name:26s}] n={len(arm_rows)} emp={n_emp} cap={n_cap} "
                    f"voiced={np.mean(vf_vals):.3f} cpp={np.mean(cpp_vals):.2f} hnr={np.mean(hnr_vals):.2f} "
                    f"band={np.mean(br_vals):+.2f} lufs={np.mean(lf_vals):.1f} ({time.monotonic()-t_a:.1f}s)",
                    flush=True,
                )
                manifest = {
                    "schema": "voiceai.whisper_steering_study/1",
                    "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "backbone_gguf": str(BACKBONE_GGUF),
                    "n_speakers": len(STUDY_SPEAKERS),
                    "n_sentences": len(NEUTRAL_SENTENCES),
                    "n_items": len(items),
                    "n_entries": len(all_entries),
                    "speakers": [{"speaker_id": s, "gender": gd, "ref_wav": ref_paths[s]} for s, gd in STUDY_SPEAKERS],
                    "sentences": [{"sentence_id": sid, "plain_text": txt} for sid, txt in NEUTRAL_SENTENCES],
                    "entries": all_entries,
                }
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        finally:
            adapter.close()
            _wait_no_zonos()
            print(f"[study] stopped group {g['group']} ({time.monotonic()-t_g:.1f}s), 0 stray zonos3-server processes", flush=True)

    print(f"\n[study] ALL DONE: {len(entries_by_key)} clips in {time.monotonic()-t_all:.1f}s -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
