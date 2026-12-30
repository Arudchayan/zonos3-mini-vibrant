"""Self-contained HF Jobs H200 Teacher Factory for V1.5 expansion (150 new speakers + 3,750 clips).

Phases (resumable via HF repo `done.json` sentinels):
  - Phase E1:
      * 150 brand-new V1.5 neutral Voice-Design anchors -> `v15_teacher/v15_synth_anchors.tar`
      * Repair the 3 missing V1 anchors (`v1_syn_f_04`, `v1_syn_f_46`, `v1_syn_m_09`) ->
        `v15_teacher/v1_anchor_repairs.tar`
  - Phase E2:
      * 2 balanced shards x 1,875 = 3,750 clips -> `v15_teacher/v15_extra_00.tar`, `v15_extra_01.tar`

Hard budget cap: `--max-wall-seconds 1440` (24 min -> <= $2.00 on H200 at $5/hr).

Local validation (zero spend):
    python -m py_compile distill/hf_v15_teacher.py
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import random
import shutil
import tarfile
import threading
import time
from typing import Any

STAGING_REPO = os.environ.get("ZONOS3_STAGING_REPO", "")
TEACHER_REPO = "Zyphra/ZONOS3-Small"
H200_HOURLY_USD = 5.00
SHARD_SIZE = 1875
N_SHARDS = 2
MAX_ERRORS_PER_SHARD = 25

REPAIR_ANCHOR_IDS = {"v1_syn_f_04", "v1_syn_f_46", "v1_syn_m_09"}

SYNTH_ANCHOR_TEXT = (
    "The morning light settled evenly across the studio desk while we checked every level "
    "and verified the microphones were recording cleanly without any hum."
)

ALLOW_Q8 = [
    "zonos3/config.json",
    "zonos3/tokenizer.json",
    "zonos3/lm_dense.safetensors",
    "zonos3/refcomp.safetensors",
    "zonos3/codec_decoder.safetensors",
    "zonos3/codec_encoder.safetensors",
    "zonos3/teacher.safetensors",
    "zonos3/lm_experts_q8.safetensors",
    "zonos3/manifest.json",
    "zonos3/wave_encoder.safetensors",
]


def estimate_expected_seconds(plain_text: str) -> float:
    return max(1.0, max(1, len(plain_text.split())) / 2.6 + 1.0)


def check_runaway(plain_text: str, audio_s: float) -> bool:
    return bool(audio_s > 25.0 or audio_s > max(6.0, 3.0 * estimate_expected_seconds(plain_text)))


def resolve_reference_cfg(row: dict[str, Any]) -> float:
    """Honor the prompt row's reference_cfg; fall back only for legacy rows missing it."""
    raw = row.get("reference_cfg")
    if raw is None:
        raw = 1.35 if row.get("speaker_type") == "voiceai_ref" else 1.0
    return float(raw)


def rows_done_ok(payload: dict[str, Any] | None, expected_total: int) -> bool:
    """Validate a teacher shard done sentinel before treating it as resumable."""
    if not isinstance(payload, dict) or expected_total <= 0:
        return False
    return (
        payload.get("total") == expected_total
        and payload.get("completed") == expected_total
        and int(payload.get("errors", 0)) == 0
        and int(payload.get("tar_bytes", 0)) > 0
        and not payload.get("anchor_failures")
    )


def anchors_done_ok(payload: dict[str, Any] | None, expected_total: int) -> bool:
    if not isinstance(payload, dict) or expected_total <= 0:
        return False
    return (
        payload.get("total") == expected_total
        and not payload.get("failures")
        and int(payload.get("wav_count", payload.get("total", -1))) == expected_total
    )


def make_balanced_shards(rows: list[dict[str, Any]], shard_size: int = SHARD_SIZE, seed: int = 20261227) -> list[list[dict[str, Any]]]:
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    return [shuffled[i : i + shard_size] for i in range(0, len(shuffled), shard_size)]


def _tar_dir(src_dir: pathlib.Path, out_tar: pathlib.Path) -> int:
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w") as tf:
        for item in sorted(src_dir.iterdir()):
            tf.add(item, arcname=item.name)
    return out_tar.stat().st_size


def run_live(args: argparse.Namespace) -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    os.environ["QUACK_CACHE_DIR"] = "/tmp/quack_cache"
    pathlib.Path("/tmp/quack_cache").mkdir(parents=True, exist_ok=True)
    t_boot = time.monotonic()
    work_root = pathlib.Path("/tmp/work")
    tars_root = pathlib.Path("/tmp/tars")
    work_root.mkdir(parents=True, exist_ok=True)
    tars_root.mkdir(parents=True, exist_ok=True)

    token = os.environ.get("HF_TOKEN") or None
    if not token:
        raise RuntimeError("HF_TOKEN secret is required to read/upload private staging repo.")
    api = HfApi(token=token)
    remote_files = set(api.list_repo_files(repo_id=STAGING_REPO, repo_type="dataset"))
    print(f"[hf-v15-teacher] staging files={len(remote_files)} gpu={torch.cuda.get_device_name(0)}", flush=True)

    def _remote_json(remote_path: str) -> dict[str, Any] | None:
        if remote_path not in remote_files:
            return None
        try:
            local = hf_hub_download(repo_id=STAGING_REPO, filename=remote_path, repo_type="dataset", token=token)
            return json.loads(pathlib.Path(local).read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[resume] ignoring invalid sentinel {remote_path}: {exc}", flush=True)
            return None

    anchors_done = (
        "v15_teacher/v15_synth_anchors.tar" in remote_files
        and anchors_done_ok(_remote_json("v15_teacher/v15_synth_anchors.done.json"), 150)
    )
    repairs_done = (
        "v15_teacher/v1_anchor_repairs.tar" in remote_files
        and anchors_done_ok(_remote_json("v15_teacher/v1_anchor_repairs.done.json"), len(REPAIR_ANCHOR_IDS))
    )
    done_shards = {
        i
        for i in range(N_SHARDS)
        if f"v15_teacher/v15_extra_{i:02d}.tar" in remote_files
        and rows_done_ok(_remote_json(f"v15_teacher/v15_extra_{i:02d}.done.json"), SHARD_SIZE)
    }
    print(f"[hf-v15-teacher] resume: anchors={anchors_done} repairs={repairs_done} shards={sorted(done_shards)}", flush=True)
    if anchors_done and repairs_done and len(done_shards) == N_SHARDS:
        print("[hf-v15-teacher] ALL phases already complete!", flush=True)
        return

    def _dl_prompt(rel: str) -> pathlib.Path:
        return pathlib.Path(hf_hub_download(repo_id=STAGING_REPO, filename=rel, repo_type="dataset", token=token))

    extra_rows = [json.loads(l) for l in _dl_prompt("prompts/v15_extra_3750.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v1_rows = [json.loads(l) for l in _dl_prompt("prompts/v1_expansion_30k.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v15_spks = {r["voice"]: r["voice_description"] for r in extra_rows if r.get("voice_description")}
    repair_spks = {r["voice"]: r["voice_description"] for r in v1_rows if r.get("voice") in REPAIR_ANCHOR_IDS and r.get("voice_description")}
    if set(repair_spks) != REPAIR_ANCHOR_IDS:
        raise RuntimeError(
            f"[hf-v15-teacher] repair prompt mismatch: missing={sorted(REPAIR_ANCHOR_IDS - set(repair_spks))} "
            f"extra={sorted(set(repair_spks) - REPAIR_ANCHOR_IDS)}"
        )
    anchors_done = anchors_done and anchors_done_ok(
        _remote_json("v15_teacher/v15_synth_anchors.done.json"), len(v15_spks)
    )
    print(f"[hf-v15-teacher] loaded extra={len(extra_rows)} v15_spks={len(v15_spks)} repair_spks={sorted(repair_spks)}", flush=True)

    # Download ONLY native q8 ZONOS3-Small weights onto local NVMe
    weights_dir = pathlib.Path("/tmp/weights/ZONOS3-Small")
    zdir = weights_dir / "zonos3"
    t_dl = time.monotonic()
    snapshot_download(repo_id=TEACHER_REPO, local_dir=str(weights_dir), allow_patterns=ALLOW_Q8)
    print(f"[hf-v15-teacher] downloaded q8 weights in {time.monotonic() - t_dl:.1f}s", flush=True)

    from zonos3 import program as prog
    from zonos3.engine import Audio, Done, Engine

    t_load = time.monotonic()
    engine = Engine.load(str(zdir), devices=(0,), precision="q8", max_streams=args.max_streams, warmup=True)
    print(f"[hf-v15-teacher] Engine.load(q8, max_streams={args.max_streams}) ready in {time.monotonic() - t_load:.1f}s", flush=True)

    codes_lock = threading.Lock()
    codes_by_req: dict[str, list[np.ndarray]] = {}
    for replica in engine.replicas:
        orig_dispatch = replica._dispatch

        def _make_wrapper(fn):
            def _wrapped(a, events):
                rid = getattr(getattr(getattr(a, "req", None), "stream", None), "request_id", None)
                if rid is not None:
                    captured = [
                        ev.codes.detach().cpu().numpy().astype(np.int16)
                        for ev in events
                        if isinstance(ev, prog.Frames)
                    ]
                    if captured:
                        with codes_lock:
                            codes_by_req.setdefault(rid, []).extend(captured)
                return fn(a, events)
            return _wrapped

        replica._dispatch = _make_wrapper(orig_dispatch)

    voices_cache: dict[str, Any] = {}

    def _upload_file(local_path: pathlib.Path, remote_path: str, msg: str) -> None:
        for attempt in range(4):
            try:
                api.upload_file(
                    path_or_fileobj=str(local_path),
                    path_in_repo=remote_path,
                    repo_id=STAGING_REPO,
                    repo_type="dataset",
                    commit_message=msg,
                )
                return
            except Exception as exc:
                print(f"[upload] retry {attempt+1}/4 for {remote_path}: {exc}", flush=True)
                time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"Failed to upload {remote_path} after 4 attempts")

    def _synth_anchors(spk_map: dict[str, str], out_dir: pathlib.Path, label: str, register: bool = True) -> list[str]:
        out_dir.mkdir(parents=True, exist_ok=True)
        failures: list[str] = []
        lock = threading.Lock()

        def _one(item: tuple[str, str]) -> None:
            syn_id, desc = item
            a_wav = out_dir / f"{syn_id}.wav"
            a_meta = out_dir / f"{syn_id}.meta.json"
            if not a_wav.is_file():
                ok = False
                last_err = ""
                for attempt in range(2):
                    try:
                        stream = engine.speak(
                            SYNTH_ANCHOR_TEXT,
                            voices=(),
                            instructions=f"Speaker description: {desc} Clean, natural neutral studio voice.",
                            language="en",
                            instruction_cfg=1.5,
                        )
                        parts: list[np.ndarray] = []
                        for ev in stream:
                            if isinstance(ev, Audio):
                                parts.append(ev.pcm.detach().cpu().float().numpy().reshape(-1))
                        with codes_lock:
                            codes_by_req.pop(stream.request_id, None)
                        arr = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
                        if arr.size >= 44100 * 1.5 and float(np.max(np.abs(arr))) >= 0.001:
                            sf.write(a_wav, np.clip(arr, -1.0, 1.0), 44100, subtype="PCM_16")
                            a_meta.write_text(
                                json.dumps({"voice": syn_id, "description": desc, "text": SYNTH_ANCHOR_TEXT, "duration_s": round(arr.size / 44100.0, 3)}) + "\n",
                                encoding="utf-8",
                            )
                            ok = True
                            break
                        last_err = f"too_short({arr.size/44100:.2f}s)"
                    except Exception as exc:
                        last_err = f"{type(exc).__name__}:{exc}"
                if not ok:
                    with lock:
                        failures.append(f"{syn_id}:{last_err}")
                    return
            if register:
                wav, sr = sf.read(str(a_wav), dtype="float32", always_2d=False)
                if wav.ndim == 2:
                    wav = wav.mean(axis=1)
                v_obj = engine.voice(torch.from_numpy(wav), int(sr), transcript=SYNTH_ANCHOR_TEXT)
                engine.register_voice(syn_id, v_obj)
                with lock:
                    voices_cache[syn_id] = v_obj

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, args.max_workers)) as pool:
            list(pool.map(_one, sorted(spk_map.items())))
        print(f"[{label}] anchors done {len(spk_map)-len(failures)}/{len(spk_map)} failures={len(failures)}", flush=True)
        return failures

    def _synth_rows(rows: list[dict[str, Any]], out_dir: pathlib.Path, label: str) -> dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        lock = threading.Lock()
        stop = threading.Event()
        stats = {"completed": 0, "clean": 0, "runaways": 0, "empties": 0, "errors": 0, "codes": 0, "clean_s": 0.0}
        manifest_lines: list[str] = []
        missing_voices = sorted({str(r["voice"]) for r in rows if r["voice"] not in voices_cache})
        if missing_voices:
            raise RuntimeError(
                f"[{label}] missing registered anchors for {len(missing_voices)} voices: {missing_voices[:10]}"
            )

        def _one(row: dict[str, Any]) -> None:
            if stop.is_set():
                return
            pid = row["prompt_id"]
            t_r = time.monotonic()
            rid: str | None = None
            try:
                voices = [voices_cache[row["voice"]]]
                reference_cfg = resolve_reference_cfg(row)
                stream = engine.speak(
                    row["teacher_text"],
                    voices=voices,
                    instructions=row.get("instructions") or None,
                    pauses=True,
                    language="en",
                    reference_cfg=reference_cfg,
                    instruction_cfg=row.get("instruction_cfg"),
                    tag_cfg=row.get("tag_cfg"),
                )
                rid = stream.request_id
                pcm_parts: list[np.ndarray] = []
                finish_reason = "unknown"
                for ev in stream:
                    if isinstance(ev, Audio):
                        pcm_parts.append(ev.pcm.detach().cpu().float().numpy().reshape(-1))
                    elif isinstance(ev, Done):
                        finish_reason = str(ev.finish_reason)
                with codes_lock:
                    code_parts = codes_by_req.pop(rid, [])
                audio = np.concatenate(pcm_parts) if pcm_parts else np.zeros(0, dtype=np.float32)
                dur_s = round(audio.size / 44100.0, 4)
                peak = float(np.max(np.abs(audio))) if audio.size else 0.0
                empty = bool(audio.size == 0 or peak < 0.001)
                runaway = check_runaway(row["plain_text"], dur_s)
                sf.write(out_dir / f"{pid}.flac", np.clip(audio, -1.0, 1.0), 44100, subtype="PCM_16")
                has_codes = False
                if code_parts:
                    codes = np.concatenate(code_parts, axis=0)
                    if codes.ndim == 2 and codes.shape[1] == 10 and codes.dtype == np.int16:
                        np.save(out_dir / f"{pid}.codes.npy", codes, allow_pickle=False)
                        has_codes = True
                meta = {
                    **row,
                    "reference_cfg": reference_cfg,
                    "audio": f"{pid}.flac",
                    "codes": f"{pid}.codes.npy" if has_codes else None,
                    "sample_rate": 44100,
                    "duration_s": dur_s,
                    "peak": round(peak, 5),
                    "finish_reason": finish_reason,
                    "empty": empty,
                    "runaway": runaway,
                    "gen_s": round(time.monotonic() - t_r, 3),
                }
                line = json.dumps(meta, ensure_ascii=False)
                with lock:
                    manifest_lines.append(line)
                    stats["completed"] += 1
                    if empty:
                        stats["empties"] += 1
                    elif runaway:
                        stats["runaways"] += 1
                    else:
                        stats["clean"] += 1
                        stats["clean_s"] += dur_s
                    if has_codes:
                        stats["codes"] += 1
                    if stats["completed"] % 250 == 0 or stats["completed"] == len(rows):
                        el = max(1e-6, time.monotonic() - t0)
                        rate_h = (stats["clean_s"] / 3600.0) / (el / 3600.0)
                        print(
                            f"[{label}] {stats['completed']}/{len(rows)} clean={stats['clean']} "
                            f"run={stats['runaways']} emp={stats['empties']} err={stats['errors']} "
                            f"codes={stats['codes']} h/GPU-h={rate_h:.2f}",
                            flush=True,
                        )
            except Exception as exc:
                if rid is not None:
                    with codes_lock:
                        codes_by_req.pop(rid, None)
                print(f"[{label}] ERR {pid}: {type(exc).__name__}: {exc}", flush=True)
                with lock:
                    stats["errors"] += 1
                    if stats["errors"] >= MAX_ERRORS_PER_SHARD:
                        stop.set()

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            list(pool.map(_one, rows))
        (out_dir / "manifest_raw.jsonl").write_text("\n".join(manifest_lines) + ("\n" if manifest_lines else ""), encoding="utf-8")
        el = max(1e-6, time.monotonic() - t0)
        clean_h = stats["clean_s"] / 3600.0
        return {
            "label": label,
            "total": len(rows),
            **stats,
            "clean_audio_hours": round(clean_h, 4),
            "elapsed_s": round(el, 1),
            "synth_h_per_gpu_h": round(clean_h / (el / 3600.0), 2),
        }

    def _assert_complete(res: dict[str, Any], label: str) -> None:
        if int(res.get("errors", 0)) != 0 or int(res.get("completed", 0)) != int(res.get("total", -1)):
            raise RuntimeError(
                f"[{label}] incomplete teacher phase: completed={res.get('completed')}/{res.get('total')} "
                f"errors={res.get('errors')}"
            )

    # --- Phase E1a: Repair 3 missing V1 anchors ---
    if not repairs_done and repair_spks:
        rdir = work_root / "v1_anchor_repairs"
        r_fail = _synth_anchors(repair_spks, rdir, "v1_anchor_repairs", register=False)
        if r_fail:
            raise RuntimeError(f"[v1_anchor_repairs] anchor failures: {r_fail[:10]}")
        tar_p = tars_root / "v1_anchor_repairs.tar"
        tar_b = _tar_dir(rdir, tar_p)
        _upload_file(tar_p, "v15_teacher/v1_anchor_repairs.tar", "upload v1_anchor_repairs.tar")
        done_p = tars_root / "v1_anchor_repairs.done.json"
        done_p.write_text(
            json.dumps(
                {
                    "total": len(repair_spks),
                    "wav_count": len(repair_spks) - len(r_fail),
                    "failures": r_fail,
                    "tar_bytes": tar_b,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        _upload_file(done_p, "v15_teacher/v1_anchor_repairs.done.json", "mark v1_anchor_repairs done")
        shutil.rmtree(rdir, ignore_errors=True)
        tar_p.unlink(missing_ok=True)

    # --- Phase E1b: 150 brand-new V1.5 synthetic neutral anchors ---
    anc_dir = work_root / "v15_synth_anchors"
    if not anchors_done:
        anc_fail = _synth_anchors(v15_spks, anc_dir, "v15_anchors", register=True)
        if anc_fail:
            raise RuntimeError(f"[v15_anchors] anchor failures: {anc_fail[:10]}")
        tar_p = tars_root / "v15_synth_anchors.tar"
        tar_b = _tar_dir(anc_dir, tar_p)
        _upload_file(tar_p, "v15_teacher/v15_synth_anchors.tar", "upload v15_synth_anchors.tar")
        done_p = tars_root / "v15_synth_anchors.done.json"
        done_p.write_text(
            json.dumps(
                {
                    "total": len(v15_spks),
                    "wav_count": len(v15_spks) - len(anc_fail),
                    "failures": anc_fail,
                    "tar_bytes": tar_b,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        _upload_file(done_p, "v15_teacher/v15_synth_anchors.done.json", "mark v15_synth_anchors done")
        tar_p.unlink(missing_ok=True)
    else:
        local_tar = hf_hub_download(repo_id=STAGING_REPO, filename="v15_teacher/v15_synth_anchors.tar", repo_type="dataset", token=token)
        anc_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(local_tar, "r") as tf:
            tf.extractall(anc_dir)
        missing_anchor_wavs = [sid for sid in v15_spks if not (anc_dir / f"{sid}.wav").is_file()]
        if missing_anchor_wavs:
            raise RuntimeError(
                f"[v15_anchors_reload] sentinel/tar incomplete; missing {len(missing_anchor_wavs)} "
                f"anchor wavs: {missing_anchor_wavs[:10]}"
            )
        reload_fail = _synth_anchors(v15_spks, anc_dir, "v15_anchors_reload", register=True)
        if reload_fail:
            raise RuntimeError(f"[v15_anchors_reload] anchor failures: {reload_fail[:10]}")

    # --- Phase E2: 2 balanced shards x 1,875 = 3,750 clips ---
    shards = make_balanced_shards(extra_rows)
    done_shards = {
        idx
        for idx in done_shards
        if idx < len(shards)
        and f"v15_teacher/v15_extra_{idx:02d}.tar" in remote_files
        and rows_done_ok(_remote_json(f"v15_teacher/v15_extra_{idx:02d}.done.json"), len(shards[idx]))
    }
    upload_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    pending_uploads: list[tuple[str, concurrent.futures.Future]] = []

    def _pack_upload_clean(idx: int, sdir: pathlib.Path, res: dict[str, Any]) -> None:
        tar_p = tars_root / f"v15_extra_{idx:02d}.tar"
        tar_b = _tar_dir(sdir, tar_p)
        _upload_file(tar_p, f"v15_teacher/v15_extra_{idx:02d}.tar", f"upload v15_extra_{idx:02d}")
        res["tar_bytes"] = tar_b
        done_p = tars_root / f"v15_extra_{idx:02d}.done.json"
        done_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        _upload_file(done_p, f"v15_teacher/v15_extra_{idx:02d}.done.json", f"mark v15_extra_{idx:02d} done")
        shutil.rmtree(sdir, ignore_errors=True)
        tar_p.unlink(missing_ok=True)
        print(f"[upload] COMMITTED v15_teacher/v15_extra_{idx:02d} ({tar_b/(1024*1024):.1f} MB)", flush=True)

    try:
        for idx, srows in enumerate(shards):
            if idx in done_shards:
                print(f"[phase-E2] skipping completed v15_extra_{idx:02d}", flush=True)
                continue
            elapsed_total = time.monotonic() - t_boot
            if elapsed_total >= args.max_wall_seconds - 120:
                print(f"[phase-E2] soft wall-clock cap hit ({elapsed_total:.1f}s); flushing uploads & exiting", flush=True)
                break
            sdir = work_root / f"v15_extra_{idx:02d}"
            res = _synth_rows(srows, sdir, f"v15_extra_{idx:02d}")
            _assert_complete(res, f"v15_extra_{idx:02d}")
            fut = upload_pool.submit(_pack_upload_clean, idx, sdir, res)
            pending_uploads.append((f"v15_extra_{idx:02d}", fut))
    finally:
        for name, f in pending_uploads:
            print(f"[upload] waiting for {name}...", flush=True)
            f.result()
        upload_pool.shutdown(wait=True)
        try:
            engine.close()
        except Exception:
            pass
    el = time.monotonic() - t_boot
    print(f"[hf-v15-teacher] ALL DONE in {el:.1f}s (est H200 ${(el/3600.0)*H200_HOURLY_USD:.2f})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-wall-seconds", type=float, default=1440.0)
    p.add_argument("--max-workers", type=int, default=24)
    p.add_argument("--max-streams", type=int, default=32)
    args = p.parse_args()
    run_live(args)


if __name__ == "__main__":
    main()
