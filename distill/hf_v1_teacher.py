"""Self-contained HF Jobs H200 Teacher Factory for ZONOS3-Small -> ZONOS3-Mini V1.

Runs all 4 crash-safe, resumable phases in a single H200 (141 GB HBM3e) boot, pushing
tarred shards (44.1 kHz mono PCM16 FLAC + raw un-delayed int16[F,10] ZAC-1 .codes.npy
+ manifest_raw.jsonl) straight to private HF dataset repo `${ZONOS3_STAGING_REPO}`:

  Phase A: teacher_eval_v1     (120 clips, frozen eval-v1 61B Teacher ceiling)
  Phase B: unseen_synth_150    (10 unseen speakers + 150 clips, zero-shot eval)
  Phase C: v1_teacher/anchors  (120 V1 synthetic neutral anchors, uploaded immediately)
  Phase D: v1_teacher/shard_XX (12 shards x 2,500 = 30,000 clips, background upload)

Local validation (zero spend):
    python -m py_compile distill/hf_v1_teacher.py && uv run python distill/hf_v1_teacher.py --dry-run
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
SHARD_SIZE = 2500
N_SHARDS = 12
MIN_SHARD0_H_PER_GPU_H = 15.0
MAX_RUNAWAY_FRAC = 0.05
MAX_EMPTY_FRAC = 0.02
MAX_ERRORS_PER_SHARD = 25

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

TAG_MAP_TEACHER = {
    "[sigh]": "[Sigh]",
    "[laugh]": "[Laughter]",
    "[whisper]": "[Whispering]",
}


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
    """Validate a teacher phase/shard done sentinel before treating it as resumable."""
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


def map_eval_row_for_teacher(row: dict[str, Any]) -> dict[str, Any]:
    """Convert a frozen benchmarks/data/eval_v1.jsonl row into teacher speak() fields."""
    text = row["text"]
    teacher_text = text
    for src_tag, dst_tag in TAG_MAP_TEACHER.items():
        teacher_text = teacher_text.replace(src_tag, dst_tag)
    tags = list(row.get("tags") or [])
    if row.get("custom") and tags:
        cue_inner = tags[0].strip()[1:-1].strip()
        instr = f"Deliver naturally with this acting direction: {cue_inner}."
    elif tags:
        instr = f"Follow the inline acting cue faithfully ({' '.join(tags)})."
    elif row.get("bucket") == "short_ack":
        instr = "Brief, crisp, decisive acknowledgment ending cleanly with no trailing speech."
    elif row.get("bucket") == "literal_negative":
        instr = "Natural neutral reading; pronounce every word clearly as literal speech."
    elif row.get("bucket") == "adversarial":
        instr = "Crisp exact articulation of every word, number, date, and negation."
    else:
        instr = "Clean, natural conversational studio voice with clear diction."
    return {
        "prompt_id": row["id"],
        "voice": row["voice"],
        "speaker_type": "voiceai_ref",
        "voice_description": None,
        "bucket": row["bucket"],
        "custom": bool(row.get("custom")),
        "text": text,
        "teacher_text": teacher_text,
        "plain_text": row["plain_text"],
        "tags": tags,
        "target_literal_words": list(row.get("target_literal_words") or []),
        "instructions": instr,
        "reference_cfg": 1.35,
        "instruction_cfg": 1.4,
        "tag_cfg": 1.6 if tags else 1.0,
        "seed": int(row.get("seed", 20261226)),
    }


def make_balanced_shards(rows: list[dict[str, Any]], shard_size: int = SHARD_SIZE, seed: int = 20261226) -> list[list[dict[str, Any]]]:
    """Deterministically shuffle so every shard mirrors full speaker & bucket mix."""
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
    staging = pathlib.Path(args.staging_dir)
    work_root = pathlib.Path("/tmp/work")
    work_root.mkdir(parents=True, exist_ok=True)
    tars_root = pathlib.Path("/tmp/tars")
    tars_root.mkdir(parents=True, exist_ok=True)

    token = os.environ.get("HF_TOKEN") or None
    if not token:
        raise RuntimeError("HF_TOKEN secret is required to upload shards to private repo.")
    api = HfApi(token=token)
    remote_files = set(api.list_repo_files(repo_id=STAGING_REPO, repo_type="dataset"))
    print(f"[hf-teacher] staging repo has {len(remote_files)} files; gpu={torch.cuda.get_device_name(0)}", flush=True)

    def _remote_json(remote_path: str) -> dict[str, Any] | None:
        if remote_path not in remote_files:
            return None
        try:
            local = hf_hub_download(repo_id=STAGING_REPO, filename=remote_path, repo_type="dataset", token=token)
            return json.loads(pathlib.Path(local).read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[resume] ignoring invalid sentinel {remote_path}: {exc}", flush=True)
            return None

    # 1. Check which phases are already complete (validate sentinel contents + tar presence)
    eval_done = (
        "teacher_eval_v1/teacher_eval_v1.tar" in remote_files
        and rows_done_ok(_remote_json("teacher_eval_v1/done.json"), 120)
    )
    unseen_done = (
        "unseen_synth_150/unseen_synth_150.tar" in remote_files
        and rows_done_ok(_remote_json("unseen_synth_150/done.json"), 150)
    )
    anchors_done = (
        "v1_teacher/synth_anchors.tar" in remote_files
        and anchors_done_ok(_remote_json("v1_teacher/synth_anchors.done.json"), 120)
    )
    done_shards = {
        i
        for i in range(N_SHARDS)
        if f"v1_teacher/shard_{i:02d}.tar" in remote_files
        and rows_done_ok(_remote_json(f"v1_teacher/shard_{i:02d}.done.json"), SHARD_SIZE)
    }
    print(f"[hf-teacher] resume state: eval={eval_done} unseen={unseen_done} anchors={anchors_done} shards={sorted(done_shards)}", flush=True)
    if eval_done and unseen_done and anchors_done and len(done_shards) == N_SHARDS:
        print("[hf-teacher] ALL phases already complete!", flush=True)
        return

    # 2. Download ONLY native q8 ZONOS3-Small weights onto local NVMe
    weights_dir = pathlib.Path("/tmp/weights/ZONOS3-Small")
    zdir = weights_dir / "zonos3"
    t_dl = time.monotonic()
    snapshot_download(repo_id=TEACHER_REPO, local_dir=str(weights_dir), allow_patterns=ALLOW_Q8)
    print(f"[hf-teacher] downloaded q8 weights in {time.monotonic() - t_dl:.1f}s", flush=True)

    # 3. Load ZONOS3-Small q8 Engine on H200
    from zonos3 import program as prog
    from zonos3.engine import Audio, Done, Engine

    t_load = time.monotonic()
    engine = Engine.load(str(zdir), devices=(0,), precision="q8", max_streams=args.max_streams, warmup=True)
    print(f"[hf-teacher] Engine.load(precision=q8, max_streams={args.max_streams}) ready in {time.monotonic() - t_load:.1f}s", flush=True)

    # Hook Replica._dispatch to capture raw un-delayed int16[F,10] ZAC-1 codes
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

    # Register 6 VoiceAI ref voices
    refs_dir = staging / "refs"
    refs_meta = json.loads((refs_dir / "transcripts.json").read_text(encoding="utf-8"))
    voices_cache: dict[str, Any] = {}
    for vname, info in refs_meta.items():
        wpath = refs_dir / f"{vname}.wav"
        if wpath.is_file():
            wav, sr = sf.read(str(wpath), dtype="float32", always_2d=False)
            if wav.ndim == 2:
                wav = wav.mean(axis=1)
            v_obj = engine.voice(torch.from_numpy(wav), int(sr), transcript=info["text"])
            engine.register_voice(vname, v_obj)
            voices_cache[vname] = v_obj
    print(f"[hf-teacher] registered {len(voices_cache)} VoiceAI ref voices", flush=True)
    missing_refs = sorted(set(refs_meta) - set(voices_cache))
    if missing_refs:
        raise RuntimeError(f"[hf-teacher] missing VoiceAI ref WAVs: {missing_refs}")

    def _upload_file(local_path: pathlib.Path, remote_path: str, msg: str) -> None:
        for attempt in range(3):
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
                print(f"[upload] retry {attempt+1}/3 for {remote_path}: {exc}", flush=True)
                time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"Failed to upload {remote_path} after 3 attempts")

    def _synth_anchors(spk_map: dict[str, str], out_dir: pathlib.Path, label: str) -> list[str]:
        out_dir.mkdir(parents=True, exist_ok=True)
        failures: list[str] = []
        lock = threading.Lock()

        def _one(item: tuple[str, str]) -> None:
            syn_id, desc = item
            a_wav = out_dir / f"{syn_id}.wav"
            a_meta = out_dir / f"{syn_id}.meta.json"
            if not a_wav.is_file():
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
                    if arr.size < 44100 * 1.5 or float(np.max(np.abs(arr))) < 0.001:
                        with lock:
                            failures.append(f"{syn_id}:too_short({arr.size/44100:.2f}s)")
                        return
                    sf.write(a_wav, np.clip(arr, -1.0, 1.0), 44100, subtype="PCM_16")
                    a_meta.write_text(
                        json.dumps({"voice": syn_id, "description": desc, "text": SYNTH_ANCHOR_TEXT, "duration_s": round(arr.size / 44100.0, 3)}) + "\n",
                        encoding="utf-8",
                    )
                except Exception as exc:
                    with lock:
                        failures.append(f"{syn_id}:{type(exc).__name__}:{exc}")
                    return
            wav, sr = sf.read(str(a_wav), dtype="float32", always_2d=False)
            if wav.ndim == 2:
                wav = wav.mean(axis=1)
            v_obj = engine.voice(torch.from_numpy(wav), int(sr), transcript=SYNTH_ANCHOR_TEXT)
            engine.register_voice(syn_id, v_obj)
            with lock:
                voices_cache[syn_id] = v_obj

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, args.max_workers)) as pool:
            list(pool.map(_one, sorted(spk_map.items())))
        print(f"[{label}] anchors registered {len(spk_map)-len(failures)}/{len(spk_map)} failures={len(failures)}", flush=True)
        return failures

    def _synth_rows(rows: list[dict[str, Any]], out_dir: pathlib.Path, label: str, stop_after_errors: int = MAX_ERRORS_PER_SHARD) -> dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = out_dir / "manifest_raw.jsonl"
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
                    if stats["errors"] >= stop_after_errors:
                        stop.set()

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            list(pool.map(_one, rows))
        manifest_path.write_text("\n".join(manifest_lines) + ("\n" if manifest_lines else ""), encoding="utf-8")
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

    # --- Phase A: 120-clip 61B Teacher eval-v1 ceiling ---
    if not eval_done:
        eval_src = [json.loads(l) for l in (staging / "eval" / "eval_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        eval_rows = [map_eval_row_for_teacher(r) for r in eval_src]
        d = work_root / "teacher_eval_v1"
        res = _synth_rows(eval_rows, d, "teacher_eval_v1")
        _assert_complete(res, "teacher_eval_v1")
        tar_p = tars_root / "teacher_eval_v1.tar"
        tar_b = _tar_dir(d, tar_p)
        _upload_file(tar_p, "teacher_eval_v1/teacher_eval_v1.tar", "upload teacher_eval_v1.tar")
        res["tar_bytes"] = tar_b
        done_p = tars_root / "teacher_eval_v1.done.json"
        done_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        _upload_file(done_p, "teacher_eval_v1/done.json", "mark teacher_eval_v1 done")
        shutil.rmtree(d, ignore_errors=True)
        tar_p.unlink(missing_ok=True)
        print(f"[phase-A] DONE teacher_eval_v1: {json.dumps(res)}", flush=True)

    # --- Phase B: 10 unseen speakers + 150-clip zero-shot eval ---
    if not unseen_done:
        u_rows = [json.loads(l) for l in (staging / "prompts" / "v1_unseen_synth_150.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        u_spks = {r["voice"]: r["voice_description"] for r in u_rows if r.get("voice_description")}
        d = work_root / "unseen_synth_150"
        anc_dir = d / "synth_anchors"
        anc_fail = _synth_anchors(u_spks, anc_dir, "unseen_anchors")
        if anc_fail:
            raise RuntimeError(f"[unseen_anchors] anchor failures: {anc_fail[:10]}")
        res = _synth_rows(u_rows, d, "unseen_synth_150")
        _assert_complete(res, "unseen_synth_150")
        res["anchor_failures"] = anc_fail
        tar_p = tars_root / "unseen_synth_150.tar"
        tar_b = _tar_dir(d, tar_p)
        _upload_file(tar_p, "unseen_synth_150/unseen_synth_150.tar", "upload unseen_synth_150.tar")
        res["tar_bytes"] = tar_b
        done_p = tars_root / "unseen_synth_150.done.json"
        done_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        _upload_file(done_p, "unseen_synth_150/done.json", "mark unseen_synth_150 done")
        shutil.rmtree(d, ignore_errors=True)
        tar_p.unlink(missing_ok=True)
        print(f"[phase-B] DONE unseen_synth_150: {json.dumps(res)}", flush=True)

    # --- Phase C: 120 V1 synthetic neutral anchors ---
    exp_rows = [json.loads(l) for l in (staging / "prompts" / "v1_expansion_30k.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v1_spks = {r["voice"]: r["voice_description"] for r in exp_rows if r.get("speaker_type") == "voice_design" and r.get("voice_description")}
    anc_dir = work_root / "v1_synth_anchors"
    anchors_done = anchors_done and anchors_done_ok(
        _remote_json("v1_teacher/synth_anchors.done.json"), len(v1_spks)
    )
    if not anchors_done:
        anc_fail = _synth_anchors(v1_spks, anc_dir, "v1_anchors")
        if anc_fail:
            raise RuntimeError(f"[v1_anchors] anchor failures: {anc_fail[:10]}")
        tar_p = tars_root / "synth_anchors.tar"
        tar_b = _tar_dir(anc_dir, tar_p)
        _upload_file(tar_p, "v1_teacher/synth_anchors.tar", "upload v1 synth_anchors.tar")
        done_p = tars_root / "synth_anchors.done.json"
        done_p.write_text(
            json.dumps(
                {
                    "total": len(v1_spks),
                    "wav_count": len(v1_spks) - len(anc_fail),
                    "failures": anc_fail,
                    "tar_bytes": tar_b,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        _upload_file(done_p, "v1_teacher/synth_anchors.done.json", "mark v1 synth_anchors done")
        tar_p.unlink(missing_ok=True)
    else:
        local_tar = hf_hub_download(repo_id=STAGING_REPO, filename="v1_teacher/synth_anchors.tar", repo_type="dataset", token=token)
        anc_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(local_tar, "r") as tf:
            tf.extractall(anc_dir)
        missing_anchor_wavs = [sid for sid in v1_spks if not (anc_dir / f"{sid}.wav").is_file()]
        if missing_anchor_wavs:
            raise RuntimeError(
                f"[v1_anchors_reload] sentinel/tar incomplete; missing {len(missing_anchor_wavs)} "
                f"anchor wavs: {missing_anchor_wavs[:10]}"
            )
        reload_fail = _synth_anchors(v1_spks, anc_dir, "v1_anchors_reload")
        if reload_fail:
            raise RuntimeError(f"[v1_anchors_reload] anchor failures: {reload_fail[:10]}")

    # --- Phase D: 12 balanced shards x 2,500 = 30,000 clips with background upload ---
    shards = make_balanced_shards(exp_rows)
    done_shards = {
        idx
        for idx in done_shards
        if idx < len(shards)
        and f"v1_teacher/shard_{idx:02d}.tar" in remote_files
        and rows_done_ok(_remote_json(f"v1_teacher/shard_{idx:02d}.done.json"), len(shards[idx]))
    }
    upload_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    pending_uploads: list[tuple[str, concurrent.futures.Future]] = []

    def _pack_upload_and_clean(idx: int, sdir: pathlib.Path, res: dict[str, Any]) -> None:
        tar_p = tars_root / f"shard_{idx:02d}.tar"
        tar_b = _tar_dir(sdir, tar_p)
        _upload_file(tar_p, f"v1_teacher/shard_{idx:02d}.tar", f"upload v1 shard_{idx:02d}")
        res["tar_bytes"] = tar_b
        done_p = tars_root / f"shard_{idx:02d}.done.json"
        done_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        _upload_file(done_p, f"v1_teacher/shard_{idx:02d}.done.json", f"mark v1 shard_{idx:02d} done")
        shutil.rmtree(sdir, ignore_errors=True)
        tar_p.unlink(missing_ok=True)
        print(f"[upload] COMMITTED v1_teacher/shard_{idx:02d} ({tar_b/(1024*1024):.1f} MB)", flush=True)

    try:
        for idx, srows in enumerate(shards):
            if idx in done_shards:
                print(f"[phase-D] skipping completed shard_{idx:02d}", flush=True)
                continue
            elapsed_total = time.monotonic() - t_boot
            if elapsed_total >= args.max_wall_seconds - 180:
                print(f"[phase-D] soft wall-clock cap hit ({elapsed_total:.1f}s); flushing uploads & exiting cleanly", flush=True)
                break
            sdir = work_root / f"shard_{idx:02d}"
            res = _synth_rows(srows, sdir, f"shard_{idx:02d}")
            _assert_complete(res, f"shard_{idx:02d}")
            # Shard 0 throughput & quality gate!
            if idx == 0:
                comp = max(1, res["completed"])
                run_f = res["runaways"] / comp
                emp_f = res["empties"] / comp
                gate_ok = (
                    res["synth_h_per_gpu_h"] >= MIN_SHARD0_H_PER_GPU_H
                    and run_f <= MAX_RUNAWAY_FRAC
                    and emp_f <= MAX_EMPTY_FRAC
                    and res["errors"] < MAX_ERRORS_PER_SHARD
                )
                res["shard0_gate_ok"] = gate_ok
                print(f"[shard0-gate] ok={gate_ok} h/GPU-h={res['synth_h_per_gpu_h']} run_f={run_f:.4f} emp_f={emp_f:.4f} err={res['errors']}", flush=True)
                if not gate_ok:
                    raise RuntimeError(f"SHARD 0 GATE FAILED: {json.dumps(res)}")
                _pack_upload_and_clean(idx, sdir, res)
                continue
            fut = upload_pool.submit(_pack_upload_and_clean, idx, sdir, res)
            pending_uploads.append((f"shard_{idx:02d}", fut))
            # Drain finished uploads & propagate any upload error fast
            still_pending = []
            for name, f in pending_uploads:
                if f.done():
                    f.result()
                else:
                    still_pending.append((name, f))
            pending_uploads = still_pending
    finally:
        for name, f in pending_uploads:
            print(f"[upload] waiting for {name}...", flush=True)
            f.result()
        upload_pool.shutdown(wait=True)
        try:
            engine.close()
        except Exception:
            pass
    print(f"[hf-teacher] ALL DONE in {(time.monotonic() - t_boot):.1f}s (est H200 ${((time.monotonic()-t_boot)/3600.0)*H200_HOURLY_USD:.2f})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--run", action="store_true")
    p.add_argument("--staging-dir", default="/staging")
    p.add_argument("--max-wall-seconds", type=float, default=7200.0)
    p.add_argument("--max-workers", type=int, default=24)
    p.add_argument("--max-streams", type=int, default=32)
    args = p.parse_args()
    if args.dry_run:
        root = pathlib.Path(__file__).resolve().parent.parent
        # Map local repo layout cleanly for dry-run
        tmp_map = {
            "eval": root / "benchmarks" / "data" / "eval_v1.jsonl",
            "unseen": root / "distill" / "data" / "v1_unseen_synth_150.jsonl",
            "exp": root / "distill" / "data" / "v1_expansion_30k.jsonl",
        }
        eval_rows = [json.loads(l) for l in tmp_map["eval"].read_text(encoding="utf-8").splitlines() if l.strip()]
        unseen_rows = [json.loads(l) for l in tmp_map["unseen"].read_text(encoding="utf-8").splitlines() if l.strip()]
        exp_rows = [json.loads(l) for l in tmp_map["exp"].read_text(encoding="utf-8").splitlines() if l.strip()]
        shards = make_balanced_shards(exp_rows)
        s0_buckets: dict[str, int] = {}
        for r in shards[0]:
            s0_buckets[r["bucket"]] = s0_buckets.get(r["bucket"], 0) + 1
        est_raw_h = (len(exp_rows) * 4.66 + len(eval_rows) * 4.2 + len(unseen_rows) * 4.66) / 3600.0
        print(json.dumps({
            "dry_run": True,
            "eval_v1_count": len(eval_rows),
            "unseen_count": len(unseen_rows),
            "unseen_speakers": len({r["voice"] for r in unseen_rows}),
            "v1_30k_count": len(exp_rows),
            "v1_synth_speakers": len({r["voice"] for r in exp_rows if r["speaker_type"] == "voice_design"}),
            "n_shards": len(shards),
            "shard_sizes": [len(s) for s in shards],
            "shard_0_buckets": s0_buckets,
            "est_total_raw_hours": round(est_raw_h, 2),
            "est_h200_hours_at_24h_per_h": round(est_raw_h / 24.0 + 0.10, 2),
            "est_h200_usd": round((est_raw_h / 24.0 + 0.10) * H200_HOURLY_USD, 2),
        }, indent=2))
        return
    run_live(args)


if __name__ == "__main__":
    main()
