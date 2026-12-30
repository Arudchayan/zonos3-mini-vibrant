"""Self-contained HF Jobs H200 61B Teacher runner for SOTA public benchmarks (380 clips).

Synthesizes the exact 380 SOTA prompts (`EmergentTTS-Eval` 180 + `Seed-TTS-eval EN` 200)
packed in `sota_teacher/sota_inputs.tar` on private HF dataset repo
`${ZONOS3_STAGING_REPO}`:

  Phase 1 (mandatory):
      380/380 61B Teacher WAVs (44.1 kHz mono PCM16) ->
      `sota_teacher/sota_teacher_61b.tar` + `sota_teacher/sota_teacher_61b.done.json`

  Phase 2 (optional, strictly gated):
      ONLY AFTER all 380/380 WAVs finish AND if >= 180s remain under `--max-wall-seconds`:
      40 matched-text 61B minimal pairs (80 clips: neutral vs tagged/instructed across
      [whisper], [sigh], [laugh], [firm urgent shout], [measured dry irony]) with raw
      int16[F,10] ZAC-1 `.codes.npy` ->
      `sota_teacher/minimal_pairs_v11.tar` + `sota_teacher/minimal_pairs_v11.done.json`

Hard budget cap: `--max-wall-seconds 900` (<= $1.25 on H200 at $5/hr).

Local validation (zero spend):
    python -m py_compile distill/hf_v15_sota_teacher.py
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import re
import shutil
import tarfile
import threading
import time
from typing import Any

STAGING_REPO = os.environ.get("ZONOS3_STAGING_REPO", "")
TEACHER_REPO = "Zyphra/ZONOS3-Small"
H200_HOURLY_USD = 5.00
EXPECTED_SOTA_COUNT = 380
MIN_REMAINING_FOR_MINIMAL_PAIRS_S = 180.0
UPLOAD_SAFETY_MARGIN_S = 60.0


def sota_done_ok(payload: dict[str, Any] | None, expected: int = EXPECTED_SOTA_COUNT) -> bool:
    if not isinstance(payload, dict) or expected <= 0:
        return False
    return (
        payload.get("expected") == expected
        and payload.get("completed") == expected
        and payload.get("nonempty_wavs") == expected
        and int(payload.get("errors", 0)) == 0
        and not payload.get("failed_ids")
        and int(payload.get("tar_bytes", 0)) > 0
    )


def mp_done_ok(payload: dict[str, Any] | None) -> bool:
    if not isinstance(payload, dict):
        return False
    return (
        payload.get("pairs_expected") == 40
        and payload.get("clips_expected") == 80
        and payload.get("completed") == 80
        and payload.get("codes") == 80
        and int(payload.get("errors", 0)) == 0
        and not payload.get("stopped_early_cap")
        and int(payload.get("tar_bytes", 0)) > 0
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

MINIMAL_PAIR_SPEAKERS = [
    "Savannah_en-American_F_1",
    "Imogen_en-British_F_1",
    "Cillian_en-Irish_M_1",
    "Rupert_en-British_M_1",
]

MINIMAL_PAIR_STYLES: list[dict[str, Any]] = [
    {
        "style": "whisper",
        "label": "[whisper]",
        "teacher_prefix": "[Whispering] ",
        "instructions": "Deliver in a soft, natural, intimate whisper with clear intelligibility.",
        "tag_cfg": 1.5,
        "instruction_cfg": 1.5,
    },
    {
        "style": "sigh",
        "label": "[sigh]",
        "teacher_prefix": "[Sigh] ",
        "instructions": "Include a natural, audible sigh before speaking the sentence.",
        "tag_cfg": 1.5,
        "instruction_cfg": 1.5,
    },
    {
        "style": "laugh",
        "label": "[laugh]",
        "teacher_prefix": "[Laughter] ",
        "instructions": "Include a warm, natural chuckle or laugh as part of the delivery.",
        "tag_cfg": 1.5,
        "instruction_cfg": 1.5,
    },
    {
        "style": "urgent_shout",
        "label": "[firm urgent shout]",
        "teacher_prefix": "",
        "instructions": "Deliver with firm, urgent, projected shouting energy and crisp articulation.",
        "tag_cfg": None,
        "instruction_cfg": 1.5,
    },
    {
        "style": "dry_irony",
        "label": "[measured dry irony]",
        "teacher_prefix": "",
        "instructions": "Deliver with measured, deadpan dry irony and understated restraint.",
        "tag_cfg": None,
        "instruction_cfg": 1.5,
    },
]

MINIMAL_PAIR_TEXTS: dict[str, list[str]] = {
    "whisper": [
        "Keep the door closed and wait until the hallway lights go completely dark.",
        "Do not mention the revised contract until everyone has left the conference room.",
    ],
    "sigh": [
        "We rebuilt the entire schedule twice today and the vendor still pushed delivery back.",
        "I checked every line in the spreadsheet and somehow the totals are still off.",
    ],
    "laugh": [
        "Wait until you hear what the automated dialer told the regional director this morning.",
        "I honestly thought that shortcut would save an hour and it broke the coffee machine.",
    ],
    "urgent_shout": [
        "Step back from the loading bay right now, the freight lift is coming down fast.",
        "Kill the main breaker immediately and get everybody clear of the panel.",
    ],
    "dry_irony": [
        "What a stunning triumph of planning to schedule the fire drill during the client demo.",
        "Naturally, the one backup server we forgot to test is the exact one that crashed.",
    ],
}


def build_minimal_pairs_specs() -> list[dict[str, Any]]:
    """Build exactly 40 matched-text minimal pairs (80 clips: 40 neutral + 40 styled)."""
    rows: list[dict[str, Any]] = []
    pair_idx = 0
    for style_spec in MINIMAL_PAIR_STYLES:
        style = style_spec["style"]
        texts = MINIMAL_PAIR_TEXTS[style]
        for spk_i, voice in enumerate(MINIMAL_PAIR_SPEAKERS):
            for t_i, plain_text in enumerate(texts):
                pair_id = f"mp_{pair_idx:02d}_{style}_{spk_i}_{t_i}"
                # Neutral sibling
                rows.append({
                    "id": f"{pair_id}_neutral",
                    "pair_id": pair_id,
                    "variant": "neutral",
                    "style": style,
                    "label": "neutral",
                    "voice": voice,
                    "plain_text": plain_text,
                    "teacher_text": plain_text,
                    "instructions": "Clean, natural neutral conversational studio voice with clear diction.",
                    "tag_cfg": None,
                    "instruction_cfg": 1.0,
                })
                # Styled sibling
                rows.append({
                    "id": f"{pair_id}_styled",
                    "pair_id": pair_id,
                    "variant": "styled",
                    "style": style,
                    "label": style_spec["label"],
                    "voice": voice,
                    "plain_text": plain_text,
                    "teacher_text": f"{style_spec['teacher_prefix']}{plain_text}",
                    "instructions": style_spec["instructions"],
                    "tag_cfg": style_spec["tag_cfg"],
                    "instruction_cfg": style_spec["instruction_cfg"],
                })
                pair_idx += 1
    assert pair_idx == 40 and len(rows) == 80
    return rows


def estimate_expected_seconds(plain_text: str) -> float:
    return max(1.0, max(1, len(plain_text.split())) / 2.6 + 1.0)


def check_runaway(plain_text: str, audio_s: float) -> bool:
    return bool(audio_s > 60.0 or audio_s > max(10.0, 3.5 * estimate_expected_seconds(plain_text)))


def _tar_dir(src_dir: pathlib.Path, out_tar: pathlib.Path) -> int:
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w") as tf:
        for item in sorted(src_dir.iterdir()):
            tf.add(item, arcname=item.name)
    return out_tar.stat().st_size


def _sanitize_unknown_brackets(text: str) -> str:
    return re.sub(r"\[([^\]]+)\]", r" \1 ", text)


def run_live(args: argparse.Namespace) -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    os.environ["QUACK_CACHE_DIR"] = "/tmp/quack_cache"
    pathlib.Path("/tmp/quack_cache").mkdir(parents=True, exist_ok=True)
    t_py_start = time.monotonic()
    container_start_epoch = float(os.environ.get("JOB_START_EPOCH", time.time()))

    def container_elapsed_s() -> float:
        return max(time.monotonic() - t_py_start, time.time() - container_start_epoch)

    def remaining_wall_s() -> float:
        return args.max_wall_seconds - container_elapsed_s()

    work_root = pathlib.Path("/tmp/work")
    tars_root = pathlib.Path("/tmp/tars")
    inputs_dir = work_root / "sota_inputs"
    work_root.mkdir(parents=True, exist_ok=True)
    tars_root.mkdir(parents=True, exist_ok=True)
    inputs_dir.mkdir(parents=True, exist_ok=True)

    token = os.environ.get("HF_TOKEN") or None
    if not token:
        raise RuntimeError("HF_TOKEN secret is required to read/upload private staging repo.")
    api = HfApi(token=token)
    repo_info = api.dataset_info(STAGING_REPO)
    if not repo_info.private:
        raise RuntimeError(f"SAFETY STOP: {STAGING_REPO} is NOT private!")

    remote_files = set(api.list_repo_files(repo_id=STAGING_REPO, repo_type="dataset"))
    print(
        f"[hf-sota-teacher] staging private=True files={len(remote_files)} "
        f"gpu={torch.cuda.get_device_name(0)} elapsed_boot={container_elapsed_s():.1f}s "
        f"max_wall={args.max_wall_seconds:.0f}s",
        flush=True,
    )

    def _remote_json(remote_path: str) -> dict[str, Any] | None:
        if remote_path not in remote_files:
            return None
        try:
            local = hf_hub_download(repo_id=STAGING_REPO, filename=remote_path, repo_type="dataset", token=token)
            return json.loads(pathlib.Path(local).read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[resume] ignoring invalid sentinel {remote_path}: {exc}", flush=True)
            return None

    sota_done = (
        "sota_teacher/sota_teacher_61b.tar" in remote_files
        and sota_done_ok(_remote_json("sota_teacher/sota_teacher_61b.done.json"))
    )
    mp_done = (
        "sota_teacher/minimal_pairs_v11.tar" in remote_files
        and mp_done_ok(_remote_json("sota_teacher/minimal_pairs_v11.done.json"))
    )
    print(f"[hf-sota-teacher] resume: sota_done={sota_done} mp_done={mp_done}", flush=True)
    if sota_done and mp_done:
        print("[hf-sota-teacher] ALL phases already complete!", flush=True)
        return

    # Extract packed inputs tar (mounted /staging preferred, fallback to API download)
    mounted_inputs = pathlib.Path("/staging/sota_teacher/sota_inputs.tar")
    if mounted_inputs.is_file():
        inputs_tar = mounted_inputs
    else:
        inputs_tar = pathlib.Path(
            hf_hub_download(
                repo_id=STAGING_REPO,
                filename="sota_teacher/sota_inputs.tar",
                repo_type="dataset",
                token=token,
            )
        )
    with tarfile.open(inputs_tar, "r") as tf:
        tf.extractall(inputs_dir)

    prompts = json.loads((inputs_dir / "prompts.json").read_text(encoding="utf-8"))
    ref_entries = json.loads((inputs_dir / "refs_manifest.json").read_text(encoding="utf-8"))
    print(
        f"[hf-sota-teacher] unpacked prompts={len(prompts)} refs={len(ref_entries)} "
        f"elapsed={container_elapsed_s():.1f}s",
        flush=True,
    )
    if len(prompts) != EXPECTED_SOTA_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_SOTA_COUNT} prompts, got {len(prompts)}")

    # Download ONLY native q8 ZONOS3-Small weights onto local NVMe
    weights_dir = pathlib.Path("/tmp/weights/ZONOS3-Small")
    zdir = weights_dir / "zonos3"
    t_dl = time.monotonic()
    snapshot_download(repo_id=TEACHER_REPO, local_dir=str(weights_dir), allow_patterns=ALLOW_Q8)
    print(f"[hf-sota-teacher] downloaded q8 weights in {time.monotonic() - t_dl:.1f}s (total {container_elapsed_s():.1f}s)", flush=True)

    from zonos3 import program as prog
    from zonos3.engine import Audio, Done, Engine

    t_load = time.monotonic()
    engine = Engine.load(str(zdir), devices=(0,), precision="q8", max_streams=args.max_streams, warmup=True)
    print(
        f"[hf-sota-teacher] Engine.load(q8, max_streams={args.max_streams}) ready in "
        f"{time.monotonic() - t_load:.1f}s (total {container_elapsed_s():.1f}s, remaining {remaining_wall_s():.1f}s)",
        flush=True,
    )

    codes_lock = threading.Lock()
    codes_by_req: dict[str, list[np.ndarray]] = {}
    capture_codes = threading.Event()
    for replica in engine.replicas:
        orig_dispatch = replica._dispatch

        def _make_wrapper(fn):
            def _wrapped(a, events):
                if capture_codes.is_set():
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
                time.sleep(4 * (attempt + 1))
        raise RuntimeError(f"Failed to upload {remote_path} after 4 attempts")

    # Register all reference voices (4 VoiceAI stock refs + 200 Seed-TTS refs)
    t_reg = time.monotonic()
    voices_cache: dict[str, Any] = {}
    reg_failures: list[str] = []
    for ref_key, info in sorted(ref_entries.items()):
        wpath = inputs_dir / info["tar_path"]
        try:
            wav, sr = sf.read(str(wpath), dtype="float32", always_2d=False)
            if wav.ndim == 2:
                wav = wav.mean(axis=1)
            v_obj = engine.voice(torch.from_numpy(wav), int(sr), transcript=info.get("transcript") or None)
            engine.register_voice(ref_key, v_obj)
            voices_cache[ref_key] = v_obj
        except Exception as exc:
            reg_failures.append(f"{ref_key}:{type(exc).__name__}:{exc}")
            print(f"[ref-reg] ERR {ref_key}: {type(exc).__name__}: {exc}", flush=True)
    print(
        f"[hf-sota-teacher] registered {len(voices_cache)}/{len(ref_entries)} voices "
        f"failures={len(reg_failures)} in {time.monotonic() - t_reg:.1f}s "
        f"(total {container_elapsed_s():.1f}s, remaining {remaining_wall_s():.1f}s)",
        flush=True,
    )
    if reg_failures:
        raise RuntimeError(f"Voice registration failures ({len(reg_failures)}): {reg_failures[:5]}")

    sota_completed_all = sota_done

    try:
        # --- Phase 1: 380/380 SOTA 61B Teacher WAVs ---
        if not sota_done:
            out_dir = work_root / "teacher_61b"
            out_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.monotonic()
            lock = threading.Lock()
            stats = {
                "completed": 0,
                "clean": 0,
                "empties": 0,
                "runaways": 0,
                "errors": 0,
                "retried": 0,
                "sanitized_brackets": 0,
                "audio_s_total": 0.0,
            }
            manifest_by_id: dict[str, dict[str, Any]] = {}
            failed_ids: list[str] = []

            def _synth_one_sota(row: dict[str, Any]) -> None:
                pid = row["id"]
                ref_key = row["ref_key"]
                raw_text = row["text"]
                v_obj = voices_cache[ref_key]
                last_err: str | None = None
                sanitized = False
                for attempt in range(3):
                    t_r = time.monotonic()
                    use_text = _sanitize_unknown_brackets(raw_text) if sanitized else raw_text
                    if attempt > 0:
                        with lock:
                            stats["retried"] += 1
                    try:
                        stream = engine.speak(
                            use_text,
                            voices=[v_obj],
                            instructions=None,
                            pauses=True,
                            language="en",
                            reference_cfg=1.35,
                        )
                        pcm_parts: list[np.ndarray] = []
                        finish_reason = "unknown"
                        for ev in stream:
                            if isinstance(ev, Audio):
                                pcm_parts.append(ev.pcm.detach().cpu().float().numpy().reshape(-1))
                            elif isinstance(ev, Done):
                                finish_reason = str(ev.finish_reason)
                        audio = np.concatenate(pcm_parts) if pcm_parts else np.zeros(0, dtype=np.float32)
                        dur_s = round(audio.size / 44100.0, 4)
                        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
                        empty = bool(audio.size == 0 or peak < 0.001)
                        if empty and attempt < 2:
                            last_err = f"empty(dur={dur_s},peak={peak:.6f})"
                            continue
                        runaway = check_runaway(row["plain_text"], dur_s)
                        sf.write(out_dir / f"{pid}.wav", np.clip(audio, -1.0, 1.0), 44100, subtype="PCM_16")
                        meta = {
                            "id": pid,
                            "suite": row["suite"],
                            "category": row["category"],
                            "ref_key": ref_key,
                            "audio": f"{pid}.wav",
                            "sample_rate": 44100,
                            "duration_s": dur_s,
                            "peak": round(peak, 5),
                            "finish_reason": finish_reason,
                            "empty": empty,
                            "runaway": runaway,
                            "sanitized_brackets": sanitized,
                            "attempts": attempt + 1,
                            "gen_s": round(time.monotonic() - t_r, 3),
                            "error": None,
                        }
                        with lock:
                            manifest_by_id[pid] = meta
                            stats["completed"] += 1
                            stats["audio_s_total"] += dur_s
                            if empty:
                                stats["empties"] += 1
                            elif runaway:
                                stats["runaways"] += 1
                            else:
                                stats["clean"] += 1
                            if sanitized:
                                stats["sanitized_brackets"] += 1
                            c = stats["completed"]
                            if c % 50 == 0 or c == len(prompts):
                                el = max(1e-6, time.monotonic() - t0)
                                rate_h = (stats["audio_s_total"] / 3600.0) / (el / 3600.0)
                                print(
                                    f"[sota_61b] {c}/{len(prompts)} clean={stats['clean']} "
                                    f"run={stats['runaways']} emp={stats['empties']} err={stats['errors']} "
                                    f"h/GPU-h={rate_h:.2f} elapsed={container_elapsed_s():.1f}s "
                                    f"rem={remaining_wall_s():.1f}s",
                                    flush=True,
                                )
                        return
                    except Exception as exc:
                        last_err = f"{type(exc).__name__}:{exc}"
                        print(f"[sota_61b] ERR {pid} attempt {attempt+1}: {last_err}", flush=True)
                        if "[" in raw_text and "]" in raw_text:
                            sanitized = True
                with lock:
                    stats["errors"] += 1
                    failed_ids.append(pid)
                    manifest_by_id[pid] = {
                        "id": pid,
                        "suite": row["suite"],
                        "category": row["category"],
                        "ref_key": ref_key,
                        "audio": None,
                        "empty": True,
                        "runaway": False,
                        "sanitized_brackets": sanitized,
                        "error": last_err,
                    }

            with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
                list(pool.map(_synth_one_sota, prompts))

            (out_dir / "manifest_by_id.json").write_text(
                json.dumps(dict(sorted(manifest_by_id.items())), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            el_phase = time.monotonic() - t0
            tar_p = tars_root / "sota_teacher_61b.tar"
            tar_b = _tar_dir(out_dir, tar_p)

            wav_nonempty = sum(1 for v in manifest_by_id.values() if v.get("audio") and not v.get("empty"))
            done_payload = {
                "expected": len(prompts),
                "completed": stats["completed"],
                "nonempty_wavs": wav_nonempty,
                "clean": stats["clean"],
                "empties": stats["empties"],
                "runaways": stats["runaways"],
                "errors": stats["errors"],
                "retried": stats["retried"],
                "sanitized_brackets": stats["sanitized_brackets"],
                "failed_ids": failed_ids,
                "audio_s_total": round(stats["audio_s_total"], 2),
                "synth_elapsed_s": round(el_phase, 1),
                "synth_h_per_gpu_h": round((stats["audio_s_total"] / 3600.0) / max(1e-6, el_phase / 3600.0), 2),
                "total_elapsed_s": round(container_elapsed_s(), 1),
                "remaining_wall_s": round(remaining_wall_s(), 1),
                "tar_bytes": tar_b,
                "instructions_mode": "none_neutral_apples_to_apples",
                "reference_cfg": 1.35,
                "pauses": True,
                "precision": "q8",
            }
            sota_completed_all = (
                wav_nonempty == len(prompts) and stats["errors"] == 0 and not failed_ids
            )
            if sota_completed_all:
                _upload_file(tar_p, "sota_teacher/sota_teacher_61b.tar", "upload sota_teacher_61b.tar")
                done_p = tars_root / "sota_teacher_61b.done.json"
                done_p.write_text(json.dumps(done_payload, indent=2) + "\n", encoding="utf-8")
                _upload_file(done_p, "sota_teacher/sota_teacher_61b.done.json", "mark sota_teacher_61b done")
                print(
                    f"[hf-sota-teacher] COMMITTED sota_teacher_61b ({tar_b/(1024*1024):.1f} MB) "
                    f"nonempty={wav_nonempty}/{len(prompts)} total={container_elapsed_s():.1f}s "
                    f"remaining={remaining_wall_s():.1f}s",
                    flush=True,
                )
            else:
                print(
                    f"[hf-sota-teacher] NOT marking complete: nonempty={wav_nonempty}/{len(prompts)} "
                    f"errors={stats['errors']} failed_ids={len(failed_ids)}",
                    flush=True,
                )
            shutil.rmtree(out_dir, ignore_errors=True)
            tar_p.unlink(missing_ok=True)

        # --- Phase 2 (optional): 40 matched-text 61B minimal pairs for v1.1 ---
        rem_before_mp = remaining_wall_s()
        if args.skip_minimal_pairs:
            print("[hf-sota-teacher] minimal_pairs_v11 skipped by flag", flush=True)
        elif mp_done:
            print("[hf-sota-teacher] minimal_pairs_v11 already complete", flush=True)
        elif not sota_completed_all:
            print("[hf-sota-teacher] minimal_pairs_v11 SKIPPED because sota_teacher_61b < 380/380 nonempty", flush=True)
        elif rem_before_mp < MIN_REMAINING_FOR_MINIMAL_PAIRS_S:
            print(
                f"[hf-sota-teacher] minimal_pairs_v11 SKIPPED: only {rem_before_mp:.1f}s remain "
                f"(< {MIN_REMAINING_FOR_MINIMAL_PAIRS_S:.0f}s gate)",
                flush=True,
            )
        else:
            print(
                f"[hf-sota-teacher] starting minimal_pairs_v11 (40 pairs / 80 clips, "
                f"remaining={rem_before_mp:.1f}s >= {MIN_REMAINING_FOR_MINIMAL_PAIRS_S:.0f}s)",
                flush=True,
            )
            capture_codes.set()
            mp_specs = build_minimal_pairs_specs()
            mp_dir = work_root / "minimal_pairs_v11"
            mp_dir.mkdir(parents=True, exist_ok=True)
            t_mp = time.monotonic()
            mp_lock = threading.Lock()
            mp_stats = {"completed": 0, "clean": 0, "empties": 0, "errors": 0, "codes": 0, "audio_s_total": 0.0}
            mp_by_id: dict[str, dict[str, Any]] = {}
            stop_mp = threading.Event()

            def _synth_one_mp(row: dict[str, Any]) -> None:
                if stop_mp.is_set():
                    return
                if remaining_wall_s() < UPLOAD_SAFETY_MARGIN_S:
                    stop_mp.set()
                    return
                pid = row["id"]
                t_r = time.monotonic()
                rid: str | None = None
                try:
                    v_obj = voices_cache[row["voice"]]
                    stream = engine.speak(
                        row["teacher_text"],
                        voices=[v_obj],
                        instructions=row["instructions"],
                        pauses=True,
                        language="en",
                        reference_cfg=1.35,
                        instruction_cfg=row["instruction_cfg"],
                        tag_cfg=row["tag_cfg"],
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
                    sf.write(mp_dir / f"{pid}.flac", np.clip(audio, -1.0, 1.0), 44100, subtype="PCM_16")
                    has_codes = False
                    if code_parts:
                        codes = np.concatenate(code_parts, axis=0)
                        if codes.ndim == 2 and codes.shape[1] == 10 and codes.dtype == np.int16:
                            np.save(mp_dir / f"{pid}.codes.npy", codes, allow_pickle=False)
                            has_codes = True
                    meta = {
                        **row,
                        "audio": f"{pid}.flac",
                        "codes": f"{pid}.codes.npy" if has_codes else None,
                        "sample_rate": 44100,
                        "duration_s": dur_s,
                        "peak": round(peak, 5),
                        "finish_reason": finish_reason,
                        "empty": empty,
                        "gen_s": round(time.monotonic() - t_r, 3),
                        "error": None,
                    }
                    with mp_lock:
                        mp_by_id[pid] = meta
                        mp_stats["completed"] += 1
                        mp_stats["audio_s_total"] += dur_s
                        if empty:
                            mp_stats["empties"] += 1
                        else:
                            mp_stats["clean"] += 1
                        if has_codes:
                            mp_stats["codes"] += 1
                except Exception as exc:
                    if rid is not None:
                        with codes_lock:
                            codes_by_req.pop(rid, None)
                    print(f"[mp_v11] ERR {pid}: {type(exc).__name__}: {exc}", flush=True)
                    with mp_lock:
                        mp_stats["errors"] += 1
                        mp_by_id[pid] = {**row, "audio": None, "codes": None, "empty": True, "error": f"{type(exc).__name__}:{exc}"}

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, args.max_workers)) as pool:
                list(pool.map(_synth_one_mp, mp_specs))
            capture_codes.clear()

            (mp_dir / "manifest_by_id.json").write_text(
                json.dumps(dict(sorted(mp_by_id.items())), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            tar_p = tars_root / "minimal_pairs_v11.tar"
            tar_b = _tar_dir(mp_dir, tar_p)
            mp_done_payload = {
                "pairs_expected": 40,
                "clips_expected": 80,
                **mp_stats,
                "audio_s_total": round(mp_stats["audio_s_total"], 2),
                "synth_elapsed_s": round(time.monotonic() - t_mp, 1),
                "stopped_early_cap": stop_mp.is_set(),
                "total_elapsed_s": round(container_elapsed_s(), 1),
                "remaining_wall_s": round(remaining_wall_s(), 1),
                "tar_bytes": tar_b,
            }
            mp_complete = (
                mp_stats["completed"] == 80
                and mp_stats["codes"] == 80
                and mp_stats["errors"] == 0
                and not stop_mp.is_set()
            )
            if mp_complete:
                _upload_file(tar_p, "sota_teacher/minimal_pairs_v11.tar", "upload minimal_pairs_v11.tar")
                done_p = tars_root / "minimal_pairs_v11.done.json"
                done_p.write_text(json.dumps(mp_done_payload, indent=2) + "\n", encoding="utf-8")
                _upload_file(done_p, "sota_teacher/minimal_pairs_v11.done.json", "mark minimal_pairs_v11 done")
                print(
                    f"[hf-sota-teacher] COMMITTED minimal_pairs_v11 ({tar_b/(1024*1024):.1f} MB) "
                    f"clean={mp_stats['clean']}/80 codes={mp_stats['codes']}/80 total={container_elapsed_s():.1f}s",
                    flush=True,
                )
            else:
                print(
                    f"[hf-sota-teacher] NOT marking minimal_pairs_v11 complete: "
                    f"completed={mp_stats['completed']}/80 errors={mp_stats['errors']} stopped={stop_mp.is_set()}",
                    flush=True,
                )
            shutil.rmtree(mp_dir, ignore_errors=True)
            tar_p.unlink(missing_ok=True)
    finally:
        try:
            engine.close()
        except Exception:
            pass

    el = container_elapsed_s()
    print(f"[hf-sota-teacher] ALL DONE in {el:.1f}s (est H200 ${(el/3600.0)*H200_HOURLY_USD:.2f})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-wall-seconds", type=float, default=900.0)
    p.add_argument("--max-workers", type=int, default=24)
    p.add_argument("--max-streams", type=int, default=32)
    p.add_argument("--skip-minimal-pairs", action="store_true")
    args = p.parse_args()
    if args.max_wall_seconds > 900.0:
        raise ValueError(f"Hard cap enforced: --max-wall-seconds must be <= 900 (got {args.max_wall_seconds})")
    run_live(args)


if __name__ == "__main__":
    main()
