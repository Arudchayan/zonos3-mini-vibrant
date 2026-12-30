"""Pack, launch, monitor, and verify the HF Jobs H200 SOTA 61B Teacher job.

Strict safety guarantees:
  - Never prints or writes `HF_TOKEN`.
  - Verifies `${ZONOS3_STAGING_REPO}` is PRIVATE before uploading any reference WAV.
  - Enforces hard platform `timeout=900` AND script `--max-wall-seconds 900` (`$1.25` cap at H200 `$5/hr`).
  - `attempts=1` (no silent retry spending coupon).

Usage:
    uv run python distill/launch_hf_v15_sota_teacher.py --dry-run
    uv run python distill/launch_hf_v15_sota_teacher.py
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import soundfile as sf
from huggingface_hub import HfApi, Volume, get_token, hf_hub_download

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT_DIR / "data" / "voice_lab" / "eval_v1_runs" / "sota_public" / "manifest.json"
EVAL_V1_REFS_DIR = ROOT_DIR / "data" / "voice_lab" / "eval_v1_refs"
TEACHER_OUT_DIR = ROOT_DIR / "data" / "voice_lab" / "eval_v1_runs" / "sota_public" / "teacher_61b"
SUMMARY_OUT_PATH = ROOT_DIR / "benchmarks" / "results" / "wave35_hf_teacher_summary.json"
REMOTE_SCRIPT_PATH = "scripts/hf_v15_sota_teacher.py"
LOCAL_SCRIPT_PATH = ROOT_DIR / "distill" / "hf_v15_sota_teacher.py"

STAGING_REPO = os.environ.get("ZONOS3_STAGING_REPO", "")
REMOTE_INPUTS_TAR = "sota_teacher/sota_inputs.tar"
REMOTE_TEACHER_TAR = "sota_teacher/sota_teacher_61b.tar"
REMOTE_TEACHER_DONE = "sota_teacher/sota_teacher_61b.done.json"
REMOTE_MP_TAR = "sota_teacher/minimal_pairs_v11.tar"
REMOTE_MP_DONE = "sota_teacher/minimal_pairs_v11.done.json"

H200_HOURLY_USD = 5.00
HARD_WALL_CAP_S = 900
EXPECTED_EM_COUNT = 180
EXPECTED_SEED_COUNT = 200
EXPECTED_TOTAL_COUNT = 380

TERMINAL_STAGES = {"COMPLETED", "ERROR", "CANCELED", "CANCELLED", "EXPIRED", "TIMEOUT", "FAILED"}


def _load_seed_ref_transcripts() -> dict[str, str]:
    meta_p = hf_hub_download("zhaochenyang20/seed-tts-eval", "en/meta.lst", repo_type="dataset")
    out: dict[str, str] = {}
    for line in pathlib.Path(meta_p).read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("|")
        if len(parts) >= 4:
            out[parts[0]] = parts[1].strip()
    return out


def build_sota_inputs_tar(out_tar: pathlib.Path) -> dict[str, Any]:
    """Pack exact 380 prompts + 200 Seed-TTS refs + 4 VoiceAI stock refs into `out_tar`."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    entries = manifest["entries"]

    em_rows = [e for e in entries if e["suite"] == "emergent_tts" and e["engine"] == "stock"]
    seed_rows = [e for e in entries if e["suite"] == "seed_tts_en" and e["engine"] == "stock"]
    if len(em_rows) != EXPECTED_EM_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_EM_COUNT} emergent_tts stock rows, got {len(em_rows)}")
    if len(seed_rows) != EXPECTED_SEED_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_SEED_COUNT} seed_tts_en stock rows, got {len(seed_rows)}")

    v1_transcripts = json.loads((EVAL_V1_REFS_DIR / "transcripts.json").read_text(encoding="utf-8"))
    seed_transcripts = _load_seed_ref_transcripts()

    prompts: list[dict[str, Any]] = []
    refs_manifest: dict[str, dict[str, Any]] = {}
    ref_files_to_add: list[tuple[pathlib.Path, str]] = []

    # 4 VoiceAI stock speaker refs
    em_voices = sorted({e["voice"] for e in em_rows})
    for voice in em_voices:
        wav_p = EVAL_V1_REFS_DIR / f"{voice}.wav"
        if not wav_p.is_file():
            raise FileNotFoundError(f"Missing VoiceAI stock ref WAV: {wav_p}")
        tar_rel = f"refs/voiceai/{voice}.wav"
        refs_manifest[voice] = {
            "ref_key": voice,
            "kind": "voiceai_stock",
            "tar_path": tar_rel,
            "transcript": v1_transcripts[voice]["text"],
        }
        ref_files_to_add.append((wav_p, tar_rel))

    for e in em_rows:
        prompts.append({
            "id": e["id"],
            "suite": e["suite"],
            "category": e["category"],
            "ref_key": e["voice"],
            "voice": e["voice"],
            "text": e["text"],
            "plain_text": e["plain_text"],
            "seed": e.get("seed"),
        })

    # 200 Seed-TTS-eval EN refs
    for e in seed_rows:
        ak = e["anchor_key"]
        wav_p = ROOT_DIR / e["ref_wav"]
        if not wav_p.is_file():
            raise FileNotFoundError(f"Missing Seed-TTS ref WAV: {wav_p}")
        if ak not in seed_transcripts:
            raise KeyError(f"Missing Seed-TTS ref transcript for {ak}")
        if ak not in refs_manifest:
            tar_rel = f"refs/seed_en/{ak}.wav"
            refs_manifest[ak] = {
                "ref_key": ak,
                "kind": "seed_tts_en",
                "tar_path": tar_rel,
                "transcript": seed_transcripts[ak],
            }
            ref_files_to_add.append((wav_p, tar_rel))
        prompts.append({
            "id": e["id"],
            "suite": e["suite"],
            "category": e["category"],
            "ref_key": ak,
            "voice": None,
            "text": e["text"],
            "plain_text": e["plain_text"],
            "seed": e.get("seed"),
        })

    if len(prompts) != EXPECTED_TOTAL_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_TOTAL_COUNT} total prompts, got {len(prompts)}")

    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        p_json = tmp / "prompts.json"
        r_json = tmp / "refs_manifest.json"
        p_json.write_text(json.dumps(prompts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        r_json.write_text(json.dumps(refs_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        with tarfile.open(out_tar, "w") as tf:
            tf.add(p_json, arcname="prompts.json")
            tf.add(r_json, arcname="refs_manifest.json")
            for src, arc in ref_files_to_add:
                tf.add(src, arcname=arc)

    stats = {
        "prompts_total": len(prompts),
        "emergent_tts_prompts": len(em_rows),
        "seed_tts_en_prompts": len(seed_rows),
        "voiceai_refs": len(em_voices),
        "seed_refs": len(refs_manifest) - len(em_voices),
        "total_refs": len(refs_manifest),
        "tar_bytes": out_tar.stat().st_size,
        "expected_ids": [p["id"] for p in prompts],
    }
    return stats


def _assert_private_staging(api: HfApi) -> None:
    info = api.dataset_info(STAGING_REPO)
    if not info.private:
        raise RuntimeError(f"SAFETY STOP: {STAGING_REPO} is NOT private! Refusing to upload reference WAVs.")


def verify_teacher_dir(out_dir: pathlib.Path, expected_ids: list[str]) -> dict[str, Any]:
    missing: list[str] = []
    empty_or_bad: dict[str, str] = {}
    dur_by_suite: dict[str, float] = {"emergent_tts": 0.0, "seed_tts_en": 0.0}
    count_by_suite: dict[str, int] = {"emergent_tts": 0, "seed_tts_en": 0}
    for pid in expected_ids:
        wp = out_dir / f"{pid}.wav"
        suite = "emergent_tts" if pid.startswith("em_") else "seed_tts_en"
        if not wp.is_file():
            missing.append(pid)
            continue
        if wp.stat().st_size < 1000:
            empty_or_bad[pid] = f"tiny_file({wp.stat().st_size}B)"
            continue
        try:
            data, sr = sf.read(str(wp), dtype="float32", always_2d=False)
            if data.ndim == 2:
                data = data.mean(axis=1)
            dur = data.size / float(sr) if sr > 0 else 0.0
            peak = float(np.max(np.abs(data))) if data.size else 0.0
            if dur < 0.1 or peak < 0.001:
                empty_or_bad[pid] = f"silent_or_short(dur={dur:.3f}s,peak={peak:.6f})"
                continue
            dur_by_suite[suite] += dur
            count_by_suite[suite] += 1
        except Exception as exc:
            empty_or_bad[pid] = f"read_err({type(exc).__name__}:{exc})"
    return {
        "expected": len(expected_ids),
        "verified_nonempty": sum(count_by_suite.values()),
        "count_by_suite": count_by_suite,
        "duration_s_by_suite": {k: round(v, 2) for k, v in dur_by_suite.items()},
        "missing_count": len(missing),
        "missing_ids": missing[:20],
        "bad_count": len(empty_or_bad),
        "bad_by_id": dict(list(empty_or_bad.items())[:20]),
    }


def _download_and_extract(api: HfApi, token: str, expected_ids: list[str]) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
    remote_files = set(api.list_repo_files(repo_id=STAGING_REPO, repo_type="dataset"))
    if REMOTE_TEACHER_TAR not in remote_files or REMOTE_TEACHER_DONE not in remote_files:
        raise RuntimeError(f"Remote teacher artifacts incomplete in {STAGING_REPO}: found={sorted(f for f in remote_files if f.startswith('sota_teacher/'))}")

    done_local = pathlib.Path(hf_hub_download(repo_id=STAGING_REPO, filename=REMOTE_TEACHER_DONE, repo_type="dataset", token=token, force_download=True))
    teacher_done = json.loads(done_local.read_text(encoding="utf-8"))

    tar_local = pathlib.Path(hf_hub_download(repo_id=STAGING_REPO, filename=REMOTE_TEACHER_TAR, repo_type="dataset", token=token, force_download=True))
    TEACHER_OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_local, "r") as tf:
        tf.extractall(TEACHER_OUT_DIR)

    mp_done = None
    if REMOTE_MP_DONE in remote_files:
        mp_local = pathlib.Path(hf_hub_download(repo_id=STAGING_REPO, filename=REMOTE_MP_DONE, repo_type="dataset", token=token, force_download=True))
        mp_done = json.loads(mp_local.read_text(encoding="utf-8"))

    verify = verify_teacher_dir(TEACHER_OUT_DIR, expected_ids)
    return teacher_done, mp_done, verify


def _parse_dt(val: Any) -> datetime | None:
    if isinstance(val, datetime):
        return val if val.tzinfo else val.replace(tzinfo=timezone.utc)
    if isinstance(val, str) and val:
        return datetime.fromisoformat(val.replace("Z", "+00:00"))
    return None


def _write_summary(payload: dict[str, Any]) -> None:
    SUMMARY_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="Build inputs tar locally and validate without uploading/launching.")
    ap.add_argument("--max-wall-seconds", type=int, default=HARD_WALL_CAP_S)
    ap.add_argument("--skip-minimal-pairs", action="store_true")
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--job-id", default=None)
    ap.add_argument("--poll-seconds", type=int, default=20)
    args = ap.parse_args()

    if args.max_wall_seconds > HARD_WALL_CAP_S:
        raise ValueError(f"Hard cap enforced: --max-wall-seconds must be <= {HARD_WALL_CAP_S}")

    with tempfile.TemporaryDirectory() as td:
        inputs_tar = pathlib.Path(td) / "sota_inputs.tar"
        pack_stats = build_sota_inputs_tar(inputs_tar)
        expected_ids = pack_stats.pop("expected_ids")
        print(f"[pack] {json.dumps(pack_stats)}", flush=True)

        if args.dry_run:
            print("[dry-run] OK — zero uploads, zero spend.", flush=True)
            return

        token = get_token()
        if not token:
            raise RuntimeError("HF auth token not found (login or HF_TOKEN env required).")
        api = HfApi(token=token)
        _assert_private_staging(api)
        print(f"[staging] verified private=True repo={STAGING_REPO}", flush=True)

        if args.download_only:
            teacher_done, mp_done, verify = _download_and_extract(api, token, expected_ids)
            summary = {
                "schema": "voiceai.wave35_hf_teacher_summary/1",
                "job_id": args.job_id,
                "staging_repo": STAGING_REPO,
                "staging_private": True,
                "local_dir": str(TEACHER_OUT_DIR.relative_to(ROOT_DIR)).replace("\\", "/"),
                "pack_stats": pack_stats,
                "teacher_done": teacher_done,
                "minimal_pairs_v11": mp_done,
                "verification": verify,
            }
            _write_summary(summary)
            print(f"[download-only] verified {verify['verified_nonempty']}/{verify['expected']}", flush=True)
            return

        # Upload inputs tar + script to private staging repo
        print(f"[upload] {REMOTE_INPUTS_TAR} ({pack_stats['tar_bytes']/(1024*1024):.2f} MB)...", flush=True)
        api.upload_file(
            path_or_fileobj=str(inputs_tar),
            path_in_repo=REMOTE_INPUTS_TAR,
            repo_id=STAGING_REPO,
            repo_type="dataset",
            commit_message="wave35: upload sota_inputs.tar (380 prompts + 204 refs)",
        )
        print(f"[upload] {REMOTE_SCRIPT_PATH}...", flush=True)
        api.upload_file(
            path_or_fileobj=str(LOCAL_SCRIPT_PATH),
            path_in_repo=REMOTE_SCRIPT_PATH,
            repo_id=STAGING_REPO,
            repo_type="dataset",
            commit_message="wave35: upload hf_v15_sota_teacher.py",
        )

    # Launch HF Jobs H200
    skip_flag = " --skip-minimal-pairs" if args.skip_minimal_pairs else ""
    bash_cmd = (
        "export JOB_START_EPOCH=$(date +%s) && "
        "apt-get update -qq && "
        "apt-get install -y -qq git ffmpeg libsndfile1 curl && "
        "pip install -q uv && "
        "uv pip install --system --torch-backend cu128 torch==2.11.0 && "
        "uv pip install --system soundfile numpy 'huggingface_hub>=0.28' hf-transfer "
        "'zonos3[server] @ git+https://github.com/Zyphra/ZONOS3-Small' && "
        f"python -u /staging/{REMOTE_SCRIPT_PATH} "
        f"--max-wall-seconds {args.max_wall_seconds} --max-workers 24 --max-streams 32{skip_flag}"
    )

    job = api.run_job(
        image="python:3.12-slim",
        command=["bash", "-lc", bash_cmd],
        env={"HF_HUB_ENABLE_HF_TRANSFER": "1"},
        secrets={"HF_TOKEN": token},
        flavor="h200",
        timeout=args.max_wall_seconds,
        attempts=1,
        name="zonos3-v15-sota-teacher-h200",
        volumes=[Volume(type="dataset", source=STAGING_REPO, mount_path="/staging", read_only=True)],
    )
    job_id = job.id
    print(f"[job] LAUNCHED id={job_id} flavor=h200 timeout={args.max_wall_seconds}s attempts=1", flush=True)

    # Save launch stub immediately
    _write_summary({
        "schema": "voiceai.wave35_hf_teacher_summary/1",
        "job_id": job_id,
        "status": "LAUNCHED",
        "max_wall_seconds": args.max_wall_seconds,
        "h200_hourly_usd": H200_HOURLY_USD,
        "staging_repo": STAGING_REPO,
        "staging_private": True,
        "pack_stats": pack_stats,
    })

    if args.no_wait:
        return

    # Poll until terminal stage, printing new milestone log lines
    seen_log_lines = 0
    t_poll_start = time.monotonic()
    last_stage = ""
    while True:
        info = api.inspect_job(job_id=job_id)
        stage = str(info.status.stage)
        msg = info.status.message
        if stage != last_stage:
            print(f"[job] {job_id} stage={stage} msg={msg} poll_el={time.monotonic()-t_poll_start:.0f}s", flush=True)
            last_stage = stage
        try:
            logs = list(api.fetch_job_logs(job_id=job_id))
            if len(logs) > seen_log_lines:
                for line in logs[seen_log_lines:]:
                    s = line.strip()
                    if any(tag in s for tag in ("[hf-sota-teacher]", "[sota_61b]", "[mp_v11]", "[ref-reg]", "[upload]", "ERR ", "Error", "Traceback")):
                        print(f"  | {s[:220]}", flush=True)
                seen_log_lines = len(logs)
        except Exception:
            pass
        if stage.upper() in TERMINAL_STAGES:
            break
        time.sleep(args.poll_seconds)

    started_dt = _parse_dt(getattr(info, "started_at", None))
    finished_dt = _parse_dt(getattr(info, "finished_at", None))
    running_s = (finished_dt - started_dt).total_seconds() if (started_dt and finished_dt) else None
    est_usd = round((running_s / 3600.0) * H200_HOURLY_USD, 4) if running_s is not None else None
    print(f"[job] TERMINAL stage={stage} running_s={running_s} est_coupon_usd={est_usd}", flush=True)

    teacher_done = None
    mp_done = None
    verify = None
    download_error = None
    try:
        teacher_done, mp_done, verify = _download_and_extract(api, token, expected_ids)
        print(f"[verify] {verify['verified_nonempty']}/{verify['expected']} missing={verify['missing_count']} bad={verify['bad_count']}", flush=True)
    except Exception as exc:
        download_error = f"{type(exc).__name__}: {exc}"
        print(f"[download] ERR {download_error}", flush=True)

    summary = {
        "schema": "voiceai.wave35_hf_teacher_summary/1",
        "job_id": job_id,
        "status": stage,
        "status_message": msg,
        "flavor": "h200",
        "max_wall_seconds": args.max_wall_seconds,
        "h200_hourly_usd": H200_HOURLY_USD,
        "started_at": started_dt.isoformat() if started_dt else None,
        "finished_at": finished_dt.isoformat() if finished_dt else None,
        "elapsed_seconds": round(running_s, 1) if running_s is not None else None,
        "est_coupon_usd": est_usd,
        "staging_repo": STAGING_REPO,
        "staging_private": True,
        "remote_artifacts": {
            "inputs_tar": REMOTE_INPUTS_TAR,
            "teacher_tar": REMOTE_TEACHER_TAR,
            "teacher_done": REMOTE_TEACHER_DONE,
            "minimal_pairs_tar": REMOTE_MP_TAR if mp_done else None,
            "minimal_pairs_done": REMOTE_MP_DONE if mp_done else None,
        },
        "local_dir": str(TEACHER_OUT_DIR.relative_to(ROOT_DIR)).replace("\\", "/"),
        "pack_stats": pack_stats,
        "teacher_done": teacher_done,
        "minimal_pairs_v11": mp_done,
        "verification": verify,
        "download_error": download_error,
    }
    _write_summary(summary)
    print(f"[summary] wrote {SUMMARY_OUT_PATH}", flush=True)

    if stage.upper() != "COMPLETED" or download_error or not verify or verify["verified_nonempty"] != EXPECTED_TOTAL_COUNT:
        sys.exit(1)


if __name__ == "__main__":
    main()
