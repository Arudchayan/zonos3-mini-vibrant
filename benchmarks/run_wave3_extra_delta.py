"""Step 3.2b: Local Wave 3 delta synthesis for `real_human_20` (100 clips) + `EmergentTTS-Eval` (180 clips).

Reuses existing `stock` and `v15_mix` WAVs without re-synthesizing them or `Seed-TTS-eval EN`.
Synthesizes ONLY `v15_steer` (`--batch 1`, winning Step 3.1 config + `tag_steer_adapter`,
zero oracle category labels on `EmergentTTS-Eval`, zero `controls_cfg_scale`, zero `speaker_cfg_scale`).

Updates:
  - data/voice_lab/eval_v1_runs/v1_real_human_20/manifest.json (preserves stock, v1_s2a, v15_mix)
  - data/voice_lab/eval_v1_runs/sota_public/manifest.json (preserves stock, v15_mix, seed_tts_en)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np
import soundfile as sf

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT_DIR / "benchmarks"
RUNS_DIR = ROOT_DIR / "data" / "voice_lab" / "eval_v1_runs"
RH_MANIFEST_SRC = ROOT_DIR / "data" / "voice_lab" / "distill_runs" / "v1_eval" / "real_human_20" / "manifest.json"
RH_OUT_ROOT = RUNS_DIR / "v1_real_human_20"
SOTA_OUT_ROOT = RUNS_DIR / "sota_public"
RESULTS_DIR = BENCH_DIR / "results"
DISTILL_MODELS = pathlib.Path(r"E:\C-overflow\voiceai-bench\models\zonos3-mini\distill")

sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from bench_eval_v1 import Zonos3LeanAdapter, _load_steer_calibration  # noqa: E402
from eval_v1_metrics import MectVerifier  # noqa: E402
from tag_steer_adapter import apply_tag_steering  # noqa: E402
from utils import ResourceMonitor  # noqa: E402
from voiceai.tts.zonos_server import _observe_kv  # noqa: E402


def _emb_to_npy_b64(vec: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, np.asarray(vec, dtype=np.float32).reshape(-1), allow_pickle=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _synth_steered_request(
    adapter: Zonos3LeanAdapter,
    *,
    text: str,
    seed: int,
    max_tokens: int,
    speaker: str | None = None,
    speaker_id: str | None = None,
    speaker_embedding_b64: str | None = None,
    speaker_embedding_name: str = "unseen.npy",
    tags: list[str] | None = None,
    cal_data: dict[str, Any] | None = None,
    dose_scale: float = 1.0,
    temperature: float = 0.25,
    expressive_temperature: float | None = None,
) -> tuple[np.ndarray, int, float, bool, dict[str, float], str | None]:
    assert adapter._client is not None
    is_tagged = bool(tags) or ("[" in text and "]" in text)
    req_temp = expressive_temperature if (expressive_temperature is not None and is_tagged) else temperature
    payload: dict[str, Any] = {
        "text": text,
        "stream": True,
        "format": "pcm",
        "language": "en_us",
        "speaker_mode": "embedding",
        "stream_decode": "prefix",
        "stream_codebooks": 1,
        "stream_codebooks_scope": "first",
        "decode_context": False,
        "silence_prefill_frames": adapter.silence_prefill_frames,
        "temperature": float(req_temp),
        "seed": int(seed),
        "max_tokens": int(max_tokens),
    }
    if speaker_id is not None:
        payload["speaker_embedding_id"] = speaker_id
    elif speaker_embedding_b64 is not None:
        payload["speaker_embedding_base64"] = speaker_embedding_b64
        payload["speaker_embedding_name"] = speaker_embedding_name
    else:
        raise ValueError("Provide speaker_id or speaker_embedding_b64")
    if is_tagged and "[pause:" in text.lower():
        payload["text_normalization"] = False

    # Apply tag_v15 steering strictly WITHOUT controls_cfg_scale or speaker_cfg_scale (--batch 1)
    payload = apply_tag_steering(
        payload,
        speaker=speaker,
        calibration=cal_data,
        available_controls=adapter._control_ids,
        dose_scale=dose_scale,
    )
    payload.pop("controls_cfg_scale", None)
    payload.pop("speaker_cfg_scale", None)
    applied_controls = dict(payload.get("controls") or {})

    sr = 44100
    pending = bytearray()
    chunks: list[np.ndarray] = []
    t0 = time.perf_counter()
    err: str | None = None
    try:
        with adapter._client.stream("POST", "/v2/generate", json=payload) as resp:
            if resp.status_code != 200:
                err = f"HTTP {resp.status_code}: {resp.read().decode('utf-8', 'replace')[:200]}"
            else:
                hdr_sr = resp.headers.get("X-Sample-Rate")
                if hdr_sr and hdr_sr.isdigit():
                    sr = int(hdr_sr)
                for data in resp.iter_raw():
                    if not data:
                        continue
                    pending.extend(data)
                    aligned = (len(pending) // 4) * 4
                    if aligned <= 0:
                        continue
                    chunks.append(np.frombuffer(bytes(pending[:aligned]), dtype="<f4").copy())
                    del pending[:aligned]
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
    gen_ms = (time.perf_counter() - t0) * 1000.0
    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    if audio.size > 0 and adapter.compressor_mode != "bypass":
        from bench_eval_v1 import _build_compressor

        comp = _build_compressor(adapter.compressor_mode, sr)
        if comp is not None:
            p1 = comp.process(audio, flush=False)
            p2 = comp.process(np.empty(0, dtype=np.float32), flush=True)
            audio = np.concatenate([p1, p2]) if (p1.size or p2.size) else np.zeros(0, dtype=np.float32)
    audio_s = audio.size / sr if sr else 0.0
    hit_cap = (audio_s >= ((max_tokens - 9) / 15.0) - 0.15) if max_tokens > 12 else False
    return audio, sr, round(gen_ms, 2), bool(hit_cap), applied_controls, err


def _parse_kv_receipt(log_file: Any) -> dict[str, Any]:
    receipt: dict[str, Any] = {
        "enabled": False,
        "initial_rows": None,
        "limit": None,
        "max_frames": None,
        "effective_rows": None,
        "fallback_count": 0,
        "fallback_reason": None,
    }
    if log_file is None:
        return receipt
    try:
        log_file.seek(0)
        for raw in log_file.read().splitlines(keepends=True):
            _observe_kv(raw, receipt)
    except Exception:
        pass
    receipt["no_4608_fallback"] = bool(
        receipt["enabled"] and receipt["effective_rows"] == 768 and receipt["fallback_count"] == 0
    )
    return receipt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine-name", default="v15_steer")
    p.add_argument("--backbone-gguf", type=pathlib.Path, default=DISTILL_MODELS / "v15-q4_0-exp-q8_0-mix.gguf")
    p.add_argument("--steer-gguf", type=pathlib.Path, default=DISTILL_MODELS / "steer_v15.gguf")
    p.add_argument("--steer-calibration", type=pathlib.Path, default=RESULTS_DIR / "steer_v15_wave3_cal.json")
    p.add_argument("--dose-scale", type=float, default=None, help="Defaults to recommended_dose_scale in calibration JSON or 1.0.")
    p.add_argument("--temperature", type=float, default=0.25)
    p.add_argument("--expressive-temperature", type=float, default=None)
    p.add_argument("--use-cal-defaults", action="store_true", help="Read recommended_dose_scale/temperature/expressive_temperature from calibration JSON.")
    args = p.parse_args()

    eng = args.engine_name
    cal_raw = json.loads(args.steer_calibration.read_text(encoding="utf-8"))
    cal_data, cal_src = _load_steer_calibration(args.steer_calibration)
    dose_scale = float(args.dose_scale) if args.dose_scale is not None else float(cal_raw.get("recommended_dose_scale", 1.0))
    temp = float(cal_raw.get("recommended_temperature", args.temperature)) if args.use_cal_defaults else float(args.temperature)
    exp_temp = cal_raw.get("recommended_expressive_temperature", args.expressive_temperature) if args.use_cal_defaults else args.expressive_temperature
    if exp_temp is not None:
        exp_temp = float(exp_temp)

    # Load frozen real_human_20 prompt list from existing manifest (matches stock & v15_mix identically)
    rh_man_p = RH_OUT_ROOT / "manifest.json"
    rh_prev = json.loads(rh_man_p.read_text(encoding="utf-8"))
    rh_ref_entries = [e for e in rh_prev["entries"] if e["engine"] == "v15_mix"]
    if len(rh_ref_entries) != 100:
        rh_ref_entries = [e for e in rh_prev["entries"] if e["engine"] == "stock"]
    assert len(rh_ref_entries) == 100, f"Expected 100 rh20 reference entries, got {len(rh_ref_entries)}"

    # Load frozen EmergentTTS-Eval 180 prompts from existing sota_public manifest (zero oracle category labels passed!)
    sota_man_p = SOTA_OUT_ROOT / "manifest.json"
    sota_prev = json.loads(sota_man_p.read_text(encoding="utf-8"))
    em_ref_entries = [e for e in sota_prev["entries"] if e["engine"] == "v15_mix" and e["suite"] == "emergent_tts"]
    if len(em_ref_entries) != 180:
        em_ref_entries = [e for e in sota_prev["entries"] if e["engine"] == "stock" and e["suite"] == "emergent_tts"]
    assert len(em_ref_entries) == 180, f"Expected 180 EmergentTTS reference entries, got {len(em_ref_entries)}"

    # Compute MECT embeddings for 20 real human refs
    rh_src = json.loads(RH_MANIFEST_SRC.read_text(encoding="utf-8"))
    mect = MectVerifier()
    emb_b64 = {s["speaker_id"]: _emb_to_npy_b64(mect.embed_file(ROOT_DIR / s["wav"])) for s in rh_src["speakers"]}

    rh_out_dir = RH_OUT_ROOT / eng
    em_out_dir = SOTA_OUT_ROOT / eng
    rh_out_dir.mkdir(parents=True, exist_ok=True)
    em_out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[wave3-3.2b] Synthesizing {eng} (rh20=100, emergent_tts=180) | "
        f"dose_scale={dose_scale} temp={temp} exp_temp={exp_temp} cal={cal_src}",
        flush=True,
    )
    adapter = Zonos3LeanAdapter(
        gpu_decoder=True,
        compressor="relaxed",
        temperature=temp,
        expressive_temperature=exp_temp,
        silence_prefill_frames=3,
        use_steer=True,
        steer_gguf=args.steer_gguf,
        steer_mode="tag_v15",
        steer_dose_scale=dose_scale,
        steer_calibration=args.steer_calibration,
        backbone_gguf=args.backbone_gguf,
        text_mode="inline",
    )

    rh_new: list[dict[str, Any]] = []
    em_new: list[dict[str, Any]] = []
    monitor = ResourceMonitor(interval_s=0.15)
    t0 = time.monotonic()
    kv_receipt: dict[str, Any] = {}
    monitor_stats: dict[str, Any] = {}
    try:
        monitor.start()
        adapter.start()
        if adapter.pid:
            monitor.add_pid(adapter.pid)
        print(f"[wave3-3.2b] zonos3-lean ready (pid={adapter.pid}, controls={adapter.available_controls})", flush=True)

        # 1. real_human_20 (100 clips)
        slot_max_tokens = {"neutral": 180, "expressive_sigh": 220, "expressive_whisper": 220, "short_ack": 45, "long_form": 450}
        for i, ref in enumerate(rh_ref_entries, 1):
            sid = ref["speaker_id"]
            mt = slot_max_tokens.get(ref["slot"], 220)
            audio, sr, gen_ms, hit_cap, applied_ctrl, err = _synth_steered_request(
                adapter,
                text=ref["text"],
                seed=int(ref["seed"]),
                max_tokens=mt,
                speaker=None,  # unseen real human speakers -> global/default calibration
                speaker_embedding_b64=emb_b64[sid],
                speaker_embedding_name=f"{sid}.npy",
                tags=list(ref.get("tags") or []),
                cal_data=cal_data,
                dose_scale=dose_scale,
                temperature=temp,
                expressive_temperature=exp_temp,
            )
            wp = rh_out_dir / f"{ref['id']}.wav"
            audio_s = round(audio.size / sr, 3) if sr and audio.size else 0.0
            empty = bool(err or audio.size == 0 or float(np.max(np.abs(audio))) < 0.001)
            if not empty:
                sf.write(wp, np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16")
            rh_new.append({
                "engine": eng,
                "id": ref["id"],
                "speaker_id": sid,
                "ref_wav": ref["ref_wav"],
                "slot": ref["slot"],
                "bucket": ref["bucket"],
                "text": ref["text"],
                "plain_text": ref["plain_text"],
                "tags": list(ref.get("tags") or []),
                "seed": int(ref["seed"]),
                "controls": applied_ctrl,
                "audio_path": str(wp.relative_to(ROOT_DIR)).replace("\\", "/") if not empty else "",
                "audio_s": audio_s,
                "hit_cap": hit_cap,
                "empty": empty,
                "error": err,
            })
            if i % 20 == 0:
                print(f"  [rh20/{eng}] {i}/100 done ({time.monotonic()-t0:.1f}s)", flush=True)

        # 2. EmergentTTS-Eval (180 clips; strictly text-only steering, ZERO oracle category labels)
        em_steered_count = 0
        for i, ref in enumerate(em_ref_entries, 1):
            sp_id = adapter._speakers[ref["voice"]]
            mt = max(60, min(750, int(24 + len(ref["text"]) * 2.5)))
            audio, sr, gen_ms, hit_cap, applied_ctrl, err = _synth_steered_request(
                adapter,
                text=ref["text"],
                seed=int(ref["seed"]),
                max_tokens=mt,
                speaker=ref["voice"],
                speaker_id=sp_id,
                tags=[],  # no oracle category/tag labels
                cal_data=cal_data,
                dose_scale=dose_scale,
                temperature=temp,
                expressive_temperature=exp_temp,
            )
            if applied_ctrl:
                em_steered_count += 1
            wp = em_out_dir / f"{ref['id']}.wav"
            audio_s = round(audio.size / sr, 3) if sr and audio.size else 0.0
            empty = bool(err or audio.size == 0 or float(np.max(np.abs(audio))) < 0.001)
            if not empty:
                sf.write(wp, np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16")
            em_new.append({
                "id": ref["id"],
                "suite": "emergent_tts",
                "category": ref["category"],  # retained for reporting/aggregation only, never sent to TTS/steering
                "voice": ref["voice"],
                "text": ref["text"],
                "plain_text": ref["plain_text"],
                "seed": int(ref["seed"]),
                "controls": applied_ctrl,
                "engine": eng,
                "audio_path": str(wp.relative_to(ROOT_DIR)).replace("\\", "/") if not empty else "",
                "empty": empty,
                "hit_cap": hit_cap,
                "error": err,
                "audio_s": audio_s,
            })
            if i % 30 == 0:
                print(f"  [emergent_tts/{eng}] {i}/180 done (steered={em_steered_count}, {time.monotonic()-t0:.1f}s)", flush=True)

        kv_receipt = _parse_kv_receipt(adapter._log_file)
    finally:
        monitor_stats = monitor.stop()
        adapter.close()

    # Safely update manifests without losing existing engines/suites
    rh_kept = [e for e in rh_prev["entries"] if e.get("engine") != eng]
    rh_all = rh_kept + rh_new
    rh_man_p.write_text(
        json.dumps(
            {
                "schema": rh_prev.get("schema", "voiceai.real_human_20_synth/1"),
                "engines": sorted({e["engine"] for e in rh_all}),
                "entries": rh_all,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    sota_kept = [
        e for e in sota_prev["entries"] if not (e.get("engine") == eng and e.get("suite") == "emergent_tts")
    ]
    sota_all = sota_kept + em_new
    sota_man_p.write_text(
        json.dumps(
            {
                "schema": sota_prev.get("schema", "voiceai.sota_public/2"),
                "entries": sota_all,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    rh_emp = sum(1 for e in rh_new if e["empty"])
    em_emp = sum(1 for e in em_new if e["empty"])
    print(
        f"[wave3-3.2b] DONE in {time.monotonic()-t0:.1f}s | rh20 empty={rh_emp}/100 | "
        f"emergent_tts empty={em_emp}/180 (steered={em_steered_count}) | "
        f"vram_ded={monitor_stats.get('peak_dedicated_mib')} MiB spill={monitor_stats.get('shared_vram_spill')} | "
        f"kv_no_4608={kv_receipt.get('no_4608_fallback')}",
        flush=True,
    )
    print(f"[wave3-3.2b] Updated {rh_man_p} ({len(rh_all)} entries) and {sota_man_p} ({len(sota_all)} entries)", flush=True)


if __name__ == "__main__":
    main()
