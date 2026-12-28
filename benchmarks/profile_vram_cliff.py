"""Offline 1-shot Vulkan VRAM cliff diagnostic using GGML_VK_MEMORY_LOGGER=1.

Runs `sweep36` against production `zonos3-lean` (strictly read-only, offline loopback HTTP,
zero speakers/mic) in two short modes:
  1. `baseline`: `GGML_VK_MEMORY_LOGGER=1`
  2. `no_host_visible`: `GGML_VK_MEMORY_LOGGER=1` + `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`

Captures per-clip WDDM `dedicated_mib` / `shared_mib` + the server's Vulkan memory logger
output around every clip, pinpointing the exact allocation that causes the `+374.8 MiB` cliff.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time
from typing import Any

import numpy as np

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT_DIR / "benchmarks"
RESULTS_DIR = BENCH_DIR / "results"
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from bench_eval_v1 import SWEEP36_IDS, Zonos3LeanAdapter  # noqa: E402
from eval_v1_spec import EVAL_MANIFEST, load_eval_v1  # noqa: E402
from utils import query_wddm_gpu_mem  # noqa: E402
from voiceai.config import DEFAULT_BENCH_MODELS  # noqa: E402

BACKBONE = DEFAULT_BENCH_MODELS / "zonos3-mini" / "distill" / "v15-q4_0-exp-q8_0-mix.gguf"
STEER = DEFAULT_BENCH_MODELS / "zonos3-mini" / "distill" / "steer_v15.gguf"
CAL = RESULTS_DIR / "steer_v15_wave3_cal.json"


def _run_mode(mode_name: str, rows: list[dict[str, Any]], extra_env: dict[str, str]) -> dict[str, Any]:
    saved = {k: os.environ.get(k) for k in extra_env}
    os.environ.update(extra_env)

    adapter = Zonos3LeanAdapter(
        gpu_decoder=True,
        compressor="relaxed",
        temperature=0.25,
        expressive_temperature=None,
        silence_prefill_frames=3,
        use_steer=True,
        steer_gguf=STEER,
        steer_mode="tag_v15",
        steer_dose_scale=1.0,
        steer_calibration=CAL,
        backbone_gguf=BACKBONE,
        text_mode="inline",
        seed_offset=1000,
    )

    per_clip = []
    full_log = ""
    try:
        adapter.start()
        assert adapter.pid is not None
        w0 = query_wddm_gpu_mem([adapter.pid]) or {}
        print(f"\n[vram-diag:{mode_name}] after warmup: ded={w0.get('dedicated_mib')} shr={w0.get('shared_mib')}", flush=True)

        prev_log_len = 0
        if adapter._log_file is not None:
            adapter._log_file.seek(0)
            prev_log_len = len(adapter._log_file.read())

        for idx, row in enumerate(rows, 1):
            res = adapter.synthesize(row)
            w = query_wddm_gpu_mem([adapter.pid]) or {}
            delta_lines = []
            if adapter._log_file is not None:
                adapter._log_file.seek(prev_log_len)
                raw = adapter._log_file.read()
                prev_log_len += len(raw)
                txt = raw.decode("utf-8", "replace")
                delta_lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            ded = w.get("dedicated_mib")
            shr = w.get("shared_mib")
            per_clip.append({
                "idx": idx,
                "id": row["id"],
                "audio_s": round(res.audio.size / max(1, res.sample_rate), 3),
                "ttfa_ms": res.ttfa_raw_ms,
                "gen_ms": res.gen_ms,
                "rss_mib": res.rss_mib,
                "ded_mib": ded,
                "shr_mib": shr,
                "n_log_lines": len(delta_lines),
                "log_lines": delta_lines[:40],
            })
            if idx <= 12 or idx == len(rows) or len(delta_lines) > 0:
                print(
                    f"  [{idx:02d}/{len(rows)}] {row['id']:12s} dur={res.audio.size/max(1,res.sample_rate):.2f}s "
                    f"ded={ded} shr={shr} ttfa={res.ttfa_raw_ms:.1f}ms logs={len(delta_lines)}",
                    flush=True,
                )
        if adapter._log_file is not None:
            adapter._log_file.seek(0)
            full_log = adapter._log_file.read().decode("utf-8", "replace")
    finally:
        adapter.close()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        time.sleep(1.0)

    deds = [c["ded_mib"] for c in per_clip if c["ded_mib"] is not None]
    shrs = [c["shr_mib"] for c in per_clip if c["shr_mib"] is not None]
    return {
        "mode": mode_name,
        "extra_env": extra_env,
        "peak_ded_mib": max(deds) if deds else None,
        "peak_shr_mib": max(shrs) if shrs else None,
        "end_ded_mib": deds[-1] if deds else None,
        "ttfa_p50_ms": round(float(np.median([c["ttfa_ms"] for c in per_clip])), 2),
        "rtf_p50": round(float(np.median([(c["gen_ms"] / 1000.0) / max(0.05, c["audio_s"]) for c in per_clip])), 4),
        "log_has_vk_lines": ("vk" in full_log.lower() or "alloc" in full_log.lower() or "memory" in full_log.lower()),
        "log_tail": full_log.splitlines()[-60:],
        "per_clip": per_clip,
    }


def main() -> None:
    manifest = load_eval_v1()
    by_id = {str(r["id"]): r for r in manifest}
    rows = [by_id[i] for i in SWEEP36_IDS if i in by_id]
    print(f"[vram-diag] loaded {len(rows)} sweep36 rows", flush=True)

    r_base = _run_mode("baseline_logger", rows, {"GGML_VK_MEMORY_LOGGER": "1"})
    r_nohv = _run_mode(
        "no_host_visible",
        rows,
        {"GGML_VK_MEMORY_LOGGER": "1", "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM": "1"},
    )
    out = {
        "schema": "voiceai.vram_plateau_diag/1",
        "backbone": str(BACKBONE),
        "modes": {"baseline_logger": r_base, "no_host_visible": r_nohv},
    }
    out_p = RESULTS_DIR / "vram_plateau_diag.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n[vram-diag] DONE -> {out_p}")
    for k, v in out["modes"].items():
        print(f"  {k:18s}: peak_ded={v['peak_ded_mib']} MiB, peak_shr={v['peak_shr_mib']} MiB, end_ded={v['end_ded_mib']} MiB, ttfa_p50={v['ttfa_p50_ms']} ms, rtf_p50={v['rtf_p50']}")


if __name__ == "__main__":
    main()
