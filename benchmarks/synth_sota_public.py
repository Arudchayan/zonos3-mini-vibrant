"""Synthesize public 2025/2026 SOTA TTS benchmark slices locally (`zonos3-lean`, $0).

Benchmarks (both verified live on Hugging Face):
  1. `bosonai/EmergentTTS-Eval` (Apache-2.0): deterministic stratified 180-clip slice
     (30/category across all 6 categories: Emotions, Paralinguistics, Questions,
     Complex Pronunciation, Foreign Words, Syntactic Complexity).
  2. `zhaochenyang20/seed-tts-eval` (`test-en`, CC-BY-4.0): deterministic 200-clip
     zero-shot voice-cloning slice using `speaker_embedding_base64` (192-d MECT).

Usage:
    uv run python benchmarks/synth_sota_public.py --engines stock v15_mix
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT_DIR / "benchmarks"
OUT_ROOT = ROOT_DIR / "data" / "voice_lab" / "eval_v1_runs" / "sota_public"
DISTILL_MODELS = pathlib.Path(r"E:\C-overflow\voiceai-bench\models\zonos3-mini\distill")

sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from bench_eval_v1 import Zonos3LeanAdapter  # noqa: E402
from eval_v1_metrics import MectVerifier  # noqa: E402
from score_v1_suite import _emb_to_npy_b64, _synth_custom_request  # noqa: E402

ENGINE_GGUFS: dict[str, pathlib.Path | None] = {
    "stock": None,
    "v1_s2a": DISTILL_MODELS / "v1_s2a-q4_0-exp-q8_0-mix.gguf",
    "v15_mix": DISTILL_MODELS / "v15-q4_0-exp-q8_0-mix.gguf",
}
VOICES = ["Savannah_en-American_F_1", "Imogen_en-British_F_1", "Cillian_en-Irish_M_1", "Rupert_en-British_M_1"]


def _load_emergent_180(seed: int = 20261227) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for shard in (
        "data/train-00000-of-00003.parquet",
        "data/train-00001-of-00003.parquet",
        "data/train-00002-of-00003.parquet",
    ):
        lp = hf_hub_download("bosonai/EmergentTTS-Eval", shard, repo_type="dataset")
        tbl = pq.read_table(lp, columns=["category", "text_to_synthesize"])
        for i in range(tbl.num_rows):
            cat = str(tbl["category"][i].as_py())
            txt = str(tbl["text_to_synthesize"][i].as_py() or "").strip()
            if txt:
                by_cat.setdefault(cat, []).append({"category": cat, "text": txt})
    rows: list[dict[str, Any]] = []
    idx = 0
    for cat in sorted(by_cat):
        pool = by_cat[cat]
        rng.shuffle(pool)
        for item in pool[:30]:
            rows.append({
                "id": f"em_{idx:03d}",
                "suite": "emergent_tts",
                "category": cat,
                "voice": VOICES[idx % len(VOICES)],
                "text": item["text"],
                "plain_text": item["text"],
                "seed": 20262000 + idx,
            })
            idx += 1
    print(f"[sota] EmergentTTS-Eval loaded {len(rows)} prompts across {len(by_cat)} categories", flush=True)
    return rows


def _load_seed_tts_en_200(seed: int = 20261227, limit: int = 200) -> list[dict[str, Any]]:
    meta_p = hf_hub_download("zhaochenyang20/seed-tts-eval", "en/meta.lst", repo_type="dataset")
    lines = [l.strip() for l in pathlib.Path(meta_p).read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(seed)
    rng.shuffle(lines)
    refs_dir = OUT_ROOT / "seed_refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for i, line in enumerate(lines[:limit]):
        parts = line.split("|")
        if len(parts) < 4:
            continue
        uid, _ref_txt, rel_wav, tgt_txt = parts[0], parts[1], parts[2], parts[3].strip()
        ref_rel = f"en/{rel_wav}"
        local_ref = hf_hub_download("zhaochenyang20/seed-tts-eval", ref_rel, repo_type="dataset")
        dst_ref = refs_dir / f"{uid}.wav"
        if not dst_ref.is_file():
            w, sr = sf.read(local_ref, dtype="float32", always_2d=False)
            if w.ndim == 2:
                w = w.mean(axis=1)
            sf.write(dst_ref, np.clip(w, -1.0, 1.0), int(sr), subtype="PCM_16")
        rows.append({
            "id": f"seed_{i:03d}_{uid}",
            "suite": "seed_tts_en",
            "category": "zero_shot",
            "ref_wav": str(dst_ref.relative_to(ROOT_DIR)).replace("\\", "/"),
            "anchor_key": uid,
            "text": tgt_txt,
            "plain_text": tgt_txt,
            "seed": 20263000 + i,
        })
    print(f"[sota] Seed-TTS-eval EN loaded {len(rows)} pairs", flush=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engines", nargs="+", default=["stock", "v15_mix"])
    p.add_argument("--gguf", type=pathlib.Path, default=None, help="Optional GGUF override when running a single engine name.")
    p.add_argument("--temperature", type=float, default=0.25)
    p.add_argument("--expressive-temperature", type=float, default=None)
    p.add_argument("--repetition-penalty", type=float, default=None)
    p.add_argument("--repetition-window", type=int, default=None)
    p.add_argument("--text-normalization", choices=("auto", "true", "false"), default="auto")
    p.add_argument("--seed-limit", type=int, default=200)
    args = p.parse_args()

    em_rows = _load_emergent_180()
    sd_rows = _load_seed_tts_en_200(limit=args.seed_limit)
    print(f"[sota] computing MECT embeddings for {len(sd_rows)} Seed-TTS-eval refs...", flush=True)
    mect = MectVerifier()
    emb_b64 = {r["anchor_key"]: _emb_to_npy_b64(mect.embed_file(ROOT_DIR / r["ref_wav"])) for r in sd_rows}

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    man_p = OUT_ROOT / "manifest.json"
    entries: list[dict[str, Any]] = []
    if man_p.is_file():
        prev = json.loads(man_p.read_text(encoding="utf-8"))
        entries = [e for e in prev.get("entries", []) if e.get("engine") not in set(args.engines)]

    for eng in args.engines:
        if args.gguf is not None and len(args.engines) == 1:
            gguf = args.gguf
        elif eng in ENGINE_GGUFS:
            gguf = ENGINE_GGUFS[eng]
        else:
            raise ValueError(f"Unknown engine '{eng}' (pass --gguf for custom single-engine run)")
        if gguf is not None and not gguf.is_file():
            raise FileNotFoundError(f"Missing GGUF for {eng}: {gguf}")
        text_mode = "plain" if eng == "stock" else "inline"
        edir = OUT_ROOT / eng
        edir.mkdir(parents=True, exist_ok=True)
        print(f"[sota] synthesizing {eng} (temp={args.temperature}, exp_temp={args.expressive_temperature}, em={len(em_rows)}, seed={len(sd_rows)})...", flush=True)
        t_e = time.monotonic()
        adapter = Zonos3LeanAdapter(
            gpu_decoder=True, compressor="relaxed", temperature=args.temperature,
            expressive_temperature=args.expressive_temperature,
            repetition_penalty=args.repetition_penalty,
            repetition_window=args.repetition_window,
            text_normalization=args.text_normalization,
            silence_prefill_frames=3, use_steer=False, backbone_gguf=gguf, text_mode=text_mode,
        )
        try:
            adapter.start()
            for r in em_rows:
                sid = adapter._speakers[r["voice"]]
                mt = max(60, min(750, int(24 + len(r["text"]) * 2.5)))
                audio, sr, _, hit_cap, err = _synth_custom_request(adapter, text=r["text"], seed=r["seed"], max_tokens=mt, speaker_id=sid)
                wp = edir / f"{r['id']}.wav"
                empty = bool(err or audio.size == 0 or float(np.max(np.abs(audio))) < 0.001)
                if not empty:
                    sf.write(wp, np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16")
                entries.append({**r, "engine": eng, "audio_path": str(wp.relative_to(ROOT_DIR)).replace("\\", "/") if not empty else "", "empty": empty, "hit_cap": bool(hit_cap), "error": err, "audio_s": round(audio.size / sr, 3) if sr and audio.size else 0.0})
            for r in sd_rows:
                mt = max(60, min(750, int(24 + len(r["text"]) * 2.5)))
                audio, sr, _, hit_cap, err = _synth_custom_request(adapter, text=r["text"], seed=r["seed"], max_tokens=mt, speaker_embedding_b64=emb_b64[r["anchor_key"]], speaker_embedding_name=f"{r['anchor_key']}.npy")
                wp = edir / f"{r['id']}.wav"
                empty = bool(err or audio.size == 0 or float(np.max(np.abs(audio))) < 0.001)
                if not empty:
                    sf.write(wp, np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16")
                entries.append({**r, "engine": eng, "audio_path": str(wp.relative_to(ROOT_DIR)).replace("\\", "/") if not empty else "", "empty": empty, "hit_cap": bool(hit_cap), "error": err, "audio_s": round(audio.size / sr, 3) if sr and audio.size else 0.0})
        finally:
            adapter.close()
        print(f"[sota] {eng} DONE in {time.monotonic()-t_e:.1f}s", flush=True)

    man_p.write_text(json.dumps({"schema": "voiceai.sota_public/2", "entries": entries}, indent=2) + "\n", encoding="utf-8")
    print(f"[sota] wrote {man_p} ({len(entries)} entries)")


if __name__ == "__main__":
    main()
