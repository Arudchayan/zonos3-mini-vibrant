"""Fast local zero-shot synthesis on 20 real CC-BY-4.0 human voices (LibriSpeech test.clean).

Uses `speaker_embedding_base64` (192-d MECT from `real_human_20/refs/ls_*.wav`).
Synthesizes 5 disjoint prompts per speaker (100 clips per engine):
  1. neutral
  2. expressive_sigh (`[sigh]`)
  3. expressive_whisper (`[whisper]`)
  4. short_ack (1-3 words)
  5. long_form (35-45 word multi-sentence paragraph)

Usage:
    uv run python benchmarks/synth_real_human_20.py --engines stock v1_s2a
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np
import soundfile as sf

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT_DIR / "benchmarks"
RH_MANIFEST = ROOT_DIR / "data" / "voice_lab" / "distill_runs" / "v1_eval" / "real_human_20" / "manifest.json"
OUT_ROOT = ROOT_DIR / "data" / "voice_lab" / "eval_v1_runs" / "v1_real_human_20"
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

PROMPTS_5: list[dict[str, Any]] = [
    {
        "slot": "neutral",
        "bucket": "neutral",
        "text": "The train arrived right on schedule while the harbor cleared beneath a pale winter sky.",
        "plain_text": "The train arrived right on schedule while the harbor cleared beneath a pale winter sky.",
        "tags": [],
        "max_tokens": 180,
    },
    {
        "slot": "expressive_sigh",
        "bucket": "expressive",
        "text": "[sigh] Honestly, after carrying those heavy crates up three flights, I just need five quiet minutes.",
        "plain_text": "Honestly, after carrying those heavy crates up three flights, I just need five quiet minutes.",
        "tags": ["[sigh]"],
        "max_tokens": 220,
    },
    {
        "slot": "expressive_whisper",
        "bucket": "expressive",
        "text": "[whisper] Keep your voice low until the hallway door clicks shut behind them.",
        "plain_text": "Keep your voice low until the hallway door clicks shut behind them.",
        "tags": ["[whisper]"],
        "max_tokens": 220,
    },
    {
        "slot": "short_ack",
        "bucket": "short_ack",
        "text": "Got it.",
        "plain_text": "Got it.",
        "tags": [],
        "max_tokens": 45,
    },
    {
        "slot": "long_form",
        "bucket": "long_form",
        "text": "Before leaving the observatory tonight, close the outer shutter carefully and verify the logbook sits flat beside the lamp. Morning crews will recalibrate the primary mirror right after sunrise, so clear every spare lens case from the concrete walkway.",
        "plain_text": "Before leaving the observatory tonight, close the outer shutter carefully and verify the logbook sits flat beside the lamp. Morning crews will recalibrate the primary mirror right after sunrise, so clear every spare lens case from the concrete walkway.",
        "tags": [],
        "max_tokens": 450,
    },
]

SHORT_ACKS_ROT = ["Got it.", "Hold on.", "All set.", "Sounds good.", "Fair enough."]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engines", nargs="+", default=["stock", "v1_s2a"])
    p.add_argument("--gguf", type=pathlib.Path, default=None, help="Optional GGUF override for a single custom engine name.")
    p.add_argument("--temperature", type=float, default=0.25)
    p.add_argument("--expressive-temperature", type=float, default=None)
    p.add_argument("--repetition-penalty", type=float, default=None)
    p.add_argument("--repetition-window", type=int, default=None)
    p.add_argument("--text-normalization", choices=("auto", "true", "false"), default="auto")
    p.add_argument("--manifest-out", default=str(OUT_ROOT / "manifest.json"))
    args = p.parse_args()

    rh = json.loads(RH_MANIFEST.read_text(encoding="utf-8"))
    speakers = rh["speakers"]
    assert len(speakers) == 20, f"Expected 20 real human speakers, got {len(speakers)}"

    print(f"[real-human-synth] computing MECT embeddings for {len(speakers)} LibriSpeech speakers...", flush=True)
    mect = MectVerifier()
    emb_b64 = {s["speaker_id"]: _emb_to_npy_b64(mect.embed_file(ROOT_DIR / s["wav"])) for s in speakers}

    manifest_path = pathlib.Path(args.manifest_out)
    existing_entries: list[dict[str, Any]] = []
    if manifest_path.is_file():
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing_entries = [e for e in prev.get("entries", []) if e.get("engine") not in set(args.engines)]

    new_entries: list[dict[str, Any]] = []
    t0 = time.monotonic()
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
        print(f"[real-human-synth] starting {eng} (text_mode={text_mode}, silence_prefill=3, temp={args.temperature}, exp_temp={args.expressive_temperature})...", flush=True)
        t_e = time.monotonic()
        adapter = Zonos3LeanAdapter(
            gpu_decoder=True,
            compressor="relaxed",
            temperature=args.temperature,
            expressive_temperature=args.expressive_temperature,
            repetition_penalty=args.repetition_penalty,
            repetition_window=args.repetition_window,
            text_normalization=args.text_normalization,
            silence_prefill_frames=3,
            use_steer=False,
            backbone_gguf=gguf,
            text_mode=text_mode,
        )
        try:
            adapter.start()
            for si, spk in enumerate(speakers):
                sid = spk["speaker_id"]
                for pi, tmpl in enumerate(PROMPTS_5):
                    text = tmpl["text"]
                    plain = tmpl["plain_text"]
                    if tmpl["slot"] == "short_ack":
                        text = SHORT_ACKS_ROT[si % len(SHORT_ACKS_ROT)]
                        plain = text
                    send_text = text if text_mode == "inline" else plain
                    cid = f"{sid}_{tmpl['slot']}"
                    seed = 20261500 + si * 10 + pi
                    audio, sr, _, hit_cap, err = _synth_custom_request(
                        adapter,
                        text=send_text,
                        seed=seed,
                        max_tokens=int(tmpl["max_tokens"]),
                        speaker_embedding_b64=emb_b64[sid],
                        speaker_embedding_name=f"{sid}.npy",
                        tags=list(tmpl["tags"]),
                    )
                    wav_p = edir / f"{cid}.wav"
                    audio_s = round(audio.size / sr, 3) if sr and audio.size else 0.0
                    empty = bool(err or audio.size == 0 or float(np.max(np.abs(audio))) < 0.001)
                    if not empty:
                        sf.write(wav_p, np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16")
                    new_entries.append({
                        "engine": eng,
                        "id": cid,
                        "speaker_id": sid,
                        "ref_wav": spk["wav"],
                        "slot": tmpl["slot"],
                        "bucket": tmpl["bucket"],
                        "text": text,
                        "plain_text": plain,
                        "tags": list(tmpl["tags"]),
                        "seed": seed,
                        "audio_path": str(wav_p.relative_to(ROOT_DIR)).replace("\\", "/") if not empty else "",
                        "audio_s": audio_s,
                        "hit_cap": hit_cap,
                        "empty": empty,
                        "error": err,
                    })
                if (si + 1) % 5 == 0:
                    print(f"  [{eng}] speakers {si+1}/20 ({(si+1)*5}/100 clips)", flush=True)
        finally:
            adapter.close()
        emp = sum(e["empty"] for e in new_entries if e["engine"] == eng)
        errs = sum(bool(e["error"]) for e in new_entries if e["engine"] == eng)
        print(f"[real-human-synth] {eng} DONE 100 clips (empty={emp}, err={errs}) in {time.monotonic()-t_e:.1f}s", flush=True)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    all_entries = existing_entries + new_entries
    manifest_path.write_text(
        json.dumps({"schema": "voiceai.real_human_20_synth/1", "engines": sorted({e["engine"] for e in all_entries}), "entries": all_entries}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[real-human-synth] ALL DONE ({len(all_entries)} total entries) in {time.monotonic()-t0:.1f}s -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
