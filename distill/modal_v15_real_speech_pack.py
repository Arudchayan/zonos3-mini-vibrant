"""Modal L4 CC-BY-4.0 Real Human Speech ZAC-1 Packer for ZONOS3-Mini V1.5.

Downloads ~4,800 clean utterances across 200-250 distinct CC-BY-4.0 real human speakers:
  - `mythicinfinity/libritts_r` (`train.clean.100`, 24 kHz, CC-BY-4.0) — ~4,200 clips (~200+ speakers)
    * Drops `fmax` condition (`unknown` bucket = 10) since source SR is 24 kHz < 44.1 kHz.
  - `MikhailT/hifi-tts` (`train.clean`, 44.1 kHz native, CC-BY-4.0) — ~600 clips (10 studio speakers)
    * Keeps full conditions (native 44.1 kHz).

Strictly excludes:
  - All 20 `orig_speaker_id` speakers in `real_human_20` (LibriSpeech test.clean eval speakers).
  - Any CC-BY-NC dataset (NO Expresso, NO ESD).

Encodes raw 44.1 kHz waveforms into ZAC-1 `int16[F,10]` codes via `MossAutoencoder`
(`batch_size=4, chunk_seconds=12.0` — verified L4-safe from Track 2), computes per-speaker clean
neutral anchor MECT (one 5-10 s utterance per speaker), and replaces self-MECT with that speaker's
anchor MECT at p=0.6 (deterministic seed 20261227).

Saves `/vol/processed/v15_real_human_ccby.pt` on `zonos3-distill-vol` and returns pack stats.

Usage:
    uvx --from modal modal run distill/modal_v15_real_speech_pack.py
"""
from __future__ import annotations

import io
import json
import math
import os
import pathlib
import random
import sys
import time
from typing import Any

import modal

APP_NAME = "voiceai-zonos3-v15-real-speech"
VOLUME_NAME = "zonos3-distill-vol"
VOL_PATH = "/vol"
MINI_REPO = "Zyphra/ZONOS3-Mini"
LIBRITTS_R_REPO = "mythicinfinity/libritts_r"
HIFITTS_REPO = "MikhailT/hifi-tts"
L4_HOURLY_USD = 0.80

CODEC_RATE = 44100
FRAME_HOP = 2940
MIN_DUR_S = 2.0
MAX_DUR_S = 15.0
TARGET_LIBRITTS = 4200
TARGET_HIFITTS = 600
MAX_CLIPS_PER_LIBRITTS_SPK = 22
MAX_CLIPS_PER_HIFITTS_SPK = 65
ANCHOR_SWAP_PROB = 0.60
SEED = 20261227

# LibriSpeech test.clean real_human_20 speaker IDs (strictly excluded from training!)
EVAL_EXCLUDE_SPEAKERS = frozenset(
    {
        "1089", "1188", "121", "1221", "1284", "1320", "1580", "1995", "2094", "2300",
        "237", "260", "2830", "2961", "3570", "3575", "3729", "4077", "4446", "4507",
    }
)

vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

pack_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libsndfile1", "build-essential")
    .run_commands(
        "pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 "
        "torch==2.9.1 torchaudio==2.9.1",
        "pip install --no-cache-dir "
        "'fla-core==0.5.2' "
        "'huggingface-hub>=0.36' "
        "'numpy<2.5' "
        "'pyarrow>=21' "
        "'scipy>=1.14' "
        "'soundfile>=0.13' "
        "'soxr>=0.5' "
        "'tokenizers>=0.21,<1.0' "
        "'transformers>=4.48' "
        "'safetensors' "
        "'dion @ git+https://github.com/microsoft/dion.git@dd6c02f5173dc43cc7a0974535d7011a74bda494' "
        "pyyaml omegaconf einops",
        "pip install --no-cache-dir --no-deps "
        "'zonos3 @ git+https://github.com/Zyphra/ZONOS3-Mini.git#subdirectory=model'",
        "git clone --depth 1 https://github.com/Zyphra/ZONOS3_finetuning.git /opt/ZONOS3_finetuning",
        "pip install --no-cache-dir 'tokenizers>=0.21,<1.0'",
    )
    .pip_install("descript-audio-codec==1.0.0", "transformers>=4.56.0,<=4.57.3")
    .pip_install("protobuf>=5.28,<7")
)

app = modal.App(APP_NAME)


def _read_audio_cell(cell: Any) -> tuple[Any, int] | None:
    import soundfile as sf

    if isinstance(cell, dict) and cell.get("bytes"):
        w, sr = sf.read(io.BytesIO(cell["bytes"]), dtype="float32", always_2d=False)
        return w, int(sr)
    if isinstance(cell, dict) and cell.get("path"):
        w, sr = sf.read(cell["path"], dtype="float32", always_2d=False)
        return w, int(sr)
    return None


@app.function(
    image=pack_image,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=3600,
    volumes={VOL_PATH: vol},
)
def build_real_human_pt(exclude_speakers: list[str] | None = None) -> dict[str, Any]:
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    import soxr
    import torch
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    t0 = time.monotonic()
    rng = random.Random(SEED)
    exclude = set(EVAL_EXCLUDE_SPEAKERS) | set(exclude_speakers or [])
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    print(f"[real-pack] GPU={torch.cuda.get_device_name(0)} exclude_spks={len(exclude)}", flush=True)

    # 1. Download base Mini assets (tokenizer, params.json, speaker encoder)
    mini_root = pathlib.Path("/tmp/zonos3_mini")
    base_model = mini_root / "lm" / "zonos3_mini"
    snapshot_download(
        repo_id=MINI_REPO,
        allow_patterns=["lm/zonos3_mini/*", "speaker_encoders/*", "registries/*"],
        local_dir=str(mini_root),
    )
    reg_path = mini_root / "registries" / "speaker_encoder_registry.json"
    if reg_path.is_file():
        os.environ["ZONOS3_SPEAKER_ENCODER_REGISTRY"] = str(reg_path)

    sys.path.insert(0, "/opt/ZONOS3_finetuning")
    import data as zdata  # noqa: E402
    import preprocess as pp  # noqa: E402
    from zonos3.models.mect_speaker import MECTFbankSpeakerEmbedding, registry_entry  # noqa: E402

    params = json.loads((base_model / "params.json").read_text(encoding="utf-8"))
    model_cfg = params.get("model", params)
    tok_cfg = zdata.TokenConfig.from_params(params)
    unknown_ids = tok_cfg.unknown_ids  # [10, 10, 30] -> [loudness, fmax, speaking_rate]
    tokenizer, offset = pp.load_tokenizer(base_model, params)

    # Check condition name order from params
    cond_names = list(model_cfg.get("condition_names") or ["loudness", "fmax", "speaking_rate"])
    fmax_idx = cond_names.index("fmax") if "fmax" in cond_names else 1
    print(f"[real-pack] cond_names={cond_names} unknown_ids={unknown_ids} fmax_idx={fmax_idx}", flush=True)

    # 2. Gather CC-BY-4.0 utterances into /tmp/real_wavs/
    api = HfApi()
    wav_root = pathlib.Path("/tmp/real_wavs")
    wav_root.mkdir(parents=True, exist_ok=True)
    clips: list[dict[str, Any]] = []

    def _save_clip(dataset_tag: str, spk_key: str, text: str, wav: Any, sr: int, drop_fmax: bool, idx: int) -> dict[str, Any] | None:
        text_norm = " ".join((text or "").strip().split())
        if len(text_norm) < 12 or len(text_norm.split()) < 3:
            return None
        if any(ch in text_norm for ch in ("[", "]", "{", "}")):
            return None
        text_ids = [t + offset for t in tokenizer.encode(text_norm, add_special_tokens=False).ids]
        if not text_ids:
            return None
        mono = wav.mean(axis=1).astype(np.float32) if wav.ndim == 2 else np.asarray(wav, dtype=np.float32)
        dur = mono.size / float(sr) if sr else 0.0
        if not (MIN_DUR_S <= dur <= MAX_DUR_S):
            return None
        peak = float(np.max(np.abs(mono))) if mono.size else 0.0
        if peak < 0.02 or peak >= 0.999:
            return None
        dc = abs(float(np.mean(mono)))
        if dc >= 0.01:
            return None
        audio44 = soxr.resample(mono, sr, CODEC_RATE, quality="HQ") if sr != CODEC_RATE else mono
        audio44 = np.ascontiguousarray(audio44, dtype=np.float32)
        p44 = float(np.max(np.abs(audio44))) if audio44.size else 0.0
        if p44 > 1.0:
            audio44 = audio44 / p44
        wav_path = wav_root / f"{dataset_tag}_{idx:05d}.wav"
        sf.write(wav_path, np.clip(audio44, -1.0, 1.0), CODEC_RATE, subtype="PCM_16")
        return {
            "dataset": dataset_tag,
            "speaker": spk_key,
            "text": text_norm,
            "text_ids": text_ids,
            "wav_path": str(wav_path),
            "duration": audio44.size / float(CODEC_RATE),
            "orig_sr": sr,
            "drop_fmax": drop_fmax,
        }

    # 2a. LibriTTS-R train.clean.100 (24 kHz, CC-BY-4.0, drop fmax!)
    lt_files = sorted(
        f for f in api.list_repo_files(LIBRITTS_R_REPO, repo_type="dataset")
        if f.startswith("data/train.clean.100/") and f.endswith(".parquet")
    )
    rng.shuffle(lt_files)
    lt_spk_counts: dict[str, int] = {}
    lt_kept = 0
    for shard in lt_files:
        if lt_kept >= TARGET_LIBRITTS:
            break
        local_p = hf_hub_download(LIBRITTS_R_REPO, shard, repo_type="dataset")
        tbl = pq.read_table(local_p)
        cols = set(tbl.column_names)
        if lt_kept == 0:
            print(f"[real-pack] LibriTTS-R cols={sorted(cols)} rows={tbl.num_rows}", flush=True)
        idxs = list(range(tbl.num_rows))
        rng.shuffle(idxs)
        for i in idxs:
            if lt_kept >= TARGET_LIBRITTS:
                break
            raw_spk = str(tbl["speaker_id"][i].as_py()) if "speaker_id" in cols else "unk"
            if raw_spk in exclude:
                continue
            if lt_spk_counts.get(raw_spk, 0) >= MAX_CLIPS_PER_LIBRITTS_SPK:
                continue
            txt = str(tbl["text_normalized"][i].as_py()) if "text_normalized" in cols else str(tbl["text_original"][i].as_py() if "text_original" in cols else "")
            aud = _read_audio_cell(tbl["audio"][i].as_py())
            if aud is None:
                continue
            rec = _save_clip("libritts_r", f"ccby_lt_{raw_spk}", txt, aud[0], aud[1], drop_fmax=True, idx=len(clips))
            if rec is None:
                continue
            clips.append(rec)
            lt_spk_counts[raw_spk] = lt_spk_counts.get(raw_spk, 0) + 1
            lt_kept += 1
        print(f"[real-pack] LibriTTS-R shard={pathlib.Path(shard).name} kept={lt_kept}/{TARGET_LIBRITTS} spks={len(lt_spk_counts)}", flush=True)

    # 2b. HiFi-TTS train.clean (44.1 kHz native, CC-BY-4.0, keep fmax!)
    ht_files = sorted(
        f for f in api.list_repo_files(HIFITTS_REPO, repo_type="dataset")
        if f.startswith("data/train.clean-") and f.endswith(".parquet")
    )
    rng.shuffle(ht_files)
    ht_spk_counts: dict[str, int] = {}
    ht_kept = 0
    for shard in ht_files[:12]:
        if ht_kept >= TARGET_HIFITTS:
            break
        local_p = hf_hub_download(HIFITTS_REPO, shard, repo_type="dataset")
        tbl = pq.read_table(local_p)
        cols = set(tbl.column_names)
        if ht_kept == 0:
            print(f"[real-pack] HiFi-TTS cols={sorted(cols)} rows={tbl.num_rows}", flush=True)
        idxs = list(range(tbl.num_rows))
        rng.shuffle(idxs)
        for i in idxs:
            if ht_kept >= TARGET_HIFITTS:
                break
            raw_spk = str(tbl["speaker"][i].as_py()) if "speaker" in cols else (str(tbl["speaker_id"][i].as_py()) if "speaker_id" in cols else "unk")
            if raw_spk in exclude:
                continue
            if ht_spk_counts.get(raw_spk, 0) >= MAX_CLIPS_PER_HIFITTS_SPK:
                continue
            txt = str(tbl["text_normalized"][i].as_py()) if "text_normalized" in cols else (str(tbl["text"][i].as_py()) if "text" in cols else "")
            aud = _read_audio_cell(tbl["audio"][i].as_py())
            if aud is None:
                continue
            rec = _save_clip("hifi_tts", f"ccby_ht_{raw_spk}", txt, aud[0], aud[1], drop_fmax=False, idx=len(clips))
            if rec is None:
                continue
            clips.append(rec)
            ht_spk_counts[raw_spk] = ht_spk_counts.get(raw_spk, 0) + 1
            ht_kept += 1
        print(f"[real-pack] HiFi-TTS shard={pathlib.Path(shard).name} kept={ht_kept}/{TARGET_HIFITTS} spks={len(ht_spk_counts)}", flush=True)

    if not clips:
        raise RuntimeError("No real human clips collected!")
    print(f"[real-pack] collected {len(clips)} clips ({lt_kept} LibriTTS-R, {ht_kept} HiFi-TTS) in {time.monotonic()-t0:.1f}s", flush=True)

    # 3. Encode ZAC-1 codes via MossAutoencoder (exact verified encode_stream API from Track 2)
    from dataclasses import dataclass

    t_enc = time.monotonic()
    os.chdir(str(mini_root))

    @dataclass
    class _Clip:
        audio: Any
        sample_rate: int
        idx: int
        error: str | None = None

    def _clip_iter():
        for i, c in enumerate(clips):
            try:
                wav, sr = sf.read(c["wav_path"], dtype="float32", always_2d=False)
                mono = wav.mean(axis=1).astype(np.float32) if wav.ndim == 2 else np.asarray(wav, dtype=np.float32)
                yield _Clip(audio=mono[None, :], sample_rate=int(sr), idx=i)
            except Exception as exc:
                yield _Clip(audio=np.zeros((1, 0), dtype=np.float32), sample_rate=CODEC_RATE, idx=i, error=str(exc))

    encoder = pp.build_encoder(device="cuda:0", batch_size=4, chunk_seconds=12.0)
    encoded_codes: dict[str, Any] = {}
    with torch.inference_mode():
        for i_done, (clip, re_codes) in enumerate(encoder.encode_stream(_clip_iter()), 1):
            if clip.error is None and re_codes is not None:
                encoded_codes[clips[clip.idx]["wav_path"]] = np.asarray(re_codes, dtype=np.int16)
            if i_done in (1, 100) or i_done % 500 == 0 or i_done == len(clips):
                print(f"[real-pack] ZAC-1 encoded {i_done}/{len(clips)} ok={len(encoded_codes)} elapsed={time.monotonic()-t_enc:.1f}s", flush=True)
    del encoder
    torch.cuda.empty_cache()

    # 4. Compute per-clip MECT + select clean 5-10 s neutral anchor per speaker
    os.chdir(str(mini_root))
    entry = registry_entry(model_cfg["speaker_embedding_codec"])
    ckpt_rel = str(entry.get("checkpoint", ""))
    if ckpt_rel and not ckpt_rel.startswith("hf://") and not pathlib.Path(ckpt_rel).is_absolute():
        entry["checkpoint"] = str(mini_root / ckpt_rel)
    spk_enc = MECTFbankSpeakerEmbedding(entry, device="cuda:0")
    spk_enc.eval()

    by_spk_embs: dict[str, list[tuple[float, Any]]] = {}
    clip_embs: list[Any] = []
    valid_clips: list[tuple[dict[str, Any], Any]] = []
    skipped: dict[str, int] = {}
    with torch.inference_mode():
        for c in clips:
            raw_c = encoded_codes.get(c["wav_path"])
            if raw_c is None:
                skipped["missing_codes"] = skipped.get("missing_codes", 0) + 1
                continue
            codes_np = raw_c.detach().cpu().numpy() if hasattr(raw_c, "detach") else np.asarray(raw_c)
            if codes_np.ndim != 2 or codes_np.shape[1] != 10 or codes_np.size == 0:
                skipped["bad_codes_shape"] = skipped.get("bad_codes_shape", 0) + 1
                continue
            codes_np = np.ascontiguousarray(codes_np, dtype=np.int16)
            if int(codes_np.min()) < 0 or int(codes_np.max()) >= 4096:
                skipped["bad_codes_range"] = skipped.get("bad_codes_range", 0) + 1
                continue
            wav, sr = sf.read(c["wav_path"], dtype="float32", always_2d=False)
            emb = spk_enc(torch.from_numpy(wav), int(sr)).reshape(-1).cpu().float()
            if emb.shape != (192,) or not torch.isfinite(emb).all():
                skipped["bad_embedding"] = skipped.get("bad_embedding", 0) + 1
                continue
            valid_clips.append((c, codes_np))
            clip_embs.append(emb)
            by_spk_embs.setdefault(c["speaker"], []).append((c["duration"], emb))

    # Pick anchor MECT per speaker: prefer longest clip in [5.0, 10.0]s, else closest to 7.0s
    spk_anchor: dict[str, Any] = {}
    for spk, lst in by_spk_embs.items():
        in_win = [x for x in lst if 5.0 <= x[0] <= 10.0]
        if in_win:
            spk_anchor[spk] = max(in_win, key=lambda x: x[0])[1]
        else:
            spk_anchor[spk] = min(lst, key=lambda x: abs(x[0] - 7.0))[1]

    # 5. Pack examples (anchor-swap p=0.6, drop fmax on 24 kHz LibriTTS-R)
    examples: list[dict[str, Any]] = []
    anchor_swaps = 0
    for idx, ((c, codes_np), self_emb) in enumerate(zip(valid_clips, clip_embs)):
        use_emb = self_emb
        if rng.random() < ANCHOR_SWAP_PROB and c["speaker"] in spk_anchor:
            use_emb = spk_anchor[c["speaker"]].clone()
            anchor_swaps += 1
        wav, _ = sf.read(c["wav_path"], dtype="float32", always_2d=False)
        measurements = {
            "loudness": pp.integrated_loudness(wav, CODEC_RATE),
            "fmax": pp.bandwidth_60db(wav, CODEC_RATE),
            "speaking_rate": len(c["text"].encode("utf-8")) / c["duration"],
        }
        conds = pp.condition_buckets(measurements, params)
        if c["drop_fmax"]:
            conds[fmax_idx] = int(unknown_ids[fmax_idx])
        examples.append(
            {
                "codes": torch.from_numpy(codes_np),
                "text": c["text"],
                "text_raw": c["text"],
                "text_ids": c["text_ids"],
                "speaker": c["speaker"],
                "speaker_embedding": use_emb,
                "conditions": conds,
                "measurements": measurements,
                "duration": float(c["duration"]),
                "segment_id": idx,
                "source": f"{c['dataset']}:{c['speaker']}",
            }
        )

    out_dir = pathlib.Path(VOL_PATH) / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pt = out_dir / "v15_real_human_ccby.pt"
    hours = sum(e["duration"] for e in examples) / 3600.0
    n_spks = len({e["speaker"] for e in examples})
    payload = {
        "examples": examples,
        "metadata": {
            "tag": "v15_real_human_ccby",
            "datasets": [LIBRITTS_R_REPO, HIFITTS_REPO],
            "license": "CC-BY-4.0",
            "direct_codes": False,
            "normalized": True,
            "sample_rate": CODEC_RATE,
            "frame_rate": CODEC_RATE / FRAME_HOP,
            "hours": hours,
            "speakers": n_spks,
            "anchor_swap_prob": ANCHOR_SWAP_PROB,
            "anchor_swaps": anchor_swaps,
            "excluded_speakers": sorted(exclude),
        },
    }
    torch.save(payload, out_pt)
    max_seq = max(zdata.example_length(e, tok_cfg, speaker_row=True) for e in examples)
    vol.commit()

    elapsed = time.monotonic() - t0
    stats = {
        "schema": "voiceai.v15_real_human_pack/1",
        "pt_path": str(out_pt),
        "size_mb": round(out_pt.stat().st_size / (1024 * 1024), 2),
        "examples": len(examples),
        "libritts_r_collected": lt_kept,
        "hifi_tts_collected": ht_kept,
        "libritts_r_speakers": len(lt_spk_counts),
        "hifi_tts_speakers": len(ht_spk_counts),
        "total_speakers": n_spks,
        "hours": round(hours, 4),
        "max_seq_len": int(max_seq),
        "anchor_swaps": anchor_swaps,
        "skipped": skipped,
        "elapsed_s": round(elapsed, 1),
        "est_l4_usd": round((elapsed / 3600.0) * L4_HOURLY_USD, 3),
    }
    print(json.dumps(stats, indent=2), flush=True)
    return stats


@app.local_entrypoint()
def main() -> None:
    rh_manifest = pathlib.Path("data/voice_lab/distill_runs/v1_eval/real_human_20/manifest.json")
    excl = []
    if rh_manifest.is_file():
        excl = [str(s["orig_speaker_id"]) for s in json.loads(rh_manifest.read_text(encoding="utf-8"))["speakers"]]
    stats = build_real_human_pt.remote(exclude_speakers=excl)
    out = pathlib.Path("benchmarks/results/v15_real_human_pack.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"[local] wrote {out}")
