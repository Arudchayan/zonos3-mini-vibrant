# ZONOS3-Mini-Vibrant (`v1.5.2`)

**ZONOS3-Mini-Vibrant** is an Apache-2.0 English text-to-speech fine-tune of [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini) (886M total / ~100M active) trained on raw ZAC-1 tokens from [`Zyphra/ZONOS3-Small`](https://huggingface.co/Zyphra/ZONOS3-Small) (61B / 3.9B active teacher) plus `12.0%` CC-BY-4.0 real human speech, with optional Layer-9 steering controls for whispers, sighs, and other delivery cues.

**[▶ Hear 24 comparisons](https://huggingface.co/spaces/ArudchayanMAN/zonos3-vibrant-podium)** · **[Download models on HF](https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant)** · **[First playable WAV](#quickstart--first-playable-wav)** · **[Read PDF report](paper/ZONOS3-Mini-Vibrant_Technical_Report.pdf)**

> **Showcase note:** The Space plays **prerecorded** comparisons (not live synthesis) across synthetic Zyphra default voices, including both improvements and failure cases from the Seed 1 showcase deck (synthesized before the URL/exclamation adapter fixes).

On an RTX 3050 Laptop (4 GB VRAM, custom `zonos3-lean` build, `--batch 1`), median latency across 3 runs was **0.22–0.26× RTF** and **128–143 ms raw TTFA** (no shared-VRAM spill). **All 3 runs missed at least one automated reliability target (`0/3` combined passes)**, and whisper steering reduces speaker similarity.

---

## Choose Your Files

The mixed backbone is **`632.71 MiB`**, and the full required edge file payload (with upstream `zac-keep2.gguf` and `spk-encoder.gguf`) is **`1,107.4 MiB` (`1.08 GiB`)** before the server binary and voice files. Most users need only **one** backbone.

| Goal | Recommended download | Notes |
|---|---|---|
| **Listen** | [Audio Showcase Space](https://huggingface.co/spaces/ArudchayanMAN/zonos3-vibrant-podium) | No setup; 24 prerecorded side-by-side clips |
| **Run locally** | [`v15-q4_0-exp-q8_0-mix.gguf`](https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant/blob/main/v15-q4_0-exp-q8_0-mix.gguf) + [`steer_v15.gguf`](https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant/blob/main/steering/steer_v15.gguf) + [`steer_v15_wave3_cal.json`](steer_v15_wave3_cal.json) + [`tag_steer_adapter.py`](tag_steer_adapter.py) | `632.74 MiB` + `474.65 MiB` upstream companions from [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini) |
| **Experimental L7 whisper** | [`steer_v15_L7.gguf`](https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant/blob/main/steering/steer_v15_L7.gguf) *(in place of `steer_v15.gguf`)* | `23,456 B`; `L7.attn` (`src=15`, dose `0.75`) wins whisper Pareto (`WER 4.16%` vs `6.25%` L9) |
| **Compare precision** | [`v15-q8_0.gguf`](https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant/blob/main/v15-q8_0.gguf) *(in place of mixed)* | `999.34 MiB`; larger file, little evidence of general quality gain |
| **Continue training** | [`model.safetensors`](https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant/blob/main/model.safetensors) + [`params.json`](https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant/blob/main/params.json) | `1,690.26 MiB` BF16 checkpoint; scrubbed dataset at [`zonos3-vibrant-zac1`](https://huggingface.co/datasets/ArudchayanMAN/zonos3-vibrant-zac1) |

Requires the [`Zyphra/ZONOS3`](https://github.com/Zyphra/ZONOS3) GGML server (verified with commit `77a3baf`). Generic `llama.cpp` cannot load ZONOS3-Mini GGUFs.

---

## Quickstart — First Playable WAV

### 1. Launch `zonos3-server` (Upstream `Zyphra/ZONOS3` `77a3baf`)

The upstream parser takes the backbone as **positional `argv[1]`** (not `--backbone`) and `--zac` for the codec. Run from your downloaded model snapshot directory with upstream companion files under `gguf/`:

**Linux / macOS (bash):**
```bash
export ZONOS3_ACCESS_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(16))')"
./zonos3-server v15-q4_0-exp-q8_0-mix.gguf \
  --zac gguf/zac-keep2.gguf \
  --spk-encoder gguf/spk-encoder.gguf \
  --steer steering/steer_v15.gguf \
  --tts-default-voices-dir /path/to/ZONOS3/assets/default_voices \
  --host 127.0.0.1 --port 1919 --batch 1
```

**Windows (PowerShell):**
```powershell
$env:PATH = "C:\path\to\ZONOS3\servers\ggml\build\bin;" + $env:PATH
$env:ZONOS3_ACCESS_TOKEN = [guid]::NewGuid().ToString("N")
& "C:\path\to\ZONOS3\servers\ggml\build\zonos3-server.exe" `
  "v15-q4_0-exp-q8_0-mix.gguf" `
  --zac "gguf\zac-keep2.gguf" `
  --spk-encoder "gguf\spk-encoder.gguf" `
  --steer "steering\steer_v15.gguf" `
  --tts-default-voices-dir "C:\path\to\ZONOS3\assets\default_voices" `
  --host 127.0.0.1 --port 1919 --batch 1
```

### 2. Query `/v2/speakers`, Apply Steering, and Save `example.wav`

```python
import json, os, urllib.request
from tag_steer_adapter import apply_tag_steering

base = "http://127.0.0.1:1919"
auth = {"Authorization": f"Bearer {os.environ['ZONOS3_ACCESS_TOKEN']}"}

with urllib.request.urlopen(urllib.request.Request(f"{base}/v2/speakers", headers=auth)) as r:
    spk_id = json.loads(r.read())["speakers"][0]["id"]  # e.g. "default_853b30a7338f306e"

with open("steering/steer_v15_wave3_cal.json", encoding="utf-8") as f:
    cal = json.load(f)

payload = apply_tag_steering(
    {
        "text": "[whisper] Keep your voice low until the hallway door clicks shut.",
        "language": "en_us",
        "speaker_embedding_id": spk_id,
        "speaker_mode": "embedding",
        "temperature": 0.25,
        "stream": False,
        "format": "wav",
        "seed": 1,
    },
    speaker=None,  # or pass a calibration key, e.g. "Wyatt_en-American_M_1" -> whisper 1.25
    calibration=cal,
)
req = urllib.request.Request(
    f"{base}/v2/generate",
    data=json.dumps(payload).encode("utf-8"),
    headers={**auth, "Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=90) as r:
    assert r.status == 200
    wav = r.read()
assert wav[:4] == b"RIFF"
with open("example.wav", "wb") as f:
    f.write(wav)
print(f"Wrote example.wav ({len(wav):,} bytes) using speaker {spk_id}")
```

*(If running the client in a separate terminal, set the same `ZONOS3_ACCESS_TOKEN` value locally in that terminal — do not commit or publish the token.)*

**Optional matched-speaker calibration check:** when using a calibrated voice key (instead of `speaker=None`), pass that key to `apply_tag_steering`:

```python
cal_payload = apply_tag_steering({"text": "[whisper] Easy now."}, speaker="Wyatt_en-American_M_1", calibration=cal)
assert cal_payload["controls"] == {"delivery.whisper": 1.25}
```

**Supported controls (`steer_v15.gguf`, `L9.attn` / `source_index=19`):** `delivery.whisper` (default `1.0`), `delivery.paralinguistic` (`0.9`), `delivery.irony_warm` (`0.9`), `expressive.61b_acting` (`0.85`, orthogonalized against whisper), and `delivery.urgent_shout` (off by default unless `enable_urgent_shout=True`).

*(Verified offline on `Zyphra/ZONOS3` `77a3baf`: HTTP 200, RIFF/WAV `44.1 kHz` mono 16-bit, `3.40 s`, neutral RMS `0.0897`, whisper RMS `0.0311`. Timing benchmarks in the report used our custom `zonos3-lean` build; see [`repro/REPRODUCE.md`](repro/REPRODUCE.md).)*

---

## Known Limitations

- **`0/3` combined reliability gate passes (`eval-v1`: 120 prompts total across 6 voices per seed):** Every seed failed the locked ITU-R BS.1770-4 K-weighted LUFS whisper check (`2/5`, `2/5`, `3/5`); `s1` missed `short_ack` WeSpeaker (`0.5431` vs `0.55`); `s3` missed `short_ack` EOS duration (`3/18` vs `≤2/18`) and dedicated VRAM (`582.1 MiB` vs `<500 MiB`, no spill).
- **Whisper reduces speaker similarity:** On `real_human_20` (1 tagged sentence ×20 unseen speakers), `V1.5+steer` vs unsteered `V1.5-mix` drops the `<1 / 1–4 kHz` band ratio by `−8.74 dB` (`16/20`), **WeSpeaker by `−0.225` (`19/20`)**, and **UTMOS22 by `−1.259` (`17/20`)**. Whether listeners prefer that tradeoff requires perceptual validation.
- **Single-rater pilot (`n=1`, `cue_hit=0/10` unrated):** Beats Stock `13–2` (`p=0.0074`), inconclusive vs 61B Teacher (`6–7`, `11` ties, `p=1.00`, CI `[0.19, 0.75]`).
- **61B Teacher `reference_cfg=1.0` ablation (`v1.5.2`, resolved):** Lowering the 61B teacher from `reference_cfg=1.35` to `1.0` on all 200 Seed-TTS-eval EN prompts closed its entire WER gap (`0.0192 → 0.0164`, tying `V1.5-mix`), raised `UTMOSv2` (`+0.0711`), `UTMOS22` (`+0.1436`), `CE` (`+0.1096`), and `PQ` (`+0.1810`), and lowered WeSpeaker (`0.7395 → 0.7062`, `−0.0332`), confirming noise transfer from Common Voice refs. Even at `cfg=1.0`, `V1.5-mix` still leads on `UTMOSv2/UTMOS22/CE/PQ` (`+0.126` to `+0.285`).
- **Controlled 816-clip whisper study (`v1.5.2`):** Across 8 unseen LibriSpeech voices × 6 neutral sentences, `[whisper]` + steering combine super-additively (`−0.525` YIN voicing drop vs `−0.184` tag-only and `−0.068` steer-only; `0` read-alouds). At L2-norm-matched `‖α·v‖ ≈ 0.059`, upstream `L9` beats student `L9` (`WER 4.60%` vs `6.25%`), whereas experimental student global-attention **`L7`** (`steer_v15_L7.gguf`, `src=15`, dose `0.75`) wins the Pareto frontier (`voiced=0.108`, `WeSpk=0.3458`, `WER=4.16%`). Non-whisper directions remain untested at `L7`, and a 56-trial `-23 LUFS` blind study kit is packaged under `benchmarks/blind_whisper_study/`.
- **Vulkan WDDM VRAM root cause (`v1.5.2`):** `GGML_VK_MEMORY_LOGGER=1` proved `ggml-vulkan` holds a flat `188.34 MiB` across all 36 `sweep36` clips; the `582–673 MiB` WDDM plateau is NVIDIA driver slab retention. `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` lowered `sweep36` `ttfa_p50` `110.57 → 104.64 ms` and `rtf_p50` `0.2264 → 0.2059`.
- **Standalone vs. production adapter:** `tag_steer_adapter.py` masks URLs (`0/180` triggers on EmergentTTS) but falls back to `expressive.61b_acting` on unknown alphabetic brackets (e.g. `[Note]`).

---

## Reproducibility (Clean Checkout, Zero Private Deps)

```bash
python tag_steer_adapter.py                                  # 30-pair calibration + regex self-test
python repro/replay_results.py                               # rebuild tables + midranks from JSON
python benchmarks/generate_release_figures.py                # regenerate assets/figures/fig*.svg
python repro/VERIFY_CHECKSUMS.py --sums repro/HF_SNAPSHOT_SHA256SUMS.txt --model-root . --allow-missing
```

See **[`repro/REPRODUCE.md`](repro/REPRODUCE.md)** for full HF snapshot verification, `zonos3-lean` timing flags, and which historical training/evaluation scripts require external dependencies or non-redistributed CC-BY-4.0 datasets.

---

## Summary Results

Full tables, CIs, Bonferroni flags, and 6 figures live in **[`PAPER.md`](PAPER.md)** and **[`paper/ZONOS3-Mini-Vibrant_Technical_Report.pdf`](paper/ZONOS3-Mini-Vibrant_Technical_Report.pdf)**. Public subsets evaluate **unsteered `V1.5-mix`** (single Modal L4 batch, teacher at `reference_cfg=1.35`; Bonferroni `α = 0.00167` across 30 tested non-WER pairs).

| Suite (`n`/engine) | Metric | Stock | V1.5-mix | 61B Teacher |
|---|---|---:|---:|---:|
| EmergentTTS (`180`, 4 studio voices) | WeSpeaker ↑ | `0.7883` | `0.8406` | `0.9216` |
| EmergentTTS (`180`, 4 studio voices) | Audiobox CE ↑ | `6.1981` | `6.2849` | `6.2872` |
| EmergentTTS (`180`, 4 studio voices) | WER ↓ | `0.1196` | `0.1161` | `0.0879` |
| Seed-TTS EN (`200`) | WER ↓ | `0.0178` | `0.0164` | `0.0192` (`cfg=1.35`) / `0.0164` (`cfg=1.0`) |
| Seed-TTS EN (`200`) | Audiobox CE / PQ ↑ | `5.56 / 6.67` | `5.75 / 6.92` | `5.46 / 6.45` (`1.35`) / `5.57 / 6.63` (`1.0`) |

*Notes: On EmergentTTS, model-predicted Audiobox CE improves by `+0.0868` (`p=1.09e-07`; `97.4%` gap recovery, bootstrap 95% CI `[77.6%, 119.0%]`, dropping to `55.8%` omitting `Cillian` — do not equate with human acting quality). WeSpeaker improves by `+0.0522` (`p=1.87e-29`; `39.2%`, CI `[35.4%, 42.9%]`). Neither student-vs-stock UTMOSv2 gain (`p=0.0081`, `0.0027`) survives Bonferroni correction. The `n=177` sensitivity check (`≤ 0.0022`) covers the 5 non-WER metrics only.*

| Pilot / Reliability | Stock | V1.5+steer | 61B Teacher |
|---|---:|---:|---:|
| 24-card blind midrank (`n=1`, `cue_hit` 0/10) ↓ | `2.5208` | `1.7917` | `1.6875` |
| `rh20` whisper band / WeSpk (`V1.5-mix` vs `+steer`)* | plain text | `−8.74 dB` / `−0.225` | — |
| `eval-v1` RTF / TTFA p50 (3 seeds, `0/3` pass) | `0.25× / 138 ms` | `0.22–0.26× / 128–143 ms` | H200 only |

*\*Stock received plain text (no `[whisper]` tag) in `real_human_20`; row shows paired `V1.5+steer − V1.5-mix` across 1 tagged sentence ×20 unseen speakers.*

---

## Responsible Use, Citation & License

- **Scope:** English only. Disclose synthetic speech when publishing outputs. Only clone voices with explicit permission; do not use for impersonation or fraud. Report bugs via [GitHub Issues](https://github.com/Arudchayan/zonos3-mini-vibrant/issues).
- **License:** **Apache-2.0** (this release & Zyphra weights); `Zyphra/ZONOS3` inference runtime is MIT License (© 2026 Zyphra, Inc.). Zero real-human or evaluation audio is redistributed.
- **Additional docs:** [`RELEASE_NOTES.md`](RELEASE_NOTES.md) · [`paper/`](paper/) · [`hf_dataset_card/`](hf_dataset_card/README.md) · [`hf_space_podium/`](hf_space_podium/README.md).

```bibtex
@misc{arudchayan2026zonos3minivibrant,
  title        = {Direct Codec-Token Fine-Tuning and Layer-9 Activation Steering for ZONOS3-Mini on a 4 GB Laptop GPU},
  author       = {Pirabaharan, Arudchayan},
  year         = {2026},
  howpublished = {Systems Technical Report, Preprint v1.5.2},
  url          = {https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant},
  note         = {Built on Zyphra/ZONOS3-Mini. Code: https://github.com/Arudchayan/zonos3-mini-vibrant}
}

@misc{zyphra2026zonos3mini,
  title         = {{ZONOS3-Mini Technical Report}},
  author        = {Gabriel Clark and Sofian Mejjoute and George Close and Beren Millidge},
  year          = {2026},
  eprint        = {2611.16525},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  url           = {https://arxiv.org/abs/2611.16525},
}
```
