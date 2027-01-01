# ZONOS3-Mini-Vibrant (V1.5 weights, report v1.5.4)

> **Independent release.** ZONOS3-Mini-Vibrant is an unofficial, community fine-tune of `Zyphra/ZONOS3-Mini`. It is not affiliated with, sponsored by, or endorsed by Zyphra, Inc. Upstream weights are Apache-2.0; the `Zyphra/ZONOS3` inference runtime is MIT-licensed (© 2026 Zyphra, Inc.).

**ZONOS3-Mini-Vibrant** is an Apache-2.0 English text-to-speech fine-tune of [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini) (886M total / ~100M active) trained on raw ZAC-1 tokens from [`Zyphra/ZONOS3-Small`](https://huggingface.co/Zyphra/ZONOS3-Small) (61B / 3.9B active teacher) plus `12.0%` CC-BY-4.0 real human speech, with optional Layer-9 steering controls for whispers, sighs, and other delivery cues.

**[▶ Hear 24 comparisons](https://huggingface.co/spaces/ArudchayanMAN/zonos3-vibrant-podium)** · **[Download models on HF](https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant)** · **[First playable WAV](#quickstart--first-playable-wav)** · **[Read PDF report](paper/ZONOS3-Mini-Vibrant_Technical_Report.pdf)**

**Technical report** · [Direct Codec-Token Distillation and Activation Steering for Resource-Constrained Text-to-Speech](PAPER.md)

> **Showcase note.** The 24 prerecorded comparisons use synthetic default voices and include failure cases. The original seed-1 deck predates the adapter fixes. Card 01 uses a regenerated Vibrant clip with seed 4. The showcase is separate from the matched experiments.

On an RTX 3050 Laptop (4 GB VRAM, custom `zonos3-lean` build, `--batch 1`), median latency across 3 runs was **0.22–0.26× RTF** and **128–143 ms raw TTFA** (no shared-VRAM spill). **All 3 historical deployment runs missed at least one automated reliability target (`0/3` combined passes)**, and whisper steering reduces speaker similarity.

---

## Choose Your Files

The mixed backbone is **`632.71 MiB`**, and the full required edge file payload (with upstream `zac-keep2.gguf` and `spk-encoder.gguf`) is **`1,107.4 MiB` (`1.08 GiB`)** before the server binary and voice files. Most users need only **one** backbone.

| Goal | Recommended download | Notes |
|---|---|---|
| **Listen** | [Audio Showcase Space](https://huggingface.co/spaces/ArudchayanMAN/zonos3-vibrant-podium) | No setup; 24 prompts (72 prerecorded clips) |
| **Run locally** | [`v15-q4_0-exp-q8_0-mix.gguf`](https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant/blob/main/v15-q4_0-exp-q8_0-mix.gguf) + [`steer_v15.gguf`](https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant/blob/main/steering/steer_v15.gguf) + [`steer_v15_wave3_cal.json`](steer_v15_wave3_cal.json) + [`tag_steer_adapter.py`](tag_steer_adapter.py) | `632.71 MiB` + `474.65 MiB` upstream companions from [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini) |
| **Experimental L7 whisper** | [`steer_v15_L7.gguf`](https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant/blob/main/steering/steer_v15_L7.gguf) *(in place of `steer_v15.gguf`)* | `23,456 B`; `L7.attn` (`src=15`, dose `0.75`); see separate snippet below |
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

**Experimental L7 whisper example (separate from default L9 calibration above):** restart `zonos3-server` with `--steer steering/steer_v15_L7.gguf` (`L7.attn`, `source_index=15`) and send the raw dose directly (do **not** apply the L9 `steer_v15_wave3_cal.json` table to L7):

```python
l7_payload = {
    "text": "[whisper] The train arrived right on schedule beneath a pale winter sky.",
    "language": "en_us",
    "speaker_embedding_id": spk_id,
    "speaker_mode": "embedding",
    "temperature": 0.25,
    "controls": {"delivery.whisper": 0.75},
    "steer_hold": 1.0,
    "stream": False,
    "format": "wav",
    "seed": 1,
}
```

*(Verified offline on `Zyphra/ZONOS3` `77a3baf`: HTTP 200, RIFF/WAV `44.1 kHz` mono 16-bit, `3.40 s`, neutral RMS `0.0897`, whisper RMS `0.0311`. Timing benchmarks in the report used our custom `zonos3-lean` build; see [`repro/REPRODUCE.md`](repro/REPRODUCE.md).)*

---

## Known Limitations

- **`0/3` combined reliability gate passes (`eval-v1`: 120 prompts total across 6 voices per seed):** Every seed failed the locked ITU-R BS.1770-4 K-weighted LUFS whisper check (`2/5`, `2/5`, `3/5`); `s1` missed `short_ack` WeSpeaker (`0.5431` vs `0.55`); `s3` missed `short_ack` EOS duration (`3/18` vs `≤2/18`) and dedicated VRAM (`582.1 MiB` vs `<500 MiB`, no spill).
- **Unsteered Gate A also failed (`v15_wave3_gate.json`):** the unsteered `V1.5-mix` gate reports `overall_passed = false` because `real_human_20` WeSpeaker is `0.6143` against the locked `>= 0.667` threshold (Stock `0.6768`). Stock received plain text without a `[whisper]` tag on that test (disclosed confound), but the gate result itself is a fail.
- **Speaker similarity in the tagged whisper comparison.** On `real_human_20` (1 tagged sentence ×20 speakers), `V1.5+steer` vs unsteered `V1.5-mix` drops the `<1 / 1–4 kHz` band ratio by `−8.74 dB` (`16/20`), **WeSpeaker by `−0.225` (`19/20`)**, and **UTMOS22 by `−1.259` (`17/20`)**. Whether listeners prefer that tradeoff requires perceptual validation.
- **Teacher guidance.** In the matched rerun on 200 Seed-TTS EN items, lowering reference CFG from 1.35 to 1.0 changed corpus WER from 1.87% to 1.55% (−0.32 percentage points, 95% paired interval [−0.80, +0.09]). WeSpeaker fell by 0.018 while UTMOS22 and both Audiobox predictions rose. The paired WER result establishes neither improvement nor equivalence.
- **Whisper steering.** The interaction in estimated voiced fraction was −0.271 across 47 complete items (95% speaker-bootstrap interval [−0.392, −0.134]). Seven of 816 clips had no active frames. After peak scaling, the estimate was −0.244 across 48 items. This measures acoustic periodicity.
- **Memory and timing.** The saved Vulkan log tail shows tracked device allocations returning to 188.34 MiB after transient buffers are freed. WDDM peaks of 582 to 673 MiB across runs are consistent with driver retention, but other runtime allocations or leaks cannot be ruled out. These tests measure synthesis in isolation. They do not establish conversational latency or concurrent ASR performance. Across 120 requests per seed, the 95th percentiles of raw time to first audio were 193.75, 180.05 and 181.36 ms for seeds 1 to 3. Corresponding real-time factors were 0.372, 0.374 and 0.363 (linear interpolation).
- **Standalone vs. production adapter:** `tag_steer_adapter.py` masks URLs (`0/180` triggers on EmergentTTS) but falls back to `expressive.61b_acting` on unknown alphabetic brackets (e.g. `[Note]`).

---

## Reproducibility (Clean Checkout, Zero Private Deps)

```bash
python tag_steer_adapter.py                                  # regex + controls self-test
python repro/replay_results.py                               # replay saved metrics and gates
python benchmarks/generate_release_figures.py                # regenerate assets/figures/fig*.svg
python repro/VERIFY_CHECKSUMS.py --sums repro/HF_SNAPSHOT_SHA256SUMS.txt --model-root . --allow-missing
```

Offline test suite (public dependencies; tests needing private workstation data/modules report `SKIPPED`):

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q
python repro/v15_experiments.py
```

[Evidence audit](repro/V15_AUDIT.md) · [Reproduction guide](repro/REPRODUCE.md)

See **[`repro/REPRODUCE.md`](repro/REPRODUCE.md)** for full HF snapshot verification, `zonos3-lean` timing flags, and which historical training/evaluation scripts require external dependencies or non-redistributed CC-BY-4.0 datasets.

---

## Summary Results

[Report v1.5.4 and numeric results](https://github.com/Arudchayan/zonos3-mini-vibrant/releases/tag/v1.5.4) · [Experiment methods](repro/V15_EXPERIMENTS.md)

**Codec control.** Both 500-step pilots scored the same 674 validation clips. The direct checkpoint had lower loss on direct targets and the re-encoded checkpoint had lower loss on re-encoded targets. This reversal limits the interpretation of the original loss curves.

**Matched checkpoint comparison.** With steering off, V1.5 made 130 word errors versus 166 for Stock across 3,920 words (3.32% versus 4.23%). Two short replies accounted for 27 of the 36 fewer errors. The 95% interval for the WER difference was −2.34 to +0.13 percentage points. WeSpeaker fell by 0.035 [−0.060, −0.013]. All four predicted-quality intervals included zero. See the [400-pair study](repro/V15_EXPERIMENTS.md).

**Historical benchmarks.** The following table uses earlier runs. The CFG 1.0 teacher rows came from a separate follow-up. For the matched rerun, see Teacher guidance above. Full tables and figures are in **[`PAPER.md`](PAPER.md)** and **[`paper/ZONOS3-Mini-Vibrant_Technical_Report.pdf`](paper/ZONOS3-Mini-Vibrant_Technical_Report.pdf)**. Public subsets evaluate **unsteered `V1.5-mix`** (single Modal L4 batch, teacher at `reference_cfg=1.35`; Bonferroni `α = 0.00167` across 30 tested non-WER pairs). The public results compare configured systems. The manifest matches item IDs, source texts and seeds for all 380 Stock and V1.5 pairs. The generator sets different adapter text modes, but the custom helper sends the supplied text subject to optional trailing-pause removal. Both arms share a temperature argument and three prefill frames in the script. The manifest omits resolved settings. The four studio voices overlap the training pool and each receives distinct prompts. These comparisons cannot isolate the weights or establish performance on new speakers. We use a subset of EmergentTTS-Eval prompts with our own metrics, omitting its model-as-judge protocol.

| Suite (`n`/engine) | Metric | Stock | V1.5-mix | 61B Teacher |
|---|---|---:|---:|---:|
| EmergentTTS (`180`, 4 studio voices) | WeSpeaker ↑ | `0.7883` | `0.8406` | `0.9216` |
| EmergentTTS (`180`, 4 studio voices) | Audiobox CE ↑ | `6.1981` | `6.2849` | `6.2872` |
| EmergentTTS (`180`, 4 studio voices) | WER ↓ | `0.1196` | `0.1161` | `0.0879` |
| Seed-TTS (`200`) | WER ↓ (`1.35`) | `0.0178` | `0.0164` | `0.0192` |
| Seed-TTS (`200`) | WER ↓ (`1.0`) | `0.0178` | `0.0164` | `0.0164` |
| Seed-TTS (`200`) | CE / PQ (`1.35`) | `5.56/6.67` | `5.75/6.92` | `5.46/6.45` |
| Seed-TTS (`200`) | CE / PQ (`1.0`) | `5.56/6.67` | `5.75/6.92` | `5.57/6.63` |

*Notes: On EmergentTTS, model-predicted Audiobox CE improves by `+0.0868` (`p=1.09e-07`; `97.4%` gap recovery, bootstrap 95% CI `[77.6%, 119.0%]`, dropping to `55.8%` omitting `Cillian` — do not equate with human acting quality). WeSpeaker improves by `+0.0522` (`p=1.87e-29`; `39.2%`, CI `[35.4%, 42.9%]`). Neither student-vs-stock UTMOSv2 gain (`p=0.0081`, `0.0027`) survives Bonferroni correction. The `n=177` sensitivity check (`≤ 0.0022`) covers the 5 non-WER metrics only.*

| Reliability | Stock | V1.5+steer | 61B Teacher |
|---|---:|---:|---:|
| `rh20` whisper band / WeSpk (`V1.5-mix` vs `+steer`)* | plain text | `−8.74 dB` / `−0.225` | — |
| `eval-v1` RTF / TTFA p50 (3 seeds, `0/3` pass) | `0.25× / 138 ms` | `0.22–0.26× / 128–143 ms` | H200 only |

*\*Stock received plain text (no `[whisper]` tag) in `real_human_20`; row shows paired `V1.5+steer − V1.5-mix` across 1 tagged sentence ×20 speakers.*

---

## Responsible Use, Citation & License

- **Scope:** English only. Disclose synthetic speech when publishing outputs. Only clone voices with explicit permission; do not use for impersonation or fraud. Report bugs via [GitHub Issues](https://github.com/Arudchayan/zonos3-mini-vibrant/issues).
- **License:** **Apache-2.0** (this release & Zyphra weights); `Zyphra/ZONOS3` inference runtime is MIT License (© 2026 Zyphra, Inc.). Zero real-human or evaluation audio is redistributed.
- **Additional docs:** [`RELEASE_NOTES.md`](RELEASE_NOTES.md) · [`paper/`](paper/) · [`hf_dataset_card/`](hf_dataset_card/README.md) · [`hf_space_podium/`](hf_space_podium/README.md).

```bibtex
@misc{arudchayan2027zonos3minivibrant,
  title        = {Direct Codec-Token Distillation and Activation Steering for Resource-Constrained Text-to-Speech},
  author       = {Pirabaharan, Arudchayan},
  year         = {2027},
  howpublished = {Systems Technical Report, Preprint v1.5.4},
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
