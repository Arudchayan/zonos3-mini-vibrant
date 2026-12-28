# ZONOS3-Mini-Vibrant (`v1.5.0` + `steer_v15.gguf`)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![Base Model: Zyphra/ZONOS3-Mini](https://img.shields.io/badge/Base-Zyphra%2FZONOS3--Mini-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Zyphra/ZONOS3-Mini)

**ZONOS3-Mini-Vibrant** (`v1.5.0`) is an Apache-2.0 fine-tune of `Zyphra/ZONOS3-Mini` (886M total / ~100M active) on raw pre-vocoder ZAC-1 codes from `Zyphra/ZONOS3-Small` (61B total / 3.9B active) plus `12.0%` CC-BY-4.0 real human speech (by training rows), paired with a 5-direction activation steering bundle (`steer_v15.gguf`, `25,152` bytes, `L9.attn` / `source_index=19`) and a stdlib-only tag adapter ([`tag_steer_adapter.py`](tag_steer_adapter.py)).

It targets edge / laptop voice agents (Dell G15, `i5-11400H`, `RTX 3050 4 GB`, `zonos3-server` `--batch 1`: `632.71 MiB` backbone GGUF, **`1,107.39 MiB`** full installed stack with `zac-keep2.gguf` + `spk-encoder.gguf` + `steer_v15.gguf`, `~128–143 ms` raw TTFA p50, `0.22–0.26×` RTF p50, zero shared-VRAM spill).

> **Quick links:** **[Technical Report (PDF)](paper/ZONOS3-Mini-Vibrant_Technical_Report.pdf)** · [arXiv LaTeX Source (`paper/`)](paper/) · [Markdown Paper (`PAPER.md`)](PAPER.md) · [Figures (`assets/figures/`)](assets/figures/) · [Standalone Adapter (`tag_steer_adapter.py`)](tag_steer_adapter.py) · [Checksums & Repro](repro/REPRODUCE.md) · [Dataset Card (`hf_dataset_card/`)](hf_dataset_card/README.md) · [Audio Showcase Space (`hf_space_podium/`)](hf_space_podium/README.md)

> **Hugging Face:** [Model (`ArudchayanMAN/ZONOS3-Mini-Vibrant`)](https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant) · [Audio Showcase Space (`zonos3-vibrant-podium`)](https://huggingface.co/spaces/ArudchayanMAN/zonos3-vibrant-podium) · [Dataset (`zonos3-vibrant-zac1`)](https://huggingface.co/datasets/ArudchayanMAN/zonos3-vibrant-zac1) · [Release Notes](RELEASE_NOTES.md)

---

## Release Artifacts

| File | Size | SHA-256 (prefix) | Status |
|---|---:|---|---|
| `v15-q4_0-exp-q8_0-mix.gguf` | `632.71 MiB` (`663,444,480 B`) | `334e47df5232…` | Primary edge GGUF (verified locally) |
| `v15-q8_0.gguf` | `999.34 MiB` (`1,047,882,208 B`) | `1ac3cc188228…` | High-precision Q8_0 GGUF (verified locally) |
| `steering/steer_v15.gguf` | `25,152 B` | `432b18059146…` | 5-direction V1.5-native steering bundle (`L9.attn`, `source_index=19`) |
| `steering/steer_v15_wave3_cal.json` | `2,240 B` | `d6b0ecc0d499…` | Client-side `by_speaker` calibration (`T=0.25`, `dose_scale=1.0`) |
| `tag_steer_adapter.py` | standalone stdlib | see [`repro/SHA256SUMS.txt`](repro/SHA256SUMS.txt) | Inline `[tag]` → `/v2/generate` adapter (zero internal deps) |
| `model.safetensors` | `1,690.26 MiB` | `07d9dfc61484…` | BF16 checkpoint (`params.json` included) |

Full checksums and local paths are in [`repro/SHA256SUMS.txt`](repro/SHA256SUMS.txt).

---

## What Changed vs Stock `Zyphra/ZONOS3-Mini`

1. **Direct ZAC-1 distillation (`$2.451` A100-80GB, `2,400` Full-Muon steps):**
   - `20,414` balanced synthetic examples (`30.71 h`, `272` speakers; `16,304` unique prior to expressive/whisper upsampling of `4,110` rows) from `Zyphra/ZONOS3-Small`, plus `2,783` CC-BY-4.0 real human examples (`216` speakers, `12.0%` share, zero overlap with `real_human_20` eval speakers).
   - `condition_dropout=0.85`, grouped deduplicated validation split, `0` NaN/Inf.
   - Monotonic validation loss: `5.1552` (step 0) → `4.1066` (step 2400, `-1.0486` drop).
2. **V1.5-native 5-direction steering (`steer_v15.gguf`, `L9.attn`, `source_index=19`):**
   - Extracted from `v15-model.safetensors` across `10,741` clips (`263` qualifying speakers with ≥2 neutral clips) on teacher-forced plain text (`tags_stripped_from_text=true`, speaker-centered).
   - Oracle parity verified (`n=5`, `max_abs_diff=0.000359`, `min_cosine_sim=0.99995`).
   - Directions: `delivery.whisper` (split-half cos `0.99662`), `delivery.paralinguistic` (`0.98351`), `delivery.urgent_shout` (`0.88059`), `delivery.irony_warm` (`0.8677`), and `expressive.61b_acting` (orthogonalized against `delivery.whisper`, `0.91608` orthogonalized split-half cos).
3. **Standalone `tag_steer_adapter.py` (`v1.5.0` adapter fixes):**
   - Bare `!` exclamation auto-steering and `delivery.urgent_shout` are opt-in (off by default: `steer_exclamations=False`, `enable_urgent_shout=False`).
   - Fatigue/exhaustion tags (`[tired exhale]`, `[weary exhale]`, `[exhausted sigh]`) route to `delivery.irony_warm`.
   - Removed collinear `0.35 × expressive.61b_acting` co-injection.
   - Enforces `generate.cpp:431,439` CFG invariants (`controls_cfg_scale` only with `speaker_mode="embedding"` and non-empty `controls`, never combined with `speaker_cfg_scale != 1.0`).

---

## Verified Benchmark Results

### 1. Public Benchmarks — Single-Batch Head-to-Head vs 61B Teacher (`1,140/1,140` non-null)

![Single-Batch Head-to-Head vs 61B Teacher](assets/figures/fig2_sota_61b_recovery.svg)

Evaluated with `v15_mix` (`v15-q4_0-exp-q8_0-mix.gguf`), stock `Zyphra/ZONOS3-Mini`, and `Zyphra/ZONOS3-Small` (`q8`, `reference_cfg=1.35` across all 380 prompts, neutral, unsteered, zero oracle tags). EmergentTTS-Eval samples 30 prompts/category (seed `20261227`) across **4 studio reference voices** (`Savannah`, `Imogen`, `Cillian`, `Rupert`; 45 each). All `1,140` clips (`380 × 3`) were scored in a single Modal L4 batch ([`v15_wave35_sota_61b_eval.json`](benchmarks/results/v15_wave35_sota_61b_eval.json), `NULL_CE=0`, `NULL_PQ=0`, `NULL_UTMOSv2=0`, `NULL_UTMOS22=0`).

Primary evidence is the raw paired delta and Wilcoxon `p`-value (Bonferroni `α = 0.00167` across the 30 tested non-WER pairs). `% of 61B Gap Recovered = (v15_mix − stock) / (teacher_61b − stock)` is secondary and reported only where `teacher_61b` improves over `stock` by `≥ 0.002` WER, `≥ 0.005` WeSpk, or `≥ 0.02` MOS/Audiobox.

| Suite (`n`/engine) | Metric | `stock` | `v15_mix` | `teacher_61b` | `% Gap Recovered` | `v15_mix − stock` (95% CI, Wilcoxon `p`) | `v15_mix − teacher_61b` (95% CI, Wilcoxon `p`) |
|---|---|---:|---:|---:|---:|---|---|
| EmergentTTS (`180`) | WER (Whisper-Turbo) ↓ | `0.1196` | `0.1161` | `0.0879` | *(untested)* | `-0.0035` | `+0.0282` |
| EmergentTTS (`180`) | WeSpk ↑ | `0.7883` | `0.8406` | `0.9216` | `39.2%` [35.5, 43.0] | `+0.0522` (`[+0.0471, +0.0574]`, `p=1.874e-29`) | `-0.0811` (`[-0.0901, -0.0721]`, `p=2.734e-31`) |
| EmergentTTS (`180`) | UTMOSv2 ↑ | `3.5584` | `3.6302` | `3.4476` | *(teacher < stock)* | `+0.0718` (`[+0.0197, +0.1232]`, `p=8.091e-03`, n.s.*) | `+0.1826` (`[+0.1184, +0.2446]`, `p=1.167e-06`) |
| EmergentTTS (`180`) | UTMOS22 ↑ | `4.3532` | `4.3693` | `4.3543` | *(Δ `+0.0011` < `0.02`)* | `+0.0162` (`[-0.0136, +0.0484]`, `p=1.807e-01`, n.s.*) | `+0.0151` (`[-0.0086, +0.0366]`, `p=1.519e-01`, n.s.*) |
| EmergentTTS (`180`) | Audiobox CE ↑ | `6.1981` | `6.2849` | `6.2872` | `97.4%` [77.6, 119.0]† | `+0.0868` (`[+0.0533, +0.1265]`, `p=1.094e-07`) | `-0.0023` (`[-0.0192, +0.0155]`, `p=2.206e-01`, n.s.*) |
| EmergentTTS (`180`) | Audiobox PQ ↑ | `7.8418` | `7.9384` | `7.8655` | `n/a (Δ n.s.)` | `+0.0966` (`[+0.0619, +0.1394]`, `p=7.909e-09`) | `+0.0730` (`[+0.0441, +0.1034]`, `p=1.283e-02`, n.s.*) |
| Seed-TTS EN (`200`) | WER (Whisper-Turbo) ↓ | `0.0178` | `0.0164` | `0.0192` | *(61B > stock, worse)* | `-0.0014` | `-0.0028` |
| Seed-TTS EN (`200`) | WeSpk ↑ | `0.6871` | `0.6902` | `0.7395` | `5.9%` | `+0.0031` (`[-0.0046, +0.0111]`, `p=4.370e-01`, n.s.*) | `-0.0492` (`[-0.0571, -0.0406]`, `p=4.026e-22`) |
| Seed-TTS EN (`200`) | UTMOSv2 ↑ | `3.2129` | `3.2867` | `3.0895` | *(teacher < stock)* | `+0.0738` (`[+0.0248, +0.1226]`, `p=2.653e-03`, n.s.*) | `+0.1972` (`[+0.1373, +0.2541]`, `p=4.787e-10`) |
| Seed-TTS EN (`200`) | UTMOS22 ↑ | `4.0534` | `4.1452` | `3.8224` | *(teacher < stock)* | `+0.0918` (`[+0.0532, +0.1298]`, `p=1.471e-04`) | `+0.3228` (`[+0.2695, +0.3744]`, `p=9.849e-25`) |
| Seed-TTS EN (`200`) | Audiobox CE ↑ | `5.5643` | `5.7548` | `5.4572` | *(teacher < stock)* | `+0.1905` (`[+0.1498, +0.2293]`, `p=1.929e-16`) | `+0.2975` (`[+0.2523, +0.3453]`, `p=4.819e-24`) |
| Seed-TTS EN (`200`) | Audiobox PQ ↑ | `6.6651` | `6.9150` | `6.4495` | *(teacher < stock)* | `+0.2499` (`[+0.1678, +0.3263]`, `p=2.962e-09`) | `+0.4655` (`[+0.3869, +0.5452]`, `p=6.151e-21`) |

- `*` Not significant after Bonferroni correction across the 30 tested non-WER pairs (`α = 0.00167`).
- `†` Leave-one-voice-out fragility: omitting `Cillian` drops Audiobox CE recovery from `97.4%` to **`55.8%`** (`110.9%–118.1%` omitting any other voice), whereas WeSpk recovery stays within **`35.1%–50.9%`**.
- **EmergentTTS Audiobox PQ note:** `teacher_61b − stock = +0.0236` (`p=2.116e-01`, n.s.), so a gap-recovery ratio is unstable and omitted.
- **Sensitivity check (`n=177`):** The JSON check excluding 3 duration-flagged Pronunciation items (`em_101`, `em_108`, `em_117`, where `em_101`/`em_108` hit `~29.4 s` caps on Stock and V1.5-mix) covers the **5 non-WER metrics only** (all shift `<= 0.0022`; WER is not recomputed inside that key).
- **Teacher CFG note:** At `reference_cfg=1.35` (applied to all 380 prompts), `teacher_61b` achieves higher Seed-TTS EN `WeSpk` (`+0.0524`, `p=1.889e-20`) while scoring **worse on WER (`0.0192` vs `0.0178` Stock / `0.0164` V1.5-mix)** and lower on MOS/Audiobox — whether this reflects noisy Common Voice reference transfer under elevated CFG is a hypothesis awaiting a `reference_cfg=1.0` ablation.

### 2. Local Edge Reliability Suite (`eval-v1`: 120 Unseen Prompts × 6 Voices, Dell G15 `RTX 3050 4 GB`, `--batch 1`)

![Laptop Edge Speed / Latency Pareto](assets/figures/fig5_edge_pareto.svg)

Unsteered baseline vs V1.5 (`compressor="relaxed"`, `silence_prefill=3`; `tagdec` = default tag decode temperature) and 3-seed steered runs (`steer_v15.gguf` + `steer_v15_wave3_cal.json`, `T=0.25`, `dose_scale=1.0`):

| Run | WER (P / W) | Empty / Tag / Lit | `short_ack` EOS / WeSpk | Locked Whisper | Acoustic Whisper (Diag) | RTF p50 / TTFA raw p50 | Peak RSS / WDDM Ded VRAM |
|---|---:|---|---:|---:|---:|---:|---:|
| `v1_base_stock_p3` | `0.0523 / 0.0523` | `2 / 0 / 17/17` | `4` / `0.5607` | — | — | `0.25× / 137.8 ms` | `855.9 / 371.4 MiB` |
| `v15_mix_s1` (`tagdec`) | `0.0266 / 0.0365` | `0 / 0 / 18/18` | `3` / `0.5732` | `2/5` | — | `0.23× / 133.8 ms` | `817.0 / 371.3 MiB` |
| `v15_mix_t025_s1` (`T=0.25`) | `0.0407 / 0.0365` | `0 / 0 / 18/18` | `2` / `0.5431` | `2/5` | — | `0.26× / 141.6 ms` | `870.5 / 382.7 MiB` |
| `v15_q8_s1` (`q8_0`, `tagdec`) | `0.0274 / 0.0390` | `0 / 0 / 18/18` | `2` / `0.5811` | `3/5` | — | `0.22× / 127.5 ms` | `1,234.6 / 262.7 MiB` |
| `v15_steer_s1` | `0.0365 / 0.0398` | `0 / 0 / 18/18` | `2/18` / `0.5431` | `2/5` | `4/5` | `0.26× / 143.12 ms` | `847.7 / 479.0 MiB` |
| `v15_steer_s2` | `0.0398 / 0.0315` | `0 / 0 / 18/18` | `2/18` / `0.5837` | `2/5` | `3/5` | `0.24× / 134.65 ms` | `832.7 / 357.4 MiB` |
| `v15_steer_s3` | `0.0315 / 0.0315` | `0 / 0 / 18/18` | `3/18` / `0.5618` | `3/5` | `5/5` | `0.22× / 128.25 ms` | `863.8 / 582.1 MiB` |

All three `v15_steer` seeds had `0` empty/silent clips, `0` tag read-alouds, `18/18` literal retention, `0.0` `short_ack` Whisper WER, and `shared_vram_spill=False`.

### 3. Paired Whisper Steering Analysis (`v15_wave3_eval.json`, `840/840` non-null)

- **Confound note:** In `benchmarks/synth_real_human_20.py:128`, `stock` received **plain text with no `[whisper]` tag** (`text_mode="plain"`), and all 20 unseen LibriSpeech speakers read the same single whisper sentence. The valid controlled comparison is **`v15_steer` minus unsteered `v15_mix`** (identical tagged text and seeds, `n=20` paired):
  - `<1 / 1–4 kHz` band ratio: `+5.19 → −3.55 dB` (**`−8.74 dB`**, CI `[−12.94, −4.68]`, lower in `16/20`)
  - WeSpeaker ResNet34: `0.4389 → 0.2141` (**`−0.225`**, CI `[−0.314, −0.144]`, lower in `19/20`)
  - UTMOS22: `2.9449 → 1.6858` (**`−1.259`**, CI `[−1.740, −0.783]`, lower in `17/20`)
  - Integrated LUFS: `−30.84 → −30.65 dB` (`+0.20 dB`, CI `[−4.16, +4.26]`, lower in `9/20`)
- **`real_human_20` (`expressive_sigh`):** `v15_steer` improved over `v15_mix` on UTMOSv2 (`3.4048 → 3.4480`), Audiobox CE (`5.9117 → 5.9284`), and PQ (`7.3099 → 7.3915`), with `wespk 0.7151` (vs `stock 0.7154`).
- **`emergent_tts` (`180` clips, pre-fix run with bare-`!` auto-steering enabled):** `v15_steer` vs `stock` gained WeSpk `+0.0476` (`p=0.0`), UTMOSv2 `+0.0857` (`p=0.00059`), CE `+0.0808` (`p=0.0`), and PQ `+0.0974` (`p=0.0`).

### 4. 24-Card Blind Listening Pilot (`n=24` Cards, `n=1` Listener)

From [`v15_wave3_podium_unblind.json`](benchmarks/results/v15_wave3_podium_unblind.json) (`v1_base_stock_p3` vs `v15_steer_s1` vs `v1_teacher_61b_ceiling`, ties allowed):

- **Mean midrank (1 = best, ties split positions 1–3):** `v1_teacher_61b_ceiling = 1.6875` · **`v15_steer_s1 = 1.7917`** · `v1_base_stock_p3 = 2.5208` *(raw JSON stored 3 all-ties as `1.0` and 3 as `2.0`, yielding `1.4583 / 1.5417 / 2.3333`)*
- **`v15_steer_s1` vs `v1_base_stock_p3`:** **`13–2`** (`9` ties, `binom_p = 0.007385`, 95% CI `[0.60, 0.98]`)
- **`v15_steer_s1` vs `v1_teacher_61b_ceiling`:** **`6–7`** (`11` ties, `binom_p = 1.000000`, 95% CI `[0.19, 0.75]` — **inconclusive**)
- **`v1_base_stock_p3` vs `v1_teacher_61b_ceiling`:** **`1–15`** (`8` ties, `binom_p = 0.000519`)
- **Expressive bucket (`n=10`):** `v15_steer_s1` beat `v1_base_stock_p3` `8–0` (`2` ties, `binom_p = 0.007812`) and was `3–5` vs `teacher_61b` (`2` ties, `binom_p = 0.726562`). Expressive `cue_hit` is unrated (`0/10`).

---

## Limitations

- **Locked automated gates are NOT all green (`overall_passed: false`):**
  - The unsteered comparison (`v15_mix` vs `stock`) passed `4/5` checks, failing aggregate `real_human_20` WeSpk (`0.6143 < 0.667`). However, `stock` received plain text with **no `[whisper]` tag** (`benchmarks/synth_real_human_20.py:128`) and all 20 speakers read one whisper sentence; on the controlled tagged contrast (`v15_steer` vs `v15_mix`), band ratio drops `−8.74 dB` (`16/20`), WeSpk drops `−0.225` (`19/20`), and UTMOS22 drops `−1.259` (`17/20`).
  - All three `v15_steer` seeds failed the locked ITU-R BS.1770 LUFS `whisper_fire` gate (`2/5`, `2/5`, `3/5` vs `>= 4/5`) because K-weighting boosts 1–4 kHz unvoiced whisper energy (even `teacher_61b` triggers positive `dLUFS` on `wyatt_07`). The co-reported acoustic diagnostic passed on `s1` (`4/5`) and `s3` (`5/5`), missed on `s2` (`3/5`).
  - `v15_steer_s1` missed `short_ack_wespk >= 0.55` (`0.5431`), and `v15_steer_s3` missed `short_ack_eos_runaway <= 2/18` (`3/18`) and `peak_dedicated_mib < 500.0` (`582.1 MiB`, `spill=False`).
- **Single-rater blind evaluation:** The 24-card blind pilot reflects **`n_listeners = 1`** on `24` cards, and the expressive `cue_hit` field was left unrated (`10/10` unrated). Community multi-rater validation is invited via the [`hf_space_podium`](hf_space_podium/README.md) Space.
- **Adapter IPv6 regex fix:** In a pre-release `180`-prompt EmergentTTS dry-run, prompt `em_101` matched `_TAG_RE` on an IPv6 address literal (`[2001:0db8:85a3::8a2e:0370:7334]`) and triggered `expressive.61b_acting: 0.85`. The shipped [`tag_steer_adapter.py`](tag_steer_adapter.py) now masks `https?://` URLs with equal-length spaces and rejects colon/digit/bracket literals (`0/180` triggers on EmergentTTS), though generic plain-text alpha brackets (e.g., `[abc]`, `[Note]`) still match `expressive.61b_acting`.
- **VRAM growth on Windows WDDM:** Toggling `VOICEAI_NO_STREAM_REUSE=1` on `sweep36` yielded `peak_dedicated_mib_diff = 0.0 MiB` (`672.8 MiB` in both arms, `peak_shared_mib = 26.0 MiB`, `spill=False`). `delta_vram_mib` dropped `-75.0 MiB` (`758 → 683 MiB`) and `rtf_p50` moved `0.29 → 0.26`.

---

## Quickstart

### 1. Run `zonos3-server` with `steer_v15.gguf`

Using the `Zyphra/ZONOS3` `servers/ggml` server (alongside stock `zac-keep2.gguf` and `spk-encoder.gguf` from `Zyphra/ZONOS3-Mini`):

```bash
zonos3-server \
  --backbone v15-q4_0-exp-q8_0-mix.gguf \
  --codec zac-keep2.gguf \
  --spk-encoder spk-encoder.gguf \
  --steer steering/steer_v15.gguf \
  --host 127.0.0.1 --port 1919 \
  --batch 1
```

### 2. Apply Inline `[tag]` Steering via Standalone `tag_steer_adapter.py`

```python
import json
from tag_steer_adapter import apply_tag_steering

with open("steering/steer_v15_wave3_cal.json", encoding="utf-8") as f:
    cal = json.load(f)

payload = {
    "text": "[whisper] Easy now, keep your voice low.",
    "speaker_mode": "embedding",
    "speaker_embedding_id": "Wyatt_en-American_M_1",
    "temperature": 0.25,
}
req = apply_tag_steering(
    payload,
    speaker="Wyatt_en-American_M_1",
    calibration=cal,
)
# req["controls"] -> {"delivery.whisper": 1.25}, req["steer_hold"] -> 1.0
```

Run the built-in self-test (stdlib only):

```bash
python tag_steer_adapter.py
# Expected: tag_steer_adapter self-test OK
```

---

## Attribution & License

- **Student Base Model:** [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini) (Apache-2.0)
- **Teacher Model:** [`Zyphra/ZONOS3-Small`](https://huggingface.co/Zyphra/ZONOS3-Small) (Apache-2.0)
- **Inference Runtime:** [`Zyphra/ZONOS3`](https://github.com/Zyphra/ZONOS3) (MIT License, Copyright (c) 2026 Zyphra, Inc.)
- **Finetuning Scaffold:** [`Zyphra/ZONOS3_finetuning`](https://github.com/Zyphra/ZONOS3_finetuning) (Apache-2.0)
- **Real Human Training Subset (not redistributed):** `mythicinfinity/libritts_r` and `MikhailT/hifi-tts` (CC-BY-4.0)
- **This Release:** Apache-2.0. Evaluation datasets (`EmergentTTS-Eval`, `Seed-TTS-eval`, LibriSpeech `test.clean`) are **not** redistributed.

### Citation

Please cite the Zyphra ZONOS3-Mini technical report:

```bibtex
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
