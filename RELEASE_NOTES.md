# ZONOS3-Mini-Vibrant `v1.5.0` — Release Notes

**Release type:** Open Apache-2.0 expressive distillation + V1.5-native 5-direction steering bundle (`steer_v15.gguf`) + standalone `tag_steer_adapter.py` + reproducible evaluation package.
**Date:** 2026-12-27

> **Release status note:** All release artifacts are staged locally under `release/` and `<MODEL_DIR>/distill/` (workstation path `E:\C-overflow\voiceai-bench\models\zonos3-mini\distill\`). Nothing has been pushed or uploaded automatically.

---

## Highlights

- **Distilled directly in ZAC-1 token space (`$2.451` A100-80GB, `2,400` Full-Muon steps):**
  - Trained `Zyphra/ZONOS3-Mini` on `20,414` balanced synthetic examples (`30.71 h`, `272` speakers; `16,304` unique prior to upsampling `4,110` expressive/whisper rows) from `Zyphra/ZONOS3-Small` (61B MoE teacher) plus `2,783` CC-BY-4.0 real human examples (`216` speakers, `12.0%` share).
  - Monotonic validation loss: `5.1552 → 4.1066` (`-1.0486` drop, `0` NaN/Inf).
- **Public Benchmarks vs 61B Teacher (`1,140/1,140` non-null single-batch Modal L4 scoring):**
  - **EmergentTTS-Eval (`n=180`):** `v15_mix` recovers **`39.23%`** of the `61B Teacher` WeSpk gap (`0.7883 → 0.8406` vs `0.9216`, `+0.0522`, `p=1.874e-29`), **`97.42%`** of the Audiobox CE gap (`6.1981 → 6.2849` vs `6.2872`, `p=1.094e-07`), **`11.04%`** of the WER gap (`0.1196 → 0.1161` vs `0.0879`), and exceeds `teacher_61b` on UTMOSv2 (`3.6302` vs `3.4476`, `p=1.167e-06`) and Audiobox PQ (`7.9384` vs `7.8655`, `+0.0730`, `p=1.283e-02`).
  - **Seed-TTS-eval EN (`n=200`):** `v15_mix` improves over `stock` on WER (`0.0178 → 0.0164`), WeSpk (`0.6871 → 0.6902`, `p=0.437`), UTMOSv2 (`3.2129 → 3.2867`, `p=2.653e-03`), UTMOS22 (`4.0534 → 4.1452`, `p=1.471e-04`), Audiobox CE (`5.5643 → 5.7548`, `p=1.929e-16`), and PQ (`6.6651 → 6.9150`, `p=2.962e-09`).
- **Zero-rebuild V1.5-native 5-direction steering (`steer_v15.gguf`, `25,152` bytes):**
  - Extracted at `L9.attn` (`source_index=19`, plain-text teacher-forced, speaker-centered; oracle parity `max_abs_diff=0.000359`, `min_cosine_sim=0.99995`).
  - Transfers zero-shot to 20 unseen real human voices (`real_human_20` `expressive_whisper` `Δtilt` vs `neutral`: `stock -1.20 dB` → `v15_mix -9.46 dB` → **`v15_steer -18.20 dB`**).
- **24-Card Blind Listening Pilot (`n=24` cards, `n=1` listener):**
  - Mean rank (1 = best): `teacher_61b = 1.4583`, **`v15_steer_s1 = 1.5417`**, `v1_base_stock_p3 = 2.3333`.
  - `v15_steer_s1` beats `v1_base_stock_p3` **`13–2`** (`9` ties, `binom_p = 0.007385`) and showed no statistically significant difference vs `teacher_61b` in this underpowered single-rater sample (**`6–7`**, `11` ties, `binom_p = 1.000000`, Clopper-Pearson 95% CI `[0.19, 0.75]`; inconclusive for equivalence).
- **Laptop-ready edge footprint (`Dell G15`, `RTX 3050 4 GB`, `--batch 1`):**
  - `v15-q4_0-exp-q8_0-mix.gguf` (`632.71 MiB`), `0.22–0.26×` RTF p50, `128.25–143.12 ms` raw TTFA p50, `832.7–863.8 MiB` peak RSS, `357.4–582.1 MiB` WDDM dedicated VRAM, `shared_vram_spill = False`.

---

## Changelog

### v1.5.0 — Adapter Fixes, VRAM A/B & 61B Comparison
- Fixed `tag_steer_adapter.py` (standalone copy at [`release/hf_v1/tag_steer_adapter.py`](../hf_v1/tag_steer_adapter.py)):
  - Made bare `!` auto-steering and `delivery.urgent_shout` opt-in (`steer_exclamations=False`, `enable_urgent_shout=False`).
  - Routed `[tired exhale]`, `[weary exhale]`, and `[exhausted sigh]` to `delivery.irony_warm`.
  - Removed collinear `0.35 × expressive.61b_acting` co-injection.
  - Verified `0/180` bare `!` triggers on EmergentTTS dry-run (the EmergentTTS prompt `em_101` IPv6 literal caught in the dry-run is now excluded by the URL-masking regex in shipped `tag_steer_adapter.py`, giving `0/180` total triggers; generic plain-text alpha brackets like `[abc]` or `[Note]` still match `expressive.61b_acting`).
- Ran `VOICEAI_NO_STREAM_REUSE` A/B on `sweep36` (`benchmarks/results/wave35_vram_ab.json`): `peak_dedicated_mib_diff = 0.0 MiB` (`672.8 MiB` in both arms, `peak_shared_mib = 26.0 MiB`, `spill=False`), `delta_vram_mib_diff = -75.0 MiB`, `rtf_p50: 0.29 → 0.26`.
- Synthesized `380/380` neutral apples-to-apples `61B Teacher` WAVs on HF H200 (`$0.6503`) and scored `1,140` clips (`380 × 3`) in a single Modal L4 batch (`$0.4949`).

### Steering Integration & 3-Seed Reliability Eval
- Wired `--steer-gguf`, `--steer-mode {legacy,tag_v15}`, `--steer-dose-scale`, `--steer-calibration` into `benchmarks/bench_eval_v1.py`.
- Locked `steer_v15_wave3_cal.json` (`T=0.25`, `dose_scale=1.0`, per-speaker whisper doses).
- Scored `840/840` non-null Modal L4 clips (`$0.4168`, `v15_wave3_eval.json`) and built the 24-card blind deck.

### V1.5 — Balanced ZAC-1 + Real-Human Mix & Full-Muon Distillation
- Added ITN-aware adversarial QC (`13.69% → 56.62%` yield), `short_ack` post-gap babble filter (`935` rejected), neutral-anchor swapping (`11,330` swaps), and `12.0%` CC-BY-4.0 real human mix (`LibriTTS-R` + `HiFi-TTS`).
- Fixed `audiobox_aesthetics` tensor key (`"wav"` → `"path"`) and removed masked pip error handling.

---

## Checksums (Local Verified Artifacts)

| File | Size | SHA-256 |
|---|---:|---|
| `v15-q4_0-exp-q8_0-mix.gguf` | `663,444,480` B (`632.71 MiB`) | `334e47df523239c0d859bb65cef6d64abfbf28caee4bcf85ce2e777ab93eb3bb` |
| `v15-q8_0.gguf` | `1,047,882,208` B (`999.34 MiB`) | `1ac3cc188228ef8a0c86daf4673f77395e2dacbf7b4ea3a00782cc3b98903d68` |
| `steer_v15.gguf` | `25,152` B | `432b180591463d15586f2c4151971a5d6b984f477e47f6e5c0f152175be0043b` |
| `steer_v15_wave3_cal.json` | `2,240` B | `d6b0ecc0d499d792ad837a71f0479e7af800022c85b2d2097a16178b17ce65da` |
| `v15-model.safetensors` *(remote volume only)* | `1,690.26 MiB` | `07d9dfc614843479bede2bada44e69d713c333aebab0b47441fd7f3e476777cb` |

---

## Known Issues & Limitations

- **Strict locked gates:** The unsteered comparison (`v15_mix` vs `stock`) passed `4/5` (aggregate `real_human_20` WeSpk `0.6143 < 0.667`, driven by genuine unvoiced whisper on `expressive_whisper`). All three `v15_steer` seeds missed the locked ITU-R BS.1770 LUFS `whisper_fire` threshold (`2/5`, `2/5`, `3/5`); the co-reported acoustic diagnostic passed on `s1` (`4/5`) and `s3` (`5/5`), missed on `s2` (`3/5`). `s1` missed `short_ack_wespk >= 0.55` (`0.5431`), and `s3` missed `short_ack_eos_runaway <= 2/18` (`3/18`) and `peak_dedicated_mib < 500.0` (`582.1 MiB`, `spill=False`).
- **Blind listening sample size:** The 24-card blind pilot has **`n_listeners = 1`** (`24` cards), with expressive `cue_hit` unrated (`10/10` unrated). Community multi-rater validation is open via the Hugging Face Space (`release/hf_space_podium/`).
- **PQ gap-recovery ratio omitted:** On EmergentTTS Audiobox PQ, `teacher_61b − stock = +0.0236` (`+0.0237` from rounded means, `p=0.212`, n.s.), so any gap-recovery percentage is unstable. Report the direct delta instead (`v15_mix − teacher_61b = +0.0730`, `p=1.283e-02`).
- **Teacher CFG across all 380 prompts:** `teacher_61b` ran at `reference_cfg=1.35` across the entire 380-clip batch (not ablated at `1.0`), which likely clones noisier Common Voice prompt acoustics more strongly than `v15_mix`'s cleaner prior.
- **IPv6 bracket regex (fixed in shipped adapter):** An earlier dry-run caught EmergentTTS prompt `em_101` (`[2001:0db8:...]`) matching the original `_TAG_RE`; shipped `tag_steer_adapter.py` now masks URLs and rejects colon/digit/bracket literals (`0/180` on EmergentTTS), though generic plain-text alpha brackets (e.g., `[abc]`, `[Note]`) still match `expressive.61b_acting`.

---

## Acknowledgments

This work builds directly on Zyphra's open-weight releases and tooling:
- **`Zyphra/ZONOS3-Mini`** & **`Zyphra/ZONOS3-Small`** (Apache-2.0)
- **`Zyphra/ZONOS3`** runtime (`servers/ggml`, `tools/convert_gguf.py`, MIT License, Copyright (c) 2026 Zyphra, Inc.)
- **`Zyphra/ZONOS3_finetuning`** (Apache-2.0)
- ZONOS3-Mini Technical Report authors: **Gabriel Clark, Sofian Mejjoute, George Close, and Beren Millidge** ([arXiv:2611.16525](https://arxiv.org/abs/2611.16525))
- CC-BY-4.0 real human training sources (referenced upstream, not redistributed): **LibriTTS-R** (`mythicinfinity/libritts_r`) and **HiFi-TTS** (`MikhailT/hifi-tts`).
