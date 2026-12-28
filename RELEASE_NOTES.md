# ZONOS3-Mini-Vibrant `v1.5.0` — Release Notes

**Apache-2.0 expressive fine-tune of `Zyphra/ZONOS3-Mini` (886M / ~100M active) + V1.5-native 5-direction Layer-9 steering bundle (`steer_v15.gguf`) + standalone `tag_steer_adapter.py`.**

- **Listen (24 prerecorded side-by-side clips, synthetic default voices):** [`ArudchayanMAN/zonos3-vibrant-podium`](https://huggingface.co/spaces/ArudchayanMAN/zonos3-vibrant-podium)
- **Model files (`v15-q4_0-exp-q8_0-mix.gguf`, `v15-q8_0.gguf`, `steer_v15.gguf`, BF16):** [`ArudchayanMAN/ZONOS3-Mini-Vibrant`](https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant)
- **Scrubbed synthetic dataset (16,304 unique ZAC-1 rows):** [`ArudchayanMAN/zonos3-vibrant-zac1`](https://huggingface.co/datasets/ArudchayanMAN/zonos3-vibrant-zac1)
- **Systems Technical Report (13-page PDF & arXiv tarball):** attached to this release (`ZONOS3-Mini-Vibrant_Technical_Report.pdf`, `arxiv_submission.tar.gz`)

---

## Highlights (Desk-Review & Release-Review Revised)

- **P0 Quickstart & Adapter Fixes:**
  - Fixed `tag_steer_adapter.py` (`SHA-256: 9b0260deb222...`) to unwrap the shipped `steer_v15_wave3_cal.json` `calibrations` wrapper directly (and raise `ValueError` on malformed calibration mappings instead of silently falling back to defaults). Verified **0/30 mismatches** across all 6 voices × 5 directions, including `Wyatt_en-American_M_1` whisper `== 1.25`.
  - Fixed README/REPRODUCE launch commands to match upstream `Zyphra/ZONOS3` (`77a3baf`) positional CLI syntax (`zonos3-server <model.gguf> --zac ... --spk-encoder ... --steer ... --tts-default-voices-dir ...`), added `GET /v2/speakers` + `POST /v2/generate` runnable Python example, and verified end-to-end offline WAV output (`HTTP 200`, `44.1 kHz` mono, `3.40 s`, non-silent RMS).
  - Added `repro/HF_SNAPSHOT_SHA256SUMS.txt`, stdlib-only `repro/replay_results.py`, and fixed `repro/VERIFY_CHECKSUMS.py` (`ROOT_DIR` + fail when `ok == 0`).
- **Measured Results (`V1.5-mix` vs. Stock Mini vs. `61B/3.9B` Teacher at `reference_cfg=1.35`):**
  - **EmergentTTS-Eval sample (`n=180`, 4 studio reference voices):** WeSpeaker `0.7883 → 0.8406` (`+0.0522`, `p=1.87e-29`; `39.2%` of teacher gap, CI `[35.5%, 43.0%]`), model-predicted Audiobox CE `6.1981 → 6.2849` (`+0.0868`, `p=1.09e-07`; `97.4%` of gap, CI `[77.6%, 119.0%]`, drops to `55.8%` omitting `Cillian`).
  - **Seed-TTS-eval EN (`n=200`):** WER `0.0178 → 0.0164` (teacher is higher/worse at `0.0192`); UTMOS22 (`+0.0918`, `p=1.47e-04`), Audiobox CE (`+0.1905`, `p=1.93e-16`), and PQ (`+0.2499`, `p=2.96e-09`) improve over Stock. Both student-vs-stock UTMOSv2 gains (`p=0.0081`, `0.0027`) do **not** survive Bonferroni correction across 30 tested non-WER pairs (`α=0.00167`).
  - **Paired whisper steering (`real_human_20`, 1 tagged sentence ×20 unseen speakers; Stock received plain text):** `V1.5+steer` vs. unsteered `V1.5-mix` lowers the `<1 / 1–4 kHz` band ratio by **`−8.74 dB`** (`16/20`), WeSpeaker by **`−0.225`** (`19/20`), and UTMOS22 by **`−1.259`** (`17/20`), with LUFS `+0.20 dB`.
  - **24-card blind listening pilot (`n=1` author-rater, `cue_hit=0/10` unrated):** conventional midranks `1.6875` (Teacher), `1.7917` (V1.5+steer), `2.5208` (Stock). Beats Stock `13–2` (`p=0.0074`); vs. Teacher `6–7` (`11` ties, `p=1.00`, CI `[0.19, 0.75]`, inconclusive).
  - **Edge performance & reliability (`eval-v1`: 120 prompts total across 6 voices per seed, RTX 3050 4 GB, custom `zonos3-lean`):** `0.22–0.26×` RTF p50, `128–143 ms` raw TTFA p50, **`0/3` strict combined gate passes** (see Known Limitations).

---

## Checksums (HF Snapshot Manifest — `repro/HF_SNAPSHOT_SHA256SUMS.txt`)

| File | Size | SHA-256 |
|---|---:|---|
| `v15-q4_0-exp-q8_0-mix.gguf` | `663,444,480 B` (`632.71 MiB`) | `334e47df523239c0d859bb65cef6d64abfbf28caee4bcf85ce2e777ab93eb3bb` |
| `v15-q8_0.gguf` *(optional)* | `1,047,882,208 B` (`999.34 MiB`) | `1ac3cc188228ef8a0c86daf4673f77395e2dacbf7b4ea3a00782cc3b98903d68` |
| `steering/steer_v15.gguf` | `25,152 B` | `432b180591463d15586f2c4151971a5d6b984f477e47f6e5c0f152175be0043b` |
| `steering/steer_v15_wave3_cal.json` | `2,240 B` | `d6b0ecc0d499d792ad837a71f0479e7af800022c85b2d2097a16178b17ce65da` |
| `tag_steer_adapter.py` | `13,000 B` | `9b0260deb222a88682a4950dfcd2f0e68d7e2ef1bcdf85d52c0063503c8206c2` |
| `model.safetensors` *(optional BF16)* | `1,772,365,440 B` (`1,690.26 MiB`) | `07d9dfc614843479bede2bada44e69d713c333aebab0b47441fd7f3e476777cb` |
| `params.json` *(optional BF16)* | `2,898 B` | `f0f1f81dcc52e694af2fd220d96e736955797241179bd9b792cca913259af023` |

*(Required upstream companions from `Zyphra/ZONOS3-Mini`: `zac-keep2.gguf` `431.37 MiB` + `spk-encoder.gguf` `43.28 MiB`; total required file payload = `1,107.4 MiB` / `1.08 GiB`.)*

---

## Known Limitations

- **`0/3` strict reliability gate passes:** All three `eval-v1` seeds missed the locked ITU-R BS.1770-4 K-weighted LUFS whisper threshold (`2/5`, `2/5`, `3/5`); `s1` missed `short_ack` WeSpk (`0.5431` vs `0.55`); `s3` missed `short_ack` EOS duration (`3/18` vs `≤2/18`) and peak VRAM (`582.1 MiB` vs `<500 MiB`, no spill).
- **Whisper speaker-similarity drop:** Steering drops WeSpeaker by `−0.225` and UTMOS22 by `−1.259` on the single-sentence `real_human_20` test; whether listeners prefer that tradeoff requires multi-rater evaluation.
- **Single-rater pilot (`n=1`, `cue_hit=0/10` unrated)** and **English-only evaluation**.
- **Teacher `reference_cfg=1.35`** was uniform across all 380 public-subset prompts and not ablated at `1.0`.
- **Standalone vs. production adapter:** `tag_steer_adapter.py` masks URLs (`0/180` triggers on EmergentTTS) but still falls back to `expressive.61b_acting` on unrecognized alphabetic brackets (e.g., `[Note]`).

---

## Acknowledgments & Citation

Built on `Zyphra/ZONOS3-Mini` & `Zyphra/ZONOS3-Small` (Apache-2.0) and `Zyphra/ZONOS3` runtime (MIT, © 2026 Zyphra, Inc.) by **Gabriel Clark, Sofian Mejjoute, George Close, and Beren Millidge** ([arXiv:2611.16525](https://arxiv.org/abs/2611.16525)).
