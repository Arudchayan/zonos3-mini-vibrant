# ZONOS3-Mini-Vibrant `v1.5.1` — Preprint & Reproducibility Freeze

**Immutable patch release freezing the final factual manuscript edits, `CITATION.cff`, and clean-checkout reproducibility tools.** *(Prior `v1.5.0` tag is preserved unchanged.)*

- **Author:** Arudchayan Pirabaharan (`Pirabaharan, Arudchayan` in BibTeX / `CITATION.cff`)
- **Listen (24 prerecorded side-by-side clips, synthetic default voices):** [`ArudchayanMAN/zonos3-vibrant-podium`](https://huggingface.co/spaces/ArudchayanMAN/zonos3-vibrant-podium)
- **Model files (`v15-q4_0-exp-q8_0-mix.gguf`, `v15-q8_0.gguf`, `steer_v15.gguf`, BF16):** [`ArudchayanMAN/ZONOS3-Mini-Vibrant`](https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant) (revision `be25cd75b3833ab31d557085e0f1b691f72054e9`)
- **Scrubbed synthetic dataset (16,304 unique ZAC-1 rows):** [`ArudchayanMAN/zonos3-vibrant-zac1`](https://huggingface.co/datasets/ArudchayanMAN/zonos3-vibrant-zac1) (revision `7aa7cb61cbaf3d7c48bbefc99b0566e782ecf2f4`)
- **Systems Technical Report (13-page Preprint PDF & arXiv tarball):** attached to this release (`ZONOS3-Mini-Vibrant_Technical_Report.pdf`, `arxiv_submission.tar.gz`)

---

## Changes in `v1.5.1`

- **Manuscript factual narrowings (`main.tex`, `PAPER.md`, PDF):**
  - Marked Page 1 kicker `PREPRINT v1.5.1` and trimmed Abstract below arXiv's 1,920-character limit.
  - Narrowed bootstrap statement in Section 4.2: `10,000` paired clip-level resamples (`seed=20261227`) apply to the two EmergentTTS recovery ratios and four Table 7 whisper contrasts (reproducible via `repro/replay_results.py` + `repro/emergent_prompt_voices.json`); historical per-metric paired CIs stored in remote scoring JSONs (`distill/modal_extra_eval_gpu.py`) used `2,000` resamples (`seed=42`).
  - Narrowed `em_101`/`em_108` duration-cap wording: both smaller systems produced `~29.4 s` of audio, and saved `hit_cap` flags are `false` (do not confirm the stopping cause); the 3-item exclusion check covers only the five non-WER measures.
- **Usability & metadata:**
  - Added [`CITATION.cff`](CITATION.cff) (`cff-version: 1.2.0`, `Apache-2.0`) for GitHub citation & Zenodo archival.
  - Clarified separate-terminal `ZONOS3_ACCESS_TOKEN` sharing and added an optional matched-speaker calibration snippet (`Wyatt_en-American_M_1` → `whisper 1.25`) in both READMEs.
  - Clarified dataset card primary-voice cap share: `2,196 / 16,304 = 13.47%` pre-upsampling (`13.04%` of the `20,414` post-upsampling packed rows).
- **No weights, audio, or benchmark numbers changed** since the `v1.5.0` adapter fix (`tag_steer_adapter.py` SHA-256 `9b0260deb222a88682a4950dfcd2f0e68d7e2ef1bcdf85d52c0063503c8206c2`).

## Key Limits (Unchanged)

- **`0/3` combined reliability gate passes** (`eval-v1`: 120 prompts total across 6 voices per seed, RTX 3050 4 GB, custom `zonos3-lean` build).
- **Whisper trade-off (`real_human_20`, 1 tagged sentence ×20 unseen speakers):** `V1.5+steer` vs. `V1.5-mix` shifts `<1 / 1–4 kHz` band ratio by `−8.74 dB` (`16/20`), WeSpeaker by `−0.225` (`19/20`), UTMOS22 by `−1.259` (`17/20`), LUFS `+0.20 dB` (`[-4.16, +4.26] dB`).
- **Single-rater blind pilot (`n=1`, `cue_hit=0/10` unrated)** and **English-only scope**.
- **Teacher `reference_cfg=1.35`** was uniform across all 380 public-subset prompts; Seed-TTS WER was `0.0164` (`36/2,190`) for V1.5-mix, `0.0178` (`39/2,190`) for Stock, and `0.0192` (`42/2,190`) for Teacher.
