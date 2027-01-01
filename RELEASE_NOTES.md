# V1.5.4 · Matched evaluation and technical report

The V1.5 weights, dataset and showcase audio are unchanged. This report revision adds three controlled comparisons.

- **Stock and V1.5.** Across 400 pairs, word errors fell from 166 to 130 over 3,920 reference words. Two short replies accounted for 27 of the 36 fewer errors. The corpus WER change was −0.92 percentage points (95% interval [−2.34, +0.13]). WeSpeaker fell by 0.035 [−0.060, −0.013]. All four quality-prediction intervals included zero.
- **Codec supervision.** On the same 674 validation sources, each pilot scored better on its own target format. The original loss curves cannot establish an intrinsic advantage.
- **Teacher guidance.** Across 200 pairs, reducing CFG from 1.35 to 1.0 changed corpus WER from 1.87% to 1.55% (95% interval for the change [−0.80, +0.09] percentage points). Speaker similarity fell while UTMOS22 and both Audiobox predictions rose.

[Methods and limitations](https://github.com/Arudchayan/zonos3-mini-vibrant/blob/v1.5.4/repro/V15_EXPERIMENTS.md) · [Numeric replay](https://github.com/Arudchayan/zonos3-mini-vibrant/blob/v1.5.4/repro/v15_experiments.py)

The arXiv source bundle is a local build artifact. No arXiv submission is implied.

## Earlier releases

## V1.5 report correction

The [revised report](PAPER.md) supersedes the interpretation and estimates below. Excluding undefined periodicity gives a tag by steering interaction of −0.271 on 47 complete items (95% speaker-bootstrap interval [−0.392, −0.134]). The 4 GB laptop measurements cover inference. The final training run used an A100 80 GB. Model files and historical tags are unchanged.

# ZONOS3-Mini-Vibrant `v1.5.3` — Final PI Review Patch & Balanced Listening Study

**Corrects the L7 whisper ranking wording, reports direct paired 8-speaker cluster-bootstrap CIs and the tag × steering interaction, tightens the Abstract, enlarges the 3-panel figure, fixes GitHub mobile table width, adds a standalone L7 invocation snippet, and upgrades the blind listening study server to a balanced 12-listener collision-free schedule with two-way bootstrap analysis.**

*(Prior reviewed immutable release **`v1.5.2`** remains preserved at GitHub commit `b0d5d0bf5456e8312d6cd5762819f209651edb7f` / HF model revision `5e143e40a710ff182c4cfbe5236694c3c73a0c17`; `v1.5.1` and `v1.5.0` also unchanged.)*

## Changes in `v1.5.3`
- **Corrected L7 ranking & uncertainty (`main.tex`, `PAPER.md`, both READMEs, 15-page PDF):**
  - Leads with the **tag × steering interaction** at student L9 dose `1.00`: `−0.273` YIN acoustic periodicity estimate (95% CI `[−0.392, −0.136]`), `−7.51 dB` HNR (`[−10.94, −3.65]`, `n=47`), `−0.254` WeSpeaker (`[−0.343, −0.155]`). Clarifies YIN does not measure vocal-fold activity or perceived whisper quality.
  - Reports norm-matched `upstream_L9` (`1.45`) minus `student_L9` (`1.00`) as **lower observed mean utterance WER** (`−1.65 pp`, CI `[−4.83, +0.60]`, inconclusive).
  - Adds `upstream_L9` (`1.80`) and `student_L9` (`1.25`) to Table 8; replaces "L7 wins" with the direct similar-voicing comparison (`student_L7` `0.75` vs `upstream_L9` `1.80`: voiced `0.1085` vs `0.1069`, WeSpeaker `+0.053`, CI `[−0.009, +0.127]`, mean utterance WER `+0.15 pp`, CI `[−0.34, +0.66]`).
  - Shortened plain-text Abstract to **`1,551` chars** and enlarged the 3-panel Figure 5 (`fig6_whisper_pareto.png`).
- **README usability:** Fixed narrow-screen table width in both READMEs and added a separate **Experimental L7 Quickstart** snippet (`steering/steer_v15_L7.gguf`, `src=15`, `dose=0.75`, without L9 calibration table).
- **Blind listening study (`benchmarks/blind_whisper_study/`):** Replaced naive shuffle with an exact deterministic 12-listener quota scheduler (`20` main + `4` catch per listener, `48×5` main coverage, `8×6` catch coverage, `0` `(speaker, sentence)` collisions, verified via 12-listener dry-run) and upgraded `analyze_study.py` to a **two-way listener × speaker cluster bootstrap** with pseudonymized listener IDs and per-listener catch QC.
- **No model weights, steering vectors, or raw audio scores changed.**

---

# ZONOS3-Mini-Vibrant `v1.5.2` — Controlled Whisper Steering Study, Teacher `cfg=1.0` Ablation & VRAM Root Cause

**Adds three completed empirical follow-ups (`$0.376` Modal grant, `$0.00` HF coupon) plus the experimental `steer_v15_L7.gguf` global-attention whisper steering bundle and blinded listening study kit.** *(Prior immutable tags `v1.5.0` and `v1.5.1` are preserved unchanged.)*

- **Controlled 816-clip whisper steering study (`8` unseen LibriSpeech voices × `6` neutral sentences, same V1.5 checkpoint):**
  - **Super-additive tag × steering synergy:** `plain_neutral` `voiced=0.656` → `plain + student_L9 (1.0)` `0.588` (`−0.068`) → `tag_only` `0.472` (`−0.184`) → **`tag + student_L9 (1.0)` `0.131` (`−0.525`, `2.1×` additive)**; `0/816` `"whisper"` read-alouds.
  - **Norm-matched L9 correction:** At matched `‖α·v‖ ≈ 0.059`, upstream `L9` (`dose=1.45`) beats student `L9` (`dose=1.00`) on WER (`4.60%` vs `6.25%`), WeSpeaker (`0.3290` vs `0.3200`), UTMOSv2 (`2.28` vs `1.96`), CE/PQ (`4.85/6.14` vs `4.60/6.10`), and loudness (`−31.6` vs `−36.4 LUFS`).
  - **Global-attention `L7` winner:** Added `steering/steer_v15_L7.gguf` (`23,456 B`, `src=15`, SHA-256 `8fd4e0b121ce801af82489b44a71839473c1ddb845dbef4aa5efda200c4fe2d3`). At `dose=0.75`, it leads all deep-whisper arms (`voiced=0.108`, `WeSpk=0.3458`, **`WER=4.16%`**). Non-whisper directions remain untested at `L7`.
  - **Blind listening study kit:** Added `benchmarks/blind_whisper_study/` (code/HTML only, zero audio) for a 56-trial `-23 LUFS` server-keyed study across 12–16 independent listeners.
- **61B Teacher `reference_cfg=1.0` ablation (`200` Seed-TTS-eval EN clips, Modal H100 + L4):**
  - Lowering `reference_cfg` from `1.35 → 1.0` closed the teacher's entire WER gap (`0.0192 → 0.0164`, tying `V1.5-mix`), raised `UTMOSv2` (`+0.0711`), `UTMOS22` (`+0.1436`), `CE` (`+0.1096`), and `PQ` (`+0.1810`), and lowered WeSpeaker (`0.7395 → 0.7062`, `−0.0332`). `V1.5-mix` still leads `cfg=1.0` on `UTMOSv2/UTMOS22/CE/PQ` (`+0.126` to `+0.285`).
- **Vulkan WDDM VRAM root cause (`sweep36`, `$0` local):**
  - `GGML_VK_MEMORY_LOGGER=1` proved `ggml-vulkan` holds a flat **`188.34 MiB`** across all 36 clips (the `582–673 MiB` plateau is NVIDIA WDDM driver slab retention).
  - `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` lowered `sweep36` `ttfa_p50` `110.57 → 104.64 ms` and `rtf_p50` `0.2264 → 0.2059` with identical `581.8 MiB` plateau.
- **Updated report:** Attached **14-page `ZONOS3-Mini-Vibrant_Technical_Report.pdf`** (new Table 8, Figure 5 `fig6_whisper_pareto.png`, updated Abstract, Sections 4.2/4.3/4.5/5/6, Appendix B) and rebuilt `arxiv_submission.tar.gz`.
- **No backbone weights changed** (`v15-q4_0-exp-q8_0-mix.gguf`, `v15-q8_0.gguf`, `model.safetensors`, and `steer_v15.gguf` unchanged).

---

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
- **Teacher `reference_cfg=1.35`** was uniform across all 380 public-subset prompts; Seed-TTS WER was `0.0164` (`36/2,190`) for V1.5-mix, `0.0178` (`39/2,190`) for Stock, and `0.0192` (`42/2,190`) for Teacher.
