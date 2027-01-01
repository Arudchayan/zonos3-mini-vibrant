# Direct Codec-Token Distillation and Activation Steering for Resource-Constrained Text-to-Speech

**ZONOS3-Mini-Vibrant — Systems Technical Report (Preprint `v1.5.4`)**
**Model:** [`ArudchayanMAN/ZONOS3-Mini-Vibrant`](https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant) · **GitHub:** [`arudchayan/zonos3-mini-vibrant`](https://github.com/arudchayan/zonos3-mini-vibrant) · **Space:** [`zonos3-vibrant-podium`](https://huggingface.co/spaces/ArudchayanMAN/zonos3-vibrant-podium) · **Dataset:** [`zonos3-vibrant-zac1`](https://huggingface.co/datasets/ArudchayanMAN/zonos3-vibrant-zac1)  
**Revision:** January 2027
**License:** Apache-2.0 (this release; upstream `Zyphra/ZONOS3-Mini` weights are Apache-2.0 and `Zyphra/ZONOS3` inference runtime is MIT-licensed)  
**Primary Artifacts:** `v15-q4_0-exp-q8_0-mix.gguf` (`632.71 MiB`), `steer_v15.gguf` (`25,152 B`), `benchmarks/tag_steer_adapter.py`, `benchmarks/generate_release_figures.py`

> This revision covers the V1.5 checkpoint. [Download the report and numeric results](https://github.com/Arudchayan/zonos3-mini-vibrant/releases/tag/v1.5.4) or [review the experiment methods](repro/V15_EXPERIMENTS.md). See the [evidence audit](repro/V15_AUDIT.md) for the source of each correction.

---

## Abstract

Can a compact speech model learn from a larger model's codec tokens while retaining practical control over delivery? We fine-tuned ZONOS3-Mini on an A100 using direct teacher tokens and 12% human speech by packed row count. A codec round trip changed 75.41% of tokens across 8,422 clips. On the same 674 validation clips, each pilot had lower loss than the other when scored on its own target format. In 400 matched pairs, V1.5 made 36 fewer word errors than Stock, 27 on just two short replies. The corpus WER interval includes zero. WeSpeaker similarity fell by 0.035.

On V1.5, combining a whisper tag with layer 9 steering reduced estimated periodicity beyond the sum of their separate effects. Across eight speakers and six sentences, the interaction in voiced fraction was -0.271 (95% speaker-bootstrap interval [-0.392, -0.134]). Speaker similarity also declined. These acoustic measures cannot establish perceived quality.

On a 4 GB RTX 3050 Laptop GPU, median time to first audio ranged from 128 to 143 ms. All three runs missed at least one reliability target.

---

## 1. Introduction & Problem Statement

Interactive voice assistants running locally on consumer laptops balance three competing constraints:

1. **Latency.** Engineering targets were a median real-time factor of 0.30 or lower and raw time to first audio of at most 160 ms.
2. **Memory.** Measure dedicated and shared GPU use on a 4 GB laptop GPU. Concurrent ASR was outside this test.
3. **Reliability.** Check short replies, control-tag leakage and speaker similarity alongside acoustic changes.

Built on Zyphra's open-source **ZONOS3-Mini** architecture (`11` transformer layers mixing Gated DeltaNet layers with global attention in a `3:1` pattern, Full AttnRes residuals, latent MoE activating ~100M parameters per token, `10 × 4096` dual-codec **ZAC-1** tokens at `15 Hz`, and a causal multi-resolution iSTFT decoder at `44.1 kHz`), our goal is to transfer **expressive acting and delivery** from a **61B-class ZONOS3 Teacher** into a **`632.71 MiB`** mixed-quantized edge GGUF while eliminating short-utterance babble, preserving zero-shot generalization, and adding controllable steering with **zero C++ runtime changes**.

### Related work

[CoCoEmo](https://proceedings.mlr.press/v306/wang26he.html) and [SteerSpeech](https://arxiv.org/abs/2610.10415) study emotional control. Other work targets [speaking rate](https://arxiv.org/abs/2609.33810) and [intelligibility in noise](https://arxiv.org/abs/2610.07647). Our focus is how a textual whisper cue interacts with steering on a distilled checkpoint and how this affects speaker similarity.


### Core Contributions
1. **Raw Direct ZAC-1 Fine-Tuning & Matched Round-Trip Control:** We capture teacher codec streams directly pre-vocoder (`int16[F,10]`, un-delayed) and measure the effects of FLAC→ZAC-1 re-encoding (`75.41%` token disagreement, `+0.3600` step-500 own-target validation loss gap incl. `+0.0874` at step 0, mixed 36-pair downstream speech deltas).
2. **ITN-Aware QC, Anchor-Swapped Packing & Real-Human Mixing:** Combining `73.41%`-yield ITN-aware synthetic QC, per-speaker capping on the 6 primary reference voices, 100% anchor swapping on expressive/`short_ack` slots, dead-silence tail trimming, and `12.0%` CC-BY-4.0 real human speech yields monotonic Full-Muon convergence with zero NaN/Inf events.
3. **V1.5-Native 5-Direction `attn_out_9` Steering (`steer_v15.gguf`, `25 KB`):** Extracted directly from V1.5's own Layer-9 attention residual (`L9.attn`, `source_index = 19`) with orthogonalization against `delivery.whisper` and speaker-calibrated client doses, plus an audited inline-tag adapter (`benchmarks/tag_steer_adapter.py`).
4. **Single-Batch 61B Comparison & Open Release Package:** We score Stock Mini, V1.5-mix, and the 61B Teacher together in one Modal L4 batch (`1,140` clips, `0` nulls), report all 3 seeds of the 120-prompt reliability suite including failures, and release the saved results.

---

## 2. Method

### 2.1 Raw Direct ZAC-1 Distillation

ZONOS3 predicts `10` parallel audio codebook columns (`cb0..cb9`, vocabulary `4096`, `eoa_id = 4096`, `audio_pad_id = 4097`) paired with one SuperBPE text column using an inter-codebook shear delay (`cb_j` shifted by `j` frames). In standard audio-file distillation, teacher waveforms are decoded to PCM/FLAC and re-encoded back into discrete tokens by the student codec encoder. We instead tap the 61B teacher's **raw un-delayed `int16[F,10]` ZAC-1 codes** before vocoding and pack them directly into training `.pt` shards (with `normalized = false` so inline cues like `[whisper]`, `[sigh]`, and custom acting tags remain intact).

### 2.2 Corpus Construction, QC, Deduplication & Grouped Split

Training data combines three verified stages:

- **Synthetic Teacher Shards (`v15_qc_report.json`):** `11` balanced shards (`26,250` raw clips, `276` registered anchors) synthesized with the 61B teacher (`q8`). An ITN-aware L40S GPU QC pass (`1,581.7 s`, `$0.791`) retained **`19,270 / 26,250` (`73.41%`, `28.1799` clean hours, `978` whispers)** and rejected `6,980` clips (**`7,838` overlapping rejection flags**), recovering `adversarial` yield from `13.69%` (V1 naive regex stripping) to **`56.62%` (`2,083 / 3,679`)**. Key rejection flags: `wer_exceeded` (`2,476`), `low_wespk` (`1,574`), `wer_exceeded_itn` (`1,546`), `too_long_short_ack` (`1,082`), and `short_ack_post_gap_babble` (`935`).
- **Balanced Synthetic Pack (`v15_pack_report.json`):** Packing (`164.9 s`, `$0.082`) started from `16,304` unique base examples and produced **`20,414` training examples (`63.48 MiB`, `30.7147 h`, `272` speakers, `max_seq_len = 309`)**: the 6 primary reference voices capped at `366/spk` (`2,966` dropped; **`2,196 / 16,304 = 13.47%` pre-upsampling**, `13.04%` post-upsampling in `voiceai_share_pct`), **`50.43%` expressive (`10,295`)**, **`11.95%` whisper (`2,439`)**, **`11,330` anchor swaps (`100%` on expressive & `short_ack`)**, **`6,310` tagged condition-clears**, and **`2,123` `short_ack` dead-silence tail trims**. Upsampling added `2,649` expressive and `1,461` whisper repeats (**`4,110` duplicates**, see Section 5).
- **Real CC-BY-4.0 Human Speech (`v15_real_human_pack.json`):** Packed **`4,395` examples (`14.64 MiB`, `7.4257 h`, `218` speakers**: `4,200` LibriTTS-R / `215` speakers + `195` HiFi-TTS / `3` speakers, `2,590` anchor swaps, `$0.45` L4).
- **Full-Muon Optimization (`v15_train_summary.json`, `distill/modal_v15_train_export.py`):** Trained on `NVIDIA A100 80GB PCIe` (`sm_80`) for **`2,400` steps** (`3,401.5 s` train / `3,529.7 s` total, **`$2.451`**) with `batch_size=16`, `grad_accum=1`, `warmup_steps=120`, `lr_scale=0.025`, `val_fraction=0.04`, `eval_every=120`, `seed=20261227`, `p_embedding=0.9`, `p_reference=0.0`, `qb_update=false`, a **grouped, deduplicated validation split**, **`12.0%` real human share** (`2,783` real examples from `216` real speakers + `20,414` synthetic examples), **`condition_dropout = 0.85`**, and **`grad_nonfinite_seen = false`**. Exports (binary `MiB`; raw JSON stores these under key `size_mb`): `v15-model.safetensors` (`1,690.26 MiB`, `0` cloned aliases), `v15-q4_0-exp-q8_0-mix.gguf` (`632.71 MiB`), and `v15-q8_0.gguf` (`999.34 MiB`), plus intermediate GGUF exports at steps `1,200` and `1,800`. Both local mixed GGUFs have 190 tensors (30 Q4_0 expert matrices, 28 Q8_0 mixer matrices, 50 F16 and 82 F32). The only tensor shape difference is the text embedding, with 8,197 rows for Stock and 8,340 for V1.5. The base tokenizer JSON matches. The V1.5 specification adds phoneme, start and pause tokens, so matching input strings alone does not establish identical model inputs.

Source groups share the identifier preceding `#dup`. The script shuffles groups with seed 20261227 and selects one row from each validation group. This split permits speaker overlap. None of the 20 LibriSpeech evaluation IDs matched a speaker ID in the saved real-speech candidate pack (4,395 clips from 218 speakers). The training summary reports a subset of 2,783 clips from 216 speakers. This check cannot rule out exposure in other data or upstream pretraining.

### 2.3 V1.5-Native 5-Direction `attn_out_9` Steering (`steer_v15.gguf`)

Upstream `steer.gguf` vectors were fitted on `lm/mect_60k` rather than our distilled checkpoint. We extract a **V1.5-native** 5-direction pack directly from `v15-model.safetensors` on a Modal L4 (`131.38 s`, **`$0.0292`**, `steer_v15_report.json`):

- **Deduplication & Extraction:** Deduplicated `20,414 → 16,304` unique examples (`4,110` duplicates removed), extracted `10,741` clips across **`263` qualifying speakers** (`≥ 2` neutral clips each) with tags stripped from text and unconditioned prompt rows (`speaker_row=no, condition_rows=3:unknown`).
- **Residual Tap & Oracle Parity:** Targeted Layer-9 attention AttnRes source (`L9.attn`, `source_index = 19`, `dim = 1024`, neutral mean L2 norm `0.231655`). PyTorch vs `fla`/GDN parity passed on 5 probe clips (`max_abs_diff = 0.000359`, `min_cosine_sim = 0.99995`).
- **Orthogonalization:** Raw `expressive.61b_acting` had cosine `0.91475` with `delivery.whisper`; we orthogonalized `expressive.61b_acting` against `delivery.whisper`, retaining `40.40%` of its raw L2 norm and `0.91608` split-half speaker cosine.
- **Artifact:** `steer_v15.gguf` (`25,152` bytes, SHA-256 `432b180591463d15586f2c4151971a5d6b984f477e47f6e5c0f152175be0043b`).

For each speaker $s$ and condition $c$, average the attention outputs over audio steps after the prompt and then over clips. Subtract that speaker’s neutral mean. With $S_c$ the eligible speakers, the equal-speaker direction is

$$z_i=T_i^{-1}\sum_t h_{it},\quad \mu_{sc}=|I_{sc}|^{-1}\sum_{i\in I_{sc}}z_i,\quad v_c=|S_c|^{-1}\sum_{s\in S_c}(\mu_{sc}-\mu_{s0}).$$

Here $I_{sc}$ contains the speaker’s clips for that condition. For unit whisper direction $u$, the acting vector becomes $v_a-u(u^\top v_a)$. The intervention $h'_t=h_t+\alpha g(t)v_c$ uses calibrated dose $\alpha$ and a release schedule $g(t)$ set to one throughout the controlled study.

| Direction ID | Clips | Speakers | L2 Norm | % of `L9.attn` | Split-Half Spk Cos | Default Dose / Release |
|---|---:|---:|---:|---:|---:|---|
| `expressive.61b_acting` | `5,649` | `263` | `0.007248` | `3.13%` | `0.9161` *(orth.)* | `0.85` / `onset=3.0, ramp=1.0, hold=0.45` |
| `delivery.whisper` | `780` | `236` | `0.058564` | `25.28%` | `0.9966` | `1.00` / `hold=1.0` *(exempt from release)* |
| `delivery.urgent_shout` | `360` | `149` | `0.008514` | `3.68%` | `0.8806` | `1.00` *(disabled by default in v1.5.0)* |
| `delivery.irony_warm` | `817` | `190` | `0.006802` | `2.94%` | `0.8677` | `0.90` / `onset=3.0, ramp=1.0, hold=0.45` |
| `delivery.paralinguistic` | `1,655` | `257` | `0.016523` | `7.13%` | `0.9835` | `0.90` / `onset=0.8, ramp=0.4, hold=0.25` |

### 2.4 Inline-Tag Steering Adapter (`benchmarks/tag_steer_adapter.py`)

`build_tag_steering()` maps inline `[tag]` cues to `/v2/generate` `controls` with client-side per-speaker calibration (`steer_v15_wave3_cal.json`: uniform `T = 0.25`, `dose_scale = 1.0`, `by_speaker` whisper `{Savannah: 1.0, Imogen: 0.9, Cillian: 1.15, Wyatt: 1.25, Rupert: 0.9, Jett: 1.0}`) while strictly enforcing `generate.cpp:431,439` (`controls_cfg_scale` only under `speaker_mode="embedding"` and never combined with `speaker_cfg_scale != 1.0`). After the blind pilot, four adapter bugs were fixed:
1. Bare `!` auto-steering now requires both `steer_exclamations=True` and `enable_urgent_shout=True` (both `False` by default).
2. `delivery.urgent_shout` is skipped when `enable_urgent_shout=False` rather than remapped.
3. Expanded `_IRONY_WARM_KW` (`tired`, `weary`, `exhausted`, `fatigued`, `drained`) above `_PARALING_KW` so `[tired exhale]` routes to `delivery.irony_warm`.
4. Removed collinear `0.35 × expressive.61b_acting` co-injection (`controls = {primary: d}`).

---

## 3. Experimental Setup & Public Benchmarks

- **Local Laptop Edge Harness:** Windows 11 Home · Intel Core i5-11400H (6C/12T) · 32 GB RAM · NVIDIA RTX 3050 Laptop (4096 MiB VRAM). The local V1.5 configuration uses `zonos3-lean` (`--batch 1`, `VOICEAI_ZONOS3_SHORT_KV=1`, `compressor="relaxed"`, `silence_prefill_frames=3`, `gpu_decoder=True`, `T=0.25`).
- **Single-Batch Remote GPU Scoring (Modal L4):** `Whisper large-v3-turbo` (WER), `WeSpeaker` ResNet34 cosine similarity, `UTMOSv2`, [UTMOS22](https://www.isca-archive.org/interspeech_2022/saeki22c_interspeech.html) (`utmos22_strong`), and `Audiobox Aesthetics` (`CE` content enjoyment, `PQ` production quality). Scoring all competing engines inside a **single batch** limited run-to-run `UTMOSv2` drift (`−0.0135` to `+0.0447` observed across separate Modal scoring runs, while `WER/WeSpk/UTMOS22/CE/PQ` matched to `+0.0000`).
- **Benchmark Suites:**
  - **EmergentTTS-Eval (`n = 180`/engine):** 30 sampled prompts/category (seed `20261227`) across 6 categories (`Emotions`, `Foreign Words`, `Paralinguistics`, `Pronunciation`, `Questions`, `Syntactic Complexity`), assigned cyclically across **4 studio reference voices** (`Savannah`, `Imogen`, `Cillian`, `Rupert`; 45 each).
  - **Seed-TTS-eval EN (`n = 200`/engine):** Zero-shot cloning from Common Voice English references with exact transcripts (`en/meta.lst`).
  - **Reliability suite (`eval-v1`, `120` prompts total across 6 voices per seed × 3 seeds):** 6 voices (`Savannah`, `Imogen`, `Jett`, `Cillian`, `Wyatt`, `Rupert`) covering `neutral`, `expressive` (5/6 voices have whisper), `adversarial`, `literal_negative`, and `short_ack`, with dual ASR (`Parakeet` + `Whisper-Turbo`).
  - **`real_human_20` (`n = 100`/engine):** 20 CC-BY-4.0 LibriSpeech `test.clean` speakers × 5 slots (`neutral`, `expressive_sigh`, `expressive_whisper`, `short_ack`, `long_form`).
  - **`sweep36` (`n = 36`):** Laptop edge Pareto & codec round-trip ablation subset.
- **61B Teacher Public Reference (`wave35_hf_teacher_summary.json`):** Synthesized on HF Jobs H200 (`468.2 s`, **`$0.6503`** coupon): `380/380` non-empty WAVs (`3,503.07 s` audio, `25.49 h/GPU-h`, `q8`, `instructions_mode="none_neutral_apples_to_apples"`, `reference_cfg=1.35` across all 380 prompts, `pauses=true`, `0` empties, `0` errors).

The public results compare configured systems. The manifest matches item IDs, source texts and seeds for all 380 Stock and V1.5 pairs. The generator sets different adapter text modes, but the custom helper sends the supplied text subject to optional trailing-pause removal. Both arms share a temperature argument and three prefill frames in the script. The manifest omits resolved settings. The four studio voices overlap the training pool and each receives distinct prompts. These comparisons cannot isolate the weights or establish performance on new speakers. We use a subset of EmergentTTS-Eval prompts with our own metrics, omitting its model-as-judge protocol.


## 4. Results

### Matched Stock and V1.5 checkpoints

We compared the two unsteered mixed-precision checkpoints on 20 reference voices, ten English prompts and two seed replicates per cell (400 pairs). Both used the same local server, Q5_K codec decoder, speaker embeddings, prefix streaming, relaxed silence compression, temperature 0.25 and three prefill frames. The 450-frame cap was fixed. We disabled automatic short-text expansion, normalization and steering while preserving literal cues. Each model used its own expert cache. All 400 paired request digests matched. The two exports differ by 143 optional text embedding rows. Both native tokenizers returned identical IDs for every prompt. This contrast measures a checkpoint change under one deployment configuration. It cannot isolate any one ingredient of fine-tuning.

The table reports V1.5 minus Stock using unrounded means. WER changes are in percentage points. We resampled speakers and prompts independently, retaining paired seeds and the six neutral, two short and two tagged prompts per draw (10,000 draws, seed 20270101). Intervals are marginal. The primary WER weights words. The supplementary utterance mean gives short replies more influence.

| Outcome | Stock | V1.5 | Change | 95% interval |
|---|---:|---:|---:|---:|
| Corpus WER (%) | 4.23 | 3.32 | -0.92 | [-2.34, +0.13] |
| Mean utterance WER (%) | 6.34 | 2.88 | -3.47 | [-8.25, -0.19] |
| WeSpeaker | 0.658 | 0.623 | -0.035 | [-0.060, -0.013] |
| UTMOSv2 | 3.246 | 3.256 | +0.010 | [-0.095, +0.108] |
| UTMOS22 | 4.243 | 4.137 | -0.106 | [-0.225, +0.0004] |
| Audiobox CE | 5.736 | 5.836 | +0.099 | [-0.075, +0.263] |
| Audiobox PQ | 7.057 | 7.155 | +0.099 | [-0.139, +0.329] |

V1.5 made 130 errors to Stock's 166 over 3,920 reference words. The two short replies accounted for 27 of the 36 fewer errors (30 to 3 across 160 words). Neutral prompts went from 136 to 122 errors over 3,160 words and tagged prompts from zero to five over 600 words. The two seed replicates each gave 18 fewer errors. Resampling only speakers yields a corpus WER interval of [−1.96, −0.08] percentage points. Including prompt variation widens it to include zero. The ten prompts cannot establish a general intelligibility gain.

Speaker similarity fell, especially on tagged inputs (mean change −0.093 versus −0.008 on neutral inputs). Leaving out one speaker at a time gave overall changes from −0.037 to −0.032. All four predicted-quality intervals include zero. Every output was scorable. Neither system had any of the screened failures in 400 requests, including zero detected cue read-alouds in 80 tagged outputs per arm. These zero counts cannot establish equal reliability. The historical deployment gates tested other conditions.

### 4.1 Training and validation loss

![Figure 1: Full-Muon Distillation Curves and Pilot Loss Comparison](assets/figures/fig1_train_val_curve.svg)

V1.5-mix decreases validation cross-entropy monotonically from **`5.1552` (step 0)** to **`4.1066` (step 2,400)** — a **`−1.0486`** reduction with zero divergence across all 20 eval checkpoints (`step 600: 4.2270`, `1,200: 4.1317`, `1,800: 4.1120`, `2,280: 4.1067`, `2,400: 4.1066`). In the matched 500-step A100-40GB pilot, raw direct ZAC-1 codes converge from `5.1182` to `4.1547` (`−0.9635`) while FLAC→ZAC-1 re-encoded codes move from `5.2056` to `4.5147` (`−0.6909`) — a **`+0.3600`** step-500 gap consisting of **`+0.0874` initial loss difference at step 0** plus **`+0.2726` smaller drop during training**. The original curves use each pilot's own target sequences. This single-seed difference cannot establish lower intrinsic entropy or better acoustic modeling.

#### Common-target evaluation

Both step-500 checkpoints scored the same 674 validation sources (split seed 20261226). Within each column, the text, speaker inputs, condition rows, teacher-forced history, codebook delays and masks match. We report nats per supervised token across 542,650 targets including end markers. The intervals use 10,000 paired source resamples with seed 20270101.

| Checkpoint | Direct targets | Re-encoded targets |
|---|---:|---:|
| Direct | 4.535 | 5.080 |
| Re-encoded | 4.784 | 4.910 |
| Difference (re-encoded minus direct) | +0.249 | −0.170 |
| 95% interval | [+0.245, +0.254] | [−0.173, −0.167] |

Each checkpoint predicts its training representation better. Giving codebook zero triple weight as in training gives differences of +0.235 and −0.166 and reproduces both original own-target losses within 0.0001. Changing representations also changes the teacher-forced histories. Intervals condition on one training seed, and sources may share voices.

### 4.2 Single-Batch Head-to-Head vs 61B Teacher (`v15_wave35_sota_61b_eval.json`)

![Figure 2: Single-Batch Head-to-Head vs 61B Teacher on Public Benchmarks](assets/figures/fig2_sota_61b_recovery.svg)

We define `% of 61B Teacher gap recovered = (v15_mix − stock) / (teacher_61b − stock)`, reported only where `teacher_61b` improves over `stock` by at least `0.002` (WER), `0.005` (WeSpk), or `0.02` (MOS/Audiobox):

| Suite (`n`/engine) | Metric | `stock` | `v15_mix` | `teacher_61b` | `% of 61B Gap Recovered` | `v15_mix − stock` (95% CI, Wilcoxon `p`) | `v15_mix − teacher_61b` (95% CI, Wilcoxon `p`) |
|---|---|---:|---:|---:|---:|---|---|
| EmergentTTS (`180`, 4 voices) | WER (Whisper-Turbo) ↓ | `0.1196` | `0.1161` | `0.0879` | *(untested)* | `−0.0035` | `+0.0282` |
| EmergentTTS (`180`, 4 voices) | WeSpk ↑ | `0.7883` | `0.8406` | `0.9216` | `39.2%` [35.4, 42.9] | `+0.0522` (`[+0.0471, +0.0574]`, `p=1.87e-29`) | `−0.0811` (`[−0.0901, −0.0721]`, `p=2.73e-31`) |
| EmergentTTS (`180`, 4 voices) | UTMOSv2 ↑ | `3.5584` | `3.6302` | `3.4476` | *(omitted: 61B < stock)* | `+0.0718` (`[+0.0197, +0.1232]`, `p=8.09e-03`, n.s.*) | `+0.1826` (`[+0.1184, +0.2446]`, `p=1.17e-06`) |
| EmergentTTS (`180`, 4 voices) | UTMOS22 ↑ | `4.3532` | `4.3693` | `4.3543` | *(omitted: Δ `+0.0011` < `0.02`)* | `+0.0162` (`[−0.0136, +0.0484]`, `p=0.181`, n.s.*) | `+0.0151` (`[−0.0086, +0.0366]`, `p=0.152`, n.s.*) |
| EmergentTTS (`180`, 4 voices) | Audiobox CE ↑ | `6.1981` | `6.2849` | `6.2872` | `97.4%` [77.6, 119.0]† | `+0.0868` (`[+0.0533, +0.1265]`, `p=1.09e-07`) | `−0.0023` (`[−0.0192, +0.0155]`, `p=0.221`, n.s.*) |
| EmergentTTS (`180`, 4 voices) | Audiobox PQ ↑ | `7.8418` | `7.9384` | `7.8655` | `n/a (Δ n.s.)` | `+0.0966` (`[+0.0619, +0.1394]`, `p=7.91e-09`) | `+0.0730` (`[+0.0441, +0.1034]`, `p=0.0128`, n.s.*) |
| Seed-TTS EN (`200`) | WER (Whisper-Turbo) ↓ | `0.0178` | `0.0164` | `0.0192` | *(61B > stock, worse)* | `−0.0014` | `−0.0028` |
| Seed-TTS EN (`200`) | WeSpk ↑ | `0.6871` | `0.6902` | `0.7395` | `5.9%` | `+0.0031` (`[−0.0046, +0.0111]`, `p=0.437`, n.s.*) | `−0.0492` (`[−0.0571, −0.0406]`, `p=4.03e-22`) |
| Seed-TTS EN (`200`) | UTMOSv2 ↑ | `3.2129` | `3.2867` | `3.0895` | *(omitted: 61B < stock)* | `+0.0738` (`[+0.0248, +0.1226]`, `p=2.65e-03`, n.s.*) | `+0.1972` (`[+0.1373, +0.2541]`, `p=4.79e-10`) |
| Seed-TTS EN (`200`) | UTMOS22 ↑ | `4.0534` | `4.1452` | `3.8224` | *(omitted: 61B < stock)* | `+0.0918` (`[+0.0532, +0.1298]`, `p=1.47e-04`) | `+0.3228` (`[+0.2695, +0.3744]`, `p=9.85e-25`) |
| Seed-TTS EN (`200`) | Audiobox CE ↑ | `5.5643` | `5.7548` | `5.4572` | *(omitted: 61B < stock)* | `+0.1905` (`[+0.1498, +0.2293]`, `p=1.93e-16`) | `+0.2975` (`[+0.2523, +0.3453]`, `p=4.82e-24`) |
| Seed-TTS EN (`200`) | Audiobox PQ ↑ | `6.6651` | `6.9150` | `6.4495` | *(omitted: 61B < stock)* | `+0.2499` (`[+0.1678, +0.3263]`, `p=2.96e-09`) | `+0.4655` (`[+0.3869, +0.5452]`, `p=6.15e-21`) |

*Notes: `*` Not significant after Bonferroni correction across the 30 tested non-WER pairs (`α = 0.00167`; or `0.00139` retaining 6 untested WER slots). `†` Leave-one-voice-out fragility (10,000 paired clip-level bootstrap resamples with seed `20261227`, percentile CI, reproducible via `repro/replay_results.py` + `repro/emergent_prompt_voices.json` for the two EmergentTTS recovery ratios and the four paired whisper contrasts; historical per-metric paired CIs in remote scoring JSONs from `distill/modal_extra_eval_gpu.py` used 2,000 resamples with seed `42`): omitting `Cillian` drops Audiobox CE recovery from `97.4%` to **`55.8%`** (`110.9%–118.1%` omitting any other voice), whereas WeSpk recovery stays within **`35.1%–50.9%`**. Because each voice group contains distinct prompt sentences, LOO cannot isolate `Cillian`'s voice from its 45 assigned prompts. On EmergentTTS Audiobox PQ, `teacher_61b − stock = +0.0236` (`p = 0.212`, n.s.), so a gap-recovery ratio is unstable and omitted. The JSON sensitivity check (`emergent_tts_excl_flagged_sensitivity`, `n = 177`, excluding `em_101`, `em_108`, `em_117`) covers the **5 non-WER metrics only** (all shift `≤ 0.0022`); both smaller systems produced approximately `29.4 s` of audio on `em_101` and `em_108`, and the saved `hit_cap` flags are `false` and do not confirm the stopping cause.*

Key EmergentTTS per-slot highlights: `Paralinguistics` recovers **`69.47%`** of WER gap (`0.2456 → 0.2060` vs `0.1886`), **`43.95%`** of WeSpk gap, **`73.44%`** of UTMOS22 gap, and **`96.38%`** of Audiobox CE gap (`5.9607 → 6.2059` vs `6.2151`). `Emotions` recovers **`30.93%`** of WER gap (`0.0687 → 0.0507` vs `0.0105`), **`38.46%`** of WeSpk gap, and surpasses 61B on CE (`6.4251` vs `6.4032`) and PQ (`7.9369` vs `7.8439`).

### 4.3 Paired Whisper Steering Analysis (`v15_wave3_eval.json`, `real_human_20`)

![Figure 3: Whisper Band-Ratio Shift and Per-Voice Diagnostics](assets/figures/fig3_whisper_steering.svg)

**Confound note:** `benchmarks/synth_real_human_20.py:128` sets `text_mode = "plain"` for `stock` (**no `[whisper]` tag**), and all 20 LibriSpeech speakers read the **same single whisper sentence** (`"[whisper] Keep your voice low until the hallway door clicks shut behind them."`). What our scripts label `spectral_tilt_db` computes mean framewise `<1 kHz` vs `1–4 kHz` log energy ratio (`40 ms` Hann, `10 ms` hop, `-45 dB` gate) and does not measure voicing or periodicity. On the valid controlled comparison (`v15_steer` minus unsteered `v15_mix`, identical tagged text and seeds, `n=20` paired):
- `<1 / 1–4 kHz` band ratio: `+5.19 → −3.55 dB` (**`−8.74 dB`**, CI `[−12.94, −4.68]`, lower in `16/20`)
- WeSpeaker ResNet34: `0.4389 → 0.2141` (**`−0.225`**, CI `[−0.314, −0.144]`, lower in `19/20`)
- UTMOS22: `2.9449 → 1.6858` (**`−1.259`**, CI `[−1.740, −0.783]`, lower in `17/20`)
- Integrated LUFS: `−30.84 → −30.65 dB` (`+0.20 dB`, CI `[−4.16, +4.26]`, lower in `9/20`)

Aggregate `real_human_20` WER drops from `0.0295` (`13` duration-cap hits) on `stock` to `0.0036` (`v15_mix`) and **`0.0060`** (`v15_steer`, `0` cap hits). On `EmergentTTS-Eval` (`docs/EXPERIMENT_LOG.md:603`; mean diffs recomputed from `v15_wave3_eval.json` `sota_public.emergent_tts` — note `sota_public_paired.emergent_tts` stores `*_minus_stock`), the scored pre-fix run used the earlier adapter (`39` bare-`!` + `1` `em_101` IPv6 = `40/180` steered, **not** the shipped `0/180` adapter), so `140/180` clips are identical between arms (`utmosv2` has `n_nz = 179` from scorer non-determinism). Across all 180 clips: `wespk −0.0046 (p = 0.936)`, `utmosv2 −0.0091 (p = 0.896)`, `utmos22 −0.0053 (p = 0.3232)`, `ce −0.0059 (p = 0.347)`, `pq +0.0007 (p = 0.158)`. On the **40 changed clips alone**: `wespk −0.0208 (p = 0.936)`, `utmosv2 −0.1214 (p = 0.168)`, `utmos22 −0.0237 (p = 0.323)`, `ce −0.0267 (p = 0.354)`, `pq +0.0033 (p = 0.162)`.

### 4.4 Three-Seed Reliability Suite (`v15_wave3_gate.json`)

Across 120 requests per seed, the 95th percentiles of raw time to first audio were 193.75, 180.05 and 181.36 ms for seeds 1 to 3. Corresponding real-time factors were 0.372, 0.374 and 0.363 (linear interpolation).

Every seed completed `120/120` clips with **`0` empty/silent, `0` tag read-alouds, `18/18` literal retention, and `0.0000` `short_ack` Whisper WER**:

| Run (`n = 120`) | WER (P / W) | Locked Whisper (ΔLUFS) | Acoustic Whisper (DIAG) | `short_ack` EOS / WeSpk | Peak RSS / WDDM Ded VRAM (spill) | RTF p50 / TTFA raw p50 |
|---|---:|---:|---:|---:|---:|---:|
| `v15_steer_s1` | `0.0365 / 0.0398` | `2/5` *(FAIL)* | **`4/5`** *(PASS)* | `2/18` / `0.5431` *(FAIL)* | `847.7 / 479.0 MiB` (`False`) | `0.26× / 143.12 ms` |
| `v15_steer_s2` | `0.0398 / 0.0315` | `2/5` *(FAIL)* | `3/5` *(FAIL)* | `2/18` / **`0.5837`** *(PASS)* | `832.7 / 357.4 MiB` (`False`) | `0.24× / 134.65 ms` |
| `v15_steer_s3` | **`0.0315 / 0.0315`** | `3/5` *(FAIL)* | **`5/5`** *(PASS)* | **`3/18` *(FAIL)*** / `0.5618` | `863.8 / 582.1 MiB` *(FAIL, `False`)* | **`0.22× / 128.25 ms`** |

*(Strict overall automated gate result: `overall_passed = false` on all 3 seeds; see Section 5 for full root-cause breakdown.)*

### 4.5 Local Laptop Edge Pareto & VRAM A/B (`wave35_vram_ab.json`)

![Figure 5: Laptop Edge Speed / Latency Pareto Frontier](assets/figures/fig5_edge_pareto.svg)

On the RTX 3050 Laptop (4 GB) + i5-11400H, `V1.5+steer` (`632.71 MiB` + `25 KB`) occupies the interactive Pareto corner (**`0.22–0.26×` RTF p50** / **`128.25–143.12 ms` raw TTFA p50** on `eval-v1`, `n = 120`; **`0.26–0.29×`** / **`142.78–144.61 ms`** on `sweep36`, `n = 36`; **`0` playout stalls**, **`0` shared-VRAM spills**), well ahead of competing local TTS engines (`Ming3 Q8 ICL`: `0.74× / 333 ms / 2,215 MiB VRAM`; `Lure Turbo mB`: `0.84× / 940 ms / 2,819 MiB VRAM`; `Supertonic3 CPU`: `0.74× / 2,436 ms`; `TinySpeech CPU`: `1.44× / 893 ms / 273 stalls`). In the `sweep36` A/B test (`wave35_vram_ab.json`), toggling `VOICEAI_NO_STREAM_REUSE=0` vs `1` produced **`0.0 MiB` difference** in peak dedicated WDDM VRAM (`672.8 MiB` both arms, `26.0 MiB` shared, `spill = False`, `min_free ≥ 2,352 MiB`, `no_4608_fallback = True`).

### 4.6 Codec Round-Trip Ablation (`raw_vs_reencoded_eval.json`)

![Figure 6: Codec Round-Trip Ablation — Raw Direct ZAC-1 Codes vs FLAC-to-ZAC-1 Round-Trip](assets/figures/fig6_raw_vs_reencoded.svg)

Re-encoding all **`8,422 / 8,422`** pilot corpus clips (`0` skipped, `0` frame-length mismatches, `$0.224` L4) yields **`24.59%`** overall exact discrete token agreement (**`75.41%` churn**): `cb0 = 53.88%`, `cb1 = 40.82%`, `cb2 = 26.21%`, `cb3 = 25.92%`, `cb4 = 29.73%`, `cb5 = 16.66%`, `cb6 = 13.19%`, `cb7 = 12.18%`, `cb8 = 11.73%`, `cb9 = 15.62%`. Matched 500-step A100-40GB Full-Muon training (`pilot_reencoded_muon_v1`, `$0.758`) starts at `5.2056` vs `5.1182` raw (`+0.0874` step-0 offset) and ends at `4.5147` vs `4.1547` raw (`+0.3600` total gap; drop `−0.6909` vs `−0.9635`). On matched `sweep36` (`n = 36` paired, `$0.1121` L4), re-encoding yields:
- Whisper-Turbo WER: `0.0532 → 0.0567` (`+0.0035`)
- WeSpeaker: `0.7718 → 0.7523` (**`−0.0195`**, 95% CI `[−0.0444, +0.0027]`, `p = 0.529`)
- Spectral tilt: `9.28 → 9.97 dB` (`+0.70 dB` flatter)
- UTMOSv2: `3.2546 → 3.3249` (`+0.0703`, 95% CI `[−0.0606, +0.2045]`, `p = 0.405`)
- UTMOS22: `4.0011 → 4.0958` (`+0.0948`, 95% CI `[+0.0039, +0.1846]`, `p = 0.038`)

The downstream results are mixed. The 36 pairs do not establish a general acoustic advantage for either target representation.

---

### 4.7 Teacher reference guidance

#### Matched rerun

The historical comparison used different generation GPUs (H200 and H100) and separate scoring runs. Its corpus WERs of 1.92% and 1.64% remain descriptive. The primary guidance comparison below holds both stages fixed.

We regenerated both guidance settings for all 200 Seed-TTS EN items on one H100. The same q8 teacher, prompt, registered voice and per-item random seed were used in each pair. We alternated submission order and scored all 400 outputs in one shuffled L4 batch. Changes are CFG 1.0 minus 1.35. The marginal 95% intervals use 10,000 paired item resamples (seed 20270101). WER changes are percentage points. All differences use unrounded means.

| Outcome | CFG 1.35 | CFG 1.0 | Change | 95% interval |
|---|---:|---:|---:|---:|
| Corpus WER (%) | 1.87 | 1.55 | -0.32 | [-0.80, +0.09] |
| Mean utterance WER (%) | 1.84 | 1.45 | -0.39 | [-0.88, +0.04] |
| WeSpeaker | 0.722 | 0.703 | -0.018 | [-0.026, -0.011] |
| UTMOSv2 | 3.092 | 3.138 | +0.046 | [-0.001, +0.093] |
| UTMOS22 | 3.827 | 3.954 | +0.126 | [+0.094, +0.160] |
| Audiobox CE | 5.448 | 5.549 | +0.101 | [+0.072, +0.132] |
| Audiobox PQ | 6.449 | 6.583 | +0.134 | [+0.086, +0.182] |

At CFG 1.0 the teacher made 34 errors across 2,190 reference words, compared with 41 at 1.35. Both WER intervals include zero. The lower guidance setting reduced speaker similarity and increased UTMOS22 and both Audiobox predictions. The UTMOSv2 interval includes zero. These paired results support a trade-off on this sample. They do not establish equivalence, a perceptual benefit or a mechanism.

### 4.8 Controlled Multi-Layer Whisper Steering Study (`816` Clips, `v1.5.2`/`v1.5.3`)

![Controlled Whisper Steering Pareto and Dose-Response Curves](paper/figures/fig6_whisper_pareto.png)

Across 8 LibriSpeech `test.clean` voices × 6 neutral sentences (`48` items, same `V1.5` checkpoint, matched seeds, `T=0.25`, `steer_hold=1.0`, `0` empties, `0` `"whisper"` read-alouds; `steer_v15_multilayer_report.json`, `whisper_steering_study_scores.json`). YIN voiced fraction is an *acoustic estimate of periodicity* (not direct vocal-fold activity or perceived whisper quality). **WER is the mean of per-utterance WERs.**

Seven nonempty clips had no active frames. Student L7 at dose 0.75 contributed one, L8 at 1.00 and 1.25 contributed three and one, and L9 at 1.00 and 1.25 contributed one each. We treat periodicity as missing for these clips. Arm means use available clips per metric. Other outcomes retain valid scores. We measure [YIN](https://doi.org/10.1121/1.1458024) periodicity, [harmonics-to-noise ratio](https://uvafon.hum.uva.nl/archive/1993/Proc17Boersma.pdf) and [cepstral peak prominence](https://pubmed.ncbi.nlm.nih.gov/7967562/) on 40 ms frames at 16 kHz, with 10 ms hops and an RMS gate at the larger of −45 dBFS and 5% of maximum frame RMS.

| Arm | `src` | Dose | `‖α·v‖` | Voiced ↓ | HNR ↓ | CPP ↓ | LUFS | WeSpk ↑ | Mean Utt. WER% ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plain_neutral` | `—` | `0.00` | `0.000` | `0.656` | `+12.96` | `2.76` | `−29.8` | `0.6986` | `3.85` |
| `plain + student_L9` (no tag) | `19` | `1.00` | `0.059` | `0.588` | `+11.56` | `2.04` | `−30.2` | `0.6775` | `4.01` |
| `tag_only` (`[whisper]`) | `—` | `0.00` | `0.000` | `0.472` | `+8.77` | `1.78` | `−32.5` | `0.5949` | `3.85` |
| `student_L8` (GDN neighbor) | `17` | `1.25` | `0.046` | `0.369` | `+6.46` | `1.54` | `−30.9` | `0.5044` | `3.85` |
| `upstream_L9` (`steer.gguf`) | `19` | `1.00` | `0.041` | `0.299` | `+3.87` | `1.38` | `−31.3` | `0.4391` | `5.93` |
| `upstream_L9` (norm-matched) | `19` | `1.45` | `0.059` | `0.136` | `−0.11` | `1.28` | `−31.6` | `0.3290` | `4.60` |
| `student_L9` (shipped L9) | `19` | `1.00` | `0.059` | `0.134` | `−0.13` | `1.25` | `−36.4` | `0.3200` | `6.25` |
| `upstream_L9` (sim. voicing) | `19` | `1.80` | `0.073` | `0.107` | `−0.39` | `1.27` | `−30.0` | `0.2923` | `4.01` |
| `student_L7` (global attn) | `15` | `0.75` | `0.082` | `0.111` | `+0.59` | `1.28` | `−35.9` | `0.3458` | `4.16` |
| `student_L9` (highest dose) | `19` | `1.25` | `0.073` | `0.070` | `−0.78` | `1.23` | `−35.0` | `0.2727` | `7.02` |

1. **Tag × steering interaction.** For each item we subtract the two single interventions from their combination and add the plain baseline. We average complete contrasts within each speaker, then weight speakers equally. At L9 dose 1.00 the interaction in YIN voiced fraction was -0.271 (47 complete items, 95% interval [-0.392, -0.134]). Weighting items equally gave -0.2711. The historical zero coding gave -0.273 (48 items, [-0.392, -0.136]). After scaling each waveform to a peak of -3 dBFS and recomputing the activity gate, the estimate was -0.244 (48 items, [-0.357, -0.115]). The direction persisted, but the magnitude depends on the gate. Peak scaling can amplify noise. The HNR interaction was −7.51 dB (47 items) and the WeSpeaker interaction was −0.254 (48 items). Intervals use 10,000 speaker resamples with seed 20261228, conditional on the six sentences.
2. **Norm-matched L9 comparison (`‖α·v‖ ≈ 0.059`):** `upstream_L9_d145 − student_L9_d100` gave **lower observed WER** by `−1.65 pp` (95% CI `[−4.83, +0.60]`) and WeSpeaker `+0.009` (`[−0.054, +0.063]`); both intervals include zero and do not establish superiority (`UTMOSv2 +0.313`, CI `[+0.118, +0.503]`; `LUFS +4.81 dB`, CI `[+1.52, +8.21]`).
3. **Similar-observed-voicing comparison (`L7 0.75` vs `upstream L9 1.80`):** At similar voiced fractions (`0.1108` vs `0.1069`), `student_L7` at `0.75` had higher mean WeSpeaker similarity (`0.3458` vs `0.2923`, diff `+0.053`, CI `[−0.009, +0.127]`) and slightly higher mean utterance WER (`4.16%` vs `4.01%`, diff `+0.15 pp`, CI `[−0.34, +0.66]`). Both intervals include zero.

### 4.9 Vulkan WDDM VRAM Measurements (`vram_plateau_diag.json`, `v1.5.2`)

The saved Vulkan log tail shows tracked device allocations returning to 188.34 MiB after transient buffers are freed. WDDM peaks of 582 to 673 MiB across runs are consistent with driver retention, but other runtime allocations or leaks cannot be ruled out. These tests measure synthesis in isolation. They do not establish conversational latency or concurrent ASR performance.

## 5. Limitations

1. **Seed-level automated gate failures (`s1`, `s2`, and `s3`):** None of the 3 reliability-suite seeds passed the strict combined gate. In particular, **`v15_steer_s3` hit `short_ack` EOS runaway `3/18`** (`jett_15` `1.267 s`, `cillian_17` `1.400 s`, `wyatt_15` `1.600 s` — all transcribed accurately with `WER = 0.0` but flagged for trailing duration), and `s3` WDDM peak dedicated VRAM reached **`582.1 MiB`** (exceeding the `< 500 MiB` gate though `spill = False`). `v15_steer_s1` missed `short_ack` WeSpk (`0.5431 < 0.55`). Separately, the unsteered **Gate A** check reports `overall_passed = false`: `real_human_20` WeSpeaker is `0.6143` vs the locked `>= 0.667` threshold (Stock `0.6768`; Stock received plain text without `[whisper]` on that test).
2. **Whisper-vs-Parakeet ASR split on `[whisper]` prompts & K-weighted LUFS behavior:** On `v15_steer_s1` `wyatt_07`, **Whisper-Turbo scored `WER = 0.2000` while Parakeet scored `0.0000`**; on `v15_steer_s2` `savannah_07`, **Whisper scored `0.1818` while Parakeet scored `0.0000`**. Meanwhile, K-weighted ITU-R BS.1770-4 `ΔLUFS` emphasizes 1–4 kHz energy, keeping `Cillian` (`ΔLUFS = +1.81 / −2.07 / +1.79 dB`) and `Wyatt` (`s3 ΔLUFS = −0.08 dB`) above the locked `−8 dB` LUFS gate even while `<1 / 1–4 kHz` band ratios shift by `−19.3` to `−24.5 dB`.
3. **`real_human_20` whisper confound & metric limits:** In `benchmarks/synth_real_human_20.py:128`, **`stock` received plain text with no `[whisper]` tag**, all 20 speakers read the same single whisper sentence, and neutral vs whisper used different text and seeds. Consequently, the valid comparison is **paired `v15_steer` vs `v15_mix`** (identical tagged text and seeds): band ratio `−8.74 dB` (`16/20`), WeSpk `−0.225` (`19/20`), UTMOS22 `−1.259` (`17/20`), and LUFS `+0.20 dB` (`9/20`). For reference, the 3 longer non-whisper slots (`neutral`, `expressive_sigh`, `long_form`) stay flat (`0.7187 → 0.7171 → 0.7148`).
4. **Upsampling.** The 4,110 repeated rows change sample weights. The grouped split protects against sharing copies with a common source key. The public release alone cannot verify every historical assignment.
5. **`urgent_shout` / bare-`!` postmortem & `em_101` IPv6 edge case:** In the pre-fix adapter, `tag_steer_adapter.py` steered `39` bare-`!` prompts plus `1` IPv6 literal (EmergentTTS prompt `em_101`), totaling `40/180` prompts (`delivery.urgent_shout` + collinear `0.35 × expressive.61b_acting`) and misrouted `[tired exhale]` to `paralinguistic`. After fixes (`wave35_adapter_verify.json`), `bare_exclamation_steered = 0/180`, `urgent_shout_steered = 0/180`, `acting_co_injected = 0/180`, and all 4 verify cards hit `wer_p = wer_w = 0.0` (`wyatt_10 f0_iqr: 1.48 → 1.986 st`; `cillian_09` routed to `delivery.irony_warm: 0.9`). In that dry-run, **`1/180`** prompt (`em_101`) still triggered `expressive.61b_acting: 0.85` because the IPv6 literal **`[2001:0db8:85a3::8a2e:0370:7334]`** matched the original `_TAG_RE = r"\[([^\]]+)\]"`. The shipped `tag_steer_adapter.py` masks `https?://` URLs with equal-length spaces and rejects colon/digit/bracket literals, yielding **`0/180`** on EmergentTTS (generic plain-text alpha brackets like `[abc]` or `[Note]` still match `expressive.61b_acting`).
6. **VRAM.** The stream reuse comparison showed identical 672.8 MiB peaks. This cannot identify the cause.
7. **Teacher configuration.** The initial comparison used reference CFG 1.35. The follow-up also changed platforms and scoring runs.
8. **Other documented gaps:** `audiobox_aesthetics` returned `null` in `raw_vs_reencoded_eval.json` (fixed before the main evaluation by changing tensor dict key `"wav"` → `"path"` and removing `|| echo` suppression); 3 EmergentTTS Pronunciation items (`em_101`, `em_108`, `em_117`) triggered teacher duration-ratio flags (`finish_reason="stop"`, sensitivity check max mean shift `≤ 0.0022`); `v1_s2b` EOA annealing regressed `short_ack` and was rejected.

### Responsible use

Use voices with permission for the intended application, disclose synthetic audio and avoid impersonation. Embedding similarity cannot establish identity or consent.

---

### Conclusion

Direct token supervision avoids codec disagreement, but the two pilots show mixed downstream effects. Steering and a textual whisper cue jointly reduced acoustic periodicity and speaker similarity. The laptop met median speed targets while missing at least one reliability target in every run. The matched comparison found lower speaker similarity and a prompt-sensitive change in word error rate.

## 6. Reproducibility & Verification

### Verified Artifact Checksums
- `v15-model.safetensors` (`1,690.26 MiB`): `07d9dfc614843479bede2bada44e69d713c333aebab0b47441fd7f3e476777cb`
- `v15-q4_0-exp-q8_0-mix.gguf` (`632.71 MiB`): `334e47df523239c0d859bb65cef6d64abfbf28caee4bcf85ce2e777ab93eb3bb`
- `v15-q8_0.gguf` (`999.34 MiB`): `1ac3cc188228ef8a0c86daf4673f77395e2dacbf7b4ea3a00782cc3b98903d68`
- `steer_v15.gguf` (`25,152 B`): `432b180591463d15586f2c4151971a5d6b984f477e47f6e5c0f152175be0043b`
- `steer_v15_L7.gguf` (`23,456 B`): `8fd4e0b121ce801af82489b44a71839473c1ddb845dbef4aa5efda200c4fe2d3`

*(Note: raw JSON `v15_train_summary.json` records these binary MiB values under key `size_mb`.)*

### Offline Verification Commands
The public replay uses saved scores. Historical synthesis and training require additional inputs and private dependencies. See [the reproduction guide](repro/REPRODUCE.md).

```powershell
python -m pip install -r requirements-test.txt
python repro/replay_results.py
python benchmarks/audit_whisper.py

python repro/replay_v15_audit.py
python repro/v15_experiments.py


# Run unit tests for evaluation & distillation pipeline
python -m pytest -q
```

### Cloud Compute Cost Summary

**A. Direct V1.5 Reproduction Recipe (`$16.08` end-to-end; `$3.803` subtraction estimate excluding teacher synthesis, still incl. `$0.791` QC; `~$3.01` skipping QC too from already-filtered `zonos3-vibrant-zac1` dataset):**
- 61B Teacher synthesis, base 9 shards (`22,500` clips + eval/unseen, `7,145 s`, HF Jobs H200 coupon): **`$10.080`**
- 61B Teacher synthesis, extra 2 V1.5 shards (`3,750` clips, `1,581 s`, HF Jobs H200 coupon): **`$2.196`**
- Synthetic ITN-aware QC (`26,250` candidates, `1,581.7 s`, Modal L40S): `$0.791`
- Balanced synthetic packing (`164.9 s`, Modal L40S): `$0.082`
- CC-BY-4.0 real human packing (`4,395` clips, `2,026.6 s`, Modal L4): `$0.450`
- V1.5 Full-Muon Training (Modal A100-80GB, `2,400` steps, `3,529.7 s`): **`$2.451`**
- `steer_v15.gguf` Extraction (`131.4 s`, Modal L4): **`$0.029`**

**B. Paper Evaluations & Ablations (`$3.484`):**
- Codec round-trip re-encoding + 500-step Control + `sweep36` Eval (Modal L4/A100-40GB): `$0.224 + $0.758 + $0.112 = $1.094`
- Unsteered gate eval (`$0.453`) + steering delta eval (`$0.417`, Modal L4): `$0.869`
- 61B H200 Teacher public benchmark reference (`380` clips, `468.2 s`, HF Jobs H200 coupon): `$0.650`
- Single-batch `1,140`-clip public-subset scoring (`2,227.2 s`, Modal L4): `$0.495`
- Multi-layer steering extraction (`L7/L8/L9/L10`, `154.6 s`, Modal L4): `$0.034`
- Controlled `816`-clip whisper study scoring (`676.3 s`, Modal L4): `$0.150`
- 61B Teacher Seed-TTS `cfg=1.0` ablation (`200` clips, `130.4 s`, Modal H100): `$0.143`
- Seed-TTS `cfg=1.0` neural scoring (`218.7 s`, Modal L4): `$0.049`

The following total excludes the three new follow-up experiments.

**Original V1.5 recipe and evaluations:** **`$19.56`** (`$19.563` exact sum). *Exploratory R&D excluded above (`~$13.4`): Stage 0 smoke (`$0.33`), Stage 1 10k H100 pilot (`$4.25` synth + `$2.94` QC/pack/LoRA/Muon), and V1 training/QC/pack (`$5.87`). HF Jobs ran under a `$20` prepaid coupon; Modal ran under promotional credits.*

---

## 7. Acknowledgments & Credits

This work builds directly on Zyphra's open-source **ZONOS3-Mini** and **ZONOS3-Small** releases (architecture, weights, ZAC-1 codec, GGUF/ggml inference runtime, and text-normalization tooling by **Gabriel Clark, Sofian Mejjoute, George Close, and Beren Millidge**):

- **Repository:** [`https://github.com/Zyphra/ZONOS3`](https://github.com/Zyphra/ZONOS3)
- **Model Weights:** [`https://huggingface.co/Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini)
- **Technical Report (arXiv):** [`https://arxiv.org/abs/2611.16525`](https://arxiv.org/abs/2611.16525)
- **Blog Post:** [`https://www.zyphra.com/our-work/zonos3-mini`](https://www.zyphra.com/our-work/zonos3-mini)

### Cite Upstream ZONOS3-Mini (Verified from Upstream README)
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

### Cite This Technical Report
```bibtex
@misc{arudchayan2027zonos3minivibrant,
  title        = {Direct Codec-Token Distillation and Activation Steering for Resource-Constrained Text-to-Speech},
  author       = {Pirabaharan, Arudchayan},
  year         = {2027},
  howpublished = {Systems Technical Report, Preprint v1.5.4},
  url          = {https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant},
  note         = {Built on Zyphra/ZONOS3-Mini (arXiv:2611.16525). Code: https://github.com/arudchayan/zonos3-mini-vibrant}
}
```

---

## 8. Licensing & Data Provenance

- **This release** (distilled V1.5 documentation, figures, figure generator, steering adapter, and release metadata) is licensed under the **Apache License 2.0** (`Apache-2.0`).
- **Upstream runtime:** `Zyphra/ZONOS3` runtime source code is licensed under the **MIT License** (`Copyright (c) 2026 Zyphra, Inc.`); verify third-party notices in upstream `NOTICE` and `third_party/licenses/`. (Upstream `Zyphra/ZONOS3-Mini` model weights are Apache-2.0.)
- **Public speech datasets:** Real human training/evaluation clips draw exclusively from **CC-BY-4.0** corpora (`LibriTTS-R`, `LibriSpeech test.clean`, `HiFi-TTS`) and public evaluation suites (`EmergentTTS-Eval`, `Seed-TTS-eval EN`). No private user recordings are distributed with this release.
