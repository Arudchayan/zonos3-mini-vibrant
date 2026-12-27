# Stage 1 Pilot Results (`ZONOS3-Small → ZONOS3-Mini` Direct-Code Distillation)

**Status:** Complete & evaluated offline on frozen `eval-v1` (`120` unseen prompts, 6 VoiceAI voices, RTX 3050 4 GB + CPU).
**Blind Listening Room:** [`data/voice_lab/eval_v1_runs/s1_pilot_blind.html`](../data/voice_lab/eval_v1_runs/s1_pilot_blind.html) (`36` groups × `4` engines = `144` clips, `verify_blind_html: ok: true`, key in `s1_pilot_key.json`).
**Data:** [`benchmarks/results/stage1_pilot_comparison.json`](../benchmarks/results/stage1_pilot_comparison.json).

---

## 1. Headline Summary (120-Clip Frozen `eval-v1`)

| Metric | Stock `r4_stock_gpu` | Stock `r4_tuned_gpu` | **Stage 1A (`LoRA-all`)** | **Stage 1B (`Full Muon`)** |
|---|---:|---:|---:|---:|
| Completed / Empty / EOS / Errors | 120 / 0 / 0 / 0 | 120 / 0 / 0 / 0 | **120 / 0 / 0 / 0** | **120 / 0 / 0 / 0** |
| Tag leaks / Drops / Literal retained | 0 / 1 / 18/18 | 0 / 0 / 18/18 | **0 / 0 / 18/18** | **0 / 0 / 18/18** |
| **WeSpeaker Sim (independent mean)** | `0.7373` | `0.7351` | **`0.7983` (`+0.063`)** | **`0.7986` (`+0.064`)** |
| MECT Sim (stratified `n=18`) | `0.7355` | `0.7451` | `0.7469` | **`0.7568`** |
| **WER Overall (Parakeet / Whisper)** | `0.0539 / 0.0589` | `0.0440 / 0.0506` | `0.0523 / 0.0448` | `0.0423 / 0.0573` |
| TTFA raw / audible p50 (ms) | `123 / 407` | `129 / 424` | **`109 / 308`** | **`107 / 327`** |
| **RTF p50 / Stalls** | `0.28× / 0` | `0.28× / 0` | **`0.26× / 0`** | **`0.24× / 0`** |
| Peak RSS (MiB) | `747.7` | `792.6` | `830.8` | `875.3` |
| **Soft Breath Floor Mean** | `0.07015` | `0.07573` | **`0.09504` (`+25.5%`)** | **`0.08933` (`+18.0%`)** |
| Quiet Gaps `>180ms` / `>500ms` | `4 / 0` | `95 / 20` | **`119 / 24`** | `110 / 22` |
| Pilot Kill Gate (`export_and_gate_gguf.py`) | — | — | `7/9` (`wer`, `rss`) | `7/9` (`wer`, `rss`) |

---

## 2. Per-Voice WeSpeaker Gains (vs `r4_stock_gpu`)

| Voice | Stage 1A Delta | Stage 1B Delta |
|---|---:|---:|
| Savannah | `+0.0543` | **`+0.0666`** |
| Imogen | `+0.0581` | **`+0.0626`** |
| Jett | `+0.0179` | **`+0.0211`** |
| Cillian | **`+0.0449`** | `+0.0404` |
| Wyatt | **`+0.1075`** | `+0.0952` |
| Rupert | **`+0.0836`** | `+0.0818` |

Every single voice improved over stock Mini, with **0 Wyatt empty clips** (fixing the prior `"Okay, stop."` failure).

---

## 3. Per-Bucket WER Breakdown — Exact Root Cause Found!

| Bucket (`n`) | `r4_stock_gpu` (P / W) | `r4_tuned_gpu` (P / W) | **Stage 1A `LoRA-all` (P / W)** | **Stage 1B `Full Muon` (P / W)** |
|---|---:|---:|---:|---:|
| `neutral` (24) | `0.0554 / 0.0523` | `0.0338 / 0.0338` | **`0.0154 / 0.0277`** | **`0.0246 / 0.0277`** |
| `expressive` (36) | `0.0210 / 0.0315` | `0.0420 / 0.0367` | **`0.0236 / 0.0210`** | **`0.0210 / 0.0289`** |
| `literal_negative` (18) | `0.0000 / 0.0000` | `0.0000 / 0.0000` | **`0.0000 / 0.0000`** | **`0.0000 / 0.0000`** |
| `adversarial` (24) | `0.0906 / 0.0981` | `0.0642 / 0.0792` | `0.1208* / 0.0604` | **`0.0528 / 0.0679`** |
| **`short_ack` (18)** | `0.3261 / 0.3478` | `0.1957 / 0.3261` | **`0.3696 / 0.4565`** | **`0.4565 / 0.6739`** |

*(\*In `s1a_lora_all_gpu`, `rupert_13` `"ISO 27001 from December 19, 2026"` scored Whisper `0.00` exact match; Parakeet spelled out the numerals, inflating `adversarial` Parakeet WER.)*

### Exact Failure Mode: Post-Utterance `short_ack` Babble
Almost the **entire** remaining WER gap above our `0.030` pilot kill gate comes from **1–3 word `short_ack` clips** continuing with short trailing babble instead of emitting EOA immediately:
- `jett_17` (`"On it now."`): *"On it now, but to soul with Freen"* (S1A) / *"On it now. From main..."* (S1B)
- `jett_16` (`"Let me speak."`): *"Let me speak any fee to mean"* (S1A)
- `savannah_16` (`"Let me speak."`): *"Let me speak. I may speak."* (S1A) / *"Let me speak. I from Lane."* (S1B)
- `savannah_15` (`"Okay, stop."`): *"Okay, stop. Um, I f-"* (S1B)
- `rupert_17` (`"Understood, sir."`): *"Understood, sir you won-"* (S1A)

**Likely hypotheses for the Post-Stage-1 Breakthrough Swarm to verify:**
1. Stage 1 used `--no-normalize` and `silence_prefill=1` during inference while `short_ack` clips only made up `9.5%` (`799/8,422`) of the dataset (and `~2%` of total supervised audio frames!).
2. Missing trailing silence padding / frame-weighted EOA loss bias in `ZONOS3_finetuning` (long 6s clips dominate gradient updates over 1s `short_ack` clips by `6×`!).
3. Inference `--short-text auto` / EOA temperature or `min_eos_bias` was not tuned against the distilled GGUF.

---

## 4. Budget & Cloud State
- **Modal Dec spend (cum est.):** `~$8.31 / $20.20` (`~$11.89` remaining). Export cost `< $0.02`.
- **Hugging Face Jobs prepaid coupon (`ArudchayanMAN`):** **`$20.00` untouched** (expires `2026-12-30T17:00Z`) — ready to power V1 Breakthrough Scaling (`h200` teacher + `l4x1` QC/pack + `l40sx1`/`a100-large` student training)!
- **Artifacts:**
  - `E:\C-overflow\voiceai-bench\models\zonos3-mini\distill\pilot_lora_all_v1-q4_0-exp-q8_0-mix.gguf` (`632.71 MB`, SHA-256 `89f11a24…d989102`)
  - `E:\C-overflow\voiceai-bench\models\zonos3-mini\distill\pilot_full_muon_v1-q4_0-exp-q8_0-mix.gguf` (`632.71 MB`, SHA-256 `d349446b…65d8d3b`)
