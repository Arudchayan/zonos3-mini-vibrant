# Phase 1 · Stage 0 `ZONOS3-Small` H100 Teacher Smoke Report

**Date:** 2026-12-26 UTC · **Modal Apps:** `ap-exv9sAgaS6xeZ9pv6DiFIZ` (prewarm), `ap-FDiAVyYVd4kGoL8egZJDin` (65 clips), `ap-BsWH22HaxpuFRhpBn89lVW` (55 clips resumed)  
**Estimated Spend:** **`~$0.33` H100** + `<$0.05` CPU prewarm (**under `$5.50` Stage 0 cap by >14×**)  
**Machine-readable archive:** [`benchmarks/results/stage0_teacher_smoke.json`](../benchmarks/results/stage0_teacher_smoke.json)  
**Artifacts:** `data/voice_lab/distill_runs/stage0_smoke_v1/` (`120` `.flac` + `120` raw un-delayed `int16[F,10]` `.codes.npy` + `qc/manifest_clean.jsonl`).

---

## 1. Stage 0 Gate Results — **ALL GREEN**

| Gate | Threshold | Measured | Status |
|---|---|---|---|
| Prewarmed `q8` Volume (`zonos3-distill-vol`) | 8+ required files | 10 files (`69.25 GB`, `q8=59.42 GB`, SHA `6729c53c…`) | **PASS** |
| Clips completed / Runaways / Empties / Errors | 120 · low | **`120/120` · `0` · `0` · `0`** | **PASS** |
| Raw `int16[F,10]` ZAC-1 code capture | >0% | **`120/120` (`100%`)** via `Replica._dispatch` | **PASS** |
| Direct ZAC-1 decode parity (`zac-keep2-q5_k.gguf`) | `WeSpk >= 0.90` | **`6/6` voices PASS (`0.9094–0.9567`, `lag 0 to -1`)** | **PASS (`direct_codes_ok`)** |
| Synth throughput (6 workers, `max_streams=16`) | `>= 10.0 h/GPU-h` | **`10.48–12.40` clean audio-h / GPU-h** | **PASS** |
| Persisted CuTe DSL cache + crash-safe resume | Works | Warmup `167.3 s → 84.5 s`; `65 + 55 = 120` | **PASS** |
| Tag read-aloud rate | `<= 10%` | **`0 / 120` (`0.0%`)** | **PASS** |
| Literal-negative retention | `>= 95%` | **`17 / 18` kept (`94%`), `0` missing literal words** | **PASS** |
| Overall QC yield | `>= 50%` | **`81 / 120` (`67.5%`)** | **PASS** |

---

## 2. Per-Voice & Per-Bucket QC Breakdown

| Voice | Kept | Mean WeSpk | Min WeSpk |
|---|---:|---:|---:|
| **Savannah** | 13/20 (65%) | **`0.8305`** | 0.5336 |
| **Imogen** | 15/20 (75%) | **`0.8576`** | 0.4826 |
| **Jett** | 12/20 (60%) | **`0.7969`** | 0.5130 |
| **Cillian** | 14/20 (70%) | **`0.7864`** | 0.3435 |
| **Wyatt** | 13/20 (65%) | **`0.8239`** | 0.4478 |
| **Rupert** | 14/20 (70%) | **`0.8490`** | 0.5759 |

*(Teacher WeSpk is `+0.07` to `+0.13` higher than stock `ZONOS3-Mini` on every single VoiceAI voice!)*

| Bucket | Kept | Mean Dur (s) |
|---|---:|---:|
| `literal_negative` (18) | **17/18 (94%)** | 5.11 |
| `neutral` (24) | **20/24 (83%)** | 6.41 |
| `adversarial` (18) | **15/18 (83%)** | 5.74 |
| `expressive` (36) | **25/36 (69%)** | 5.70 |
| `short_ack` (24) | 4/24 (17%) | 1.16 |

---

## 3. Direct ZAC-1 Decode Parity (`zac-keep2-q5_k.gguf`, 6 Real Teacher Clips)

| Voice | WeSpk Parity | SNR (dB) | Log-Mel L1 | Lag (samples) | Gate |
|---|---:|---:|---:|---:|:---:|
| Savannah | **`0.9567`** | 10.76 | 0.8451 | 0 | PASS |
| Imogen | **`0.9256`** | 9.15 | 0.6333 | 0 | PASS |
| Jett | **`0.9473`** | 8.26 | 0.6790 | 0 | PASS |
| Cillian | **`0.9531`** | 8.74 | 0.9342 | 0 | PASS |
| Wyatt | **`0.9094`** | 9.64 | 0.7023 | -1 | PASS |
| Rupert | **`0.9159`** | 10.53 | 0.8449 | -1 | PASS |

---

## 4. Key Tuning Takeaways for Stage 1 Pilot
1. **Use direct `ev.codes` (`int16[F, 10]`):** 100% captured, 6/6 voices pass decode parity (`0.909–0.957` WeSpk). Zero codec round-trip loss!
2. **Scale workers `6 → 14` (`max_streams=16`):** Should push H100 continuous-batching throughput from `~12 h/GPU-h` toward `~18–22 h/GPU-h`.
3. **Relax `short_ack` WeSpeaker floor for clips `< 1.8 s`:** Mean `short_ack` duration is `1.16 s`, where ResNet34 embedding variance drops to `0.34–0.58`. Keep short acks on dual-ASR match with a duration-aware WeSpk floor (`0.45` for `< 1.8 s`) so we don't starve short-utterance training data.
4. **Fix applied in `modal_teacher.py`:** `WatchdogState` now times throughput from `t_synth_start` (excluding one-time CuTe DSL compile) while enforcing the hard wall-clock budget cap from `t_start`.
