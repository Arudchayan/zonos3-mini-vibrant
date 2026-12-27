# R4 · Complete `zonos3-lean` 6-Voice Baseline & No-Training Tuning Sweep

**Date:** 2026-12-25/26 UTC · **Hardware:** Dell G15 (`i5-11400H`, 32 GB RAM, `RTX 3050 4 GB`) · **Spend:** **\$0** (100% local, offline, zero mic/speakers)  
**Benchmark:** [`benchmarks/data/eval_v1.jsonl`](../benchmarks/data/eval_v1.jsonl) (`120` unseen prompts = 6 voices × 20; SHA-256 `0cf743bb5125ec5a4a0b449548f8570442afd0c1cc575b954caf8ed6f8012d2b`)  
**Machine-readable archive:** [`benchmarks/results/r4_zonos3_baseline.json`](../benchmarks/results/r4_zonos3_baseline.json)  
**Blind listening room (36 pairs / 72 clips, `-23 LUFS`, SHA-256 verified):** `data/voice_lab/eval_v1_runs/r4_stock_vs_tuned_blind.html` (answer key kept separate in `r4_stock_vs_tuned_key.json`).

> **Host load note:** Windows Defender (`MsMpEng.exe`) and browser/desktop processes kept `host_cpu_p50_pct` at `100.0%` during these runs (so CPU-only RTF/stalls reflect loaded-laptop conditions). Quality, WER, speaker similarity, breath-floor ratio, and pause preservation are deterministic; even under load, hybrid `--zac-gpu` held **0.28× RTF p50 and 0 stalls** across all 120 clips.

---

## 1. Headline 120-Clip Comparison (All 6 VoiceAI Voices)

| Metric (`n=120`) | `r4_stock_cpu` (`-45/180`, `t=0.0`, no steer) | `r4_stock_gpu` (`-45/180`, `t=0.0`, no steer) | **`r4_tuned_gpu`** (`-58/500`, `t=0.25`, `--steer`) |
|---|---:|---:|---:|
| Completed / Empty / Runaway / Errors | `120/120` · 0 · 0 · 0 | `120/120` · 0 · 0 · 0 | **`120/120` · 0 · 0 · 0** |
| Clause / repeat drops | `1` (`wyatt_11` 70% drop) | `1` (`wyatt_11` 70% drop) | **`0`** |
| **Dual WER (Parakeet / Whisper)** | `0.0556` / `0.0581` | `0.0539` / `0.0589` | **`0.0440` / `0.0506`** |
| Tag leaks / Literal retained | `0` / `18/18` | `0` / `18/18` | **`0` / `18/18`** |
| **MECT speaker sim (n=18 stratified)** | `0.7357` | `0.7355` | **`0.7451`** |
| WeSpeaker sim (n=120, independent) | `0.7376` | `0.7373` | `0.7351` |
| **Soft breath-floor ratio** | `0.07017` | `0.07015` | **`0.07573`** (`+8.0%`) |
| **Quiet gaps >180 / >240 / >500 ms** | `6 / 0 / 0` | `4 / 0 / 0` | **`95 / 71 / 20`** |
| Raw TTFA p50 / p95 | `204.8 / 282.2 ms` | `123.2 / 174.4 ms` | `129.4 / 187.6 ms` |
| Audible TTFA (`≥-45 dBFS`) p50 / p95 | `494.6 / 1079.5 ms` | `407.3 / 1024.9 ms` | `424.2 / 975.0 ms` |
| Playable 120 ms p50 / p95 · Stalls | `336.1 / 435.1 ms` · `26` | `255.7 / 330.0 ms` · **`0`** | `266.5 / 320.2 ms` · **`0`** |
| RTF p50 / p95 | `0.48 / 0.64×` | `0.28 / 0.43×` | **`0.28 / 0.39×`** |
| Peak RSS / Peak Private | `873.3 / 393.9 MiB` | `747.7 / 567.4 MiB` | `792.6 / 773.5 MiB` |
| VRAM base / peak / delta / min-free | `1120 / 1245 / 125 / 2718` | `1349 / 1353 / 4 / 2610` | `1339 / 1498 / 159 / 2465` |

---

## 2. Per-Voice Baselines (Closes All 4 Previously Unmeasured Voices)

| Voice | `r4_stock_cpu` WER (P/W) · MECT · WeSpk | `r4_stock_gpu` WER (P/W) · MECT · WeSpk | **`r4_tuned_gpu`** WER (P/W) · MECT · WeSpk |
|---|---|---|---|
| **Savannah** | `0.0377/0.0425` · `0.7678` · `0.7619` | `0.0377/0.0425` · `0.7671` · `0.7615` | `0.0425/0.0566` · `0.7573` · `0.7492` |
| **Imogen** | `0.0303/0.0354` · `0.7703` · `0.7737` | `0.0303/0.0404` · `0.7694` · `0.7738` | `0.0202/0.0354` · `0.7659` · `0.7640` |
| **Jett** | `0.1429/0.1429` · `0.7535` · `0.7810` | `0.1330/0.1429` · `0.7532` · `0.7826` | **`0.0936/0.1133`** · `0.7105` · `0.7730` |
| **Cillian** | `0.0288/0.0337` · `0.6716` · `0.6694` | `0.0288/0.0337` · `0.6705` · `0.6687` | `0.0433/0.0337` · `0.6896` · `0.6627` |
| **Wyatt** | `0.0725/0.0881` · `0.6663` · `0.6956` | `0.0725/0.0881` · `0.6673` · `0.6926` | **`0.0363/0.0466`** · **`0.7387`** · **`0.7187`** |
| **Rupert** | `0.0209/0.0052` · `0.7846` · `0.7440` | `0.0209/0.0052` · `0.7853` · `0.7445` | `0.0262/0.0157` · **`0.8085`** · `0.7433` |

## 3. By-Bucket Breakdown (`r4_stock_gpu` → `r4_tuned_gpu`)

| Bucket | Stock WER (P/W) | Tuned WER (P/W) | Stock Breath / Gaps (>180/240/500) | Tuned Breath / Gaps (>180/240/500) |
|---|---|---|---|---|
| `neutral` (24) | `0.0554/0.0523` | **`0.0338/0.0338`** | `0.06657` / `1/0/0` | `0.06855` / `16/11/2` |
| `expressive` (36) | `0.0210/0.0315` | `0.0420/0.0367` | `0.07017` / `1/0/0` | `0.06658` / `34/29/6` |
| `adversarial` (24) | `0.0906/0.0981` | **`0.0642/0.0792`** | `0.07808` / `1/0/0` | **`0.09008`** / `30/22/4` |
| `short_ack` (18) | `0.3261/0.3478` | **`0.1957`/0.3261** | `0.06669` / `0/0/0` | `0.07523` / `9/7/7` |
| `literal_negative` (18) | `0.0000/0.0000` | `0.0000/0.0000` | `0.06775` / `1/0/0` | **`0.08498`** / `6/2/1` |

---

## 4. Structured `sweep36` Ablation Tables (`--gpu-decoder`, `--mect-mode none`, `n=36`)

### 4A. Dead-Air Compressor (`temp=0.0`, no steer)
| Run | Compressor | WER (P/W) | WeSpk | Aud p50 | Breath | Mean Dur (s) | Gaps >180/240/500 |
|---|---|---|---:|---:|---:|---:|---|
| `r4_stock_gpu` slice | `default (-45/180)` | `0.1028/0.0957` | `0.6880` | `404.9 ms` | `0.07021` | `3.096` | `1/0/0` |
| **`r4_sw_comp_relaxed`** | **`relaxed (-58/500)`** | `0.1028/0.1064` | **`0.6835`** | `417.1 ms` | **`0.06520`** | `3.302` | **`22/19/6`** |
| `r4_sw_comp_bypass` | `bypass (off)` | `0.0922/0.1064` | `0.6784` | `414.8 ms` | `0.06425` | `3.504` | `22/19/6` |

*Decision:* **`relaxed`** — restores 100% of pauses >180/240/500 ms (identical to `bypass`) without `bypass`'s extra `+202 ms` of dead trailing silence.

### 4B. Temperature Sweep (`relaxed`, no steer)
| Run | Temp | Empty | Runaway | Drops | WER (P/W) | WeSpk | Breath | Stalls |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `r4_sw_comp_relaxed` | `0.00` | 0 | 0 | `1` (`wyatt_11`) | `0.1028/0.1064` | `0.6835` | `0.06520` | 1 |
| **`r4_sw_t025`** | **`0.25`** | **0** | **0** | **`0`** | **`0.0355/0.0284`** | `0.6970` | **`0.06960`** | **0** |
| `r4_sw_t040` | `0.40` | 0 | 0 | `0` | `0.0567/0.0638` | `0.6980` | `0.06576` | 0 |
| `r4_sw_t055` | `0.55` | 0 | 0 | `0` | `0.0567/0.0887` | `0.7044` | `0.06700` | 0 |

*Key finding:* Greedy `temperature=0.0` (previously set to avoid EOS-miss bugs on single acks) actually **caused** `wyatt_11`'s 70% drop (`1.41 s → 4.21 s`), `jett_01`'s hallucination (`6.11 s → 3.33 s`), and **3.7× worse WER** on `sweep36`. **`temp=0.25`** wins decisively.

### 4C. `steer.gguf` Ablation (`relaxed`, `temp=0.25`, 65 controls loaded)
| Run | Steer | Empty | Runaway | Drops | WER (P/W) | WeSpk (all / exp) | Breath | Stalls |
|---|---|---:|---:|---:|---|---|---:|---:|
| `r4_sw_t025` | off | 0 | 0 | `0` | `0.0355/0.0284` | `0.6970 / 0.7686` | `0.06960` | 0 |
| **`r4_sw_steer`** | **on** | **0** | **0** | `1`* | **`0.0390/0.0390`** | `0.6824 /` **`0.7736`** | `0.06677` | **0** |

*Decision:* Kept `--steer` for the frozen tuned baseline (passed every keep gate: `empty=0`, `runaway=0`, `WER Δ +0.0035 ≤ +0.01`, expressive WeSpeaker `+0.0050 ≥ -0.04`). *Note:* On the full 120-clip `r4_tuned_gpu` run, **`drops` was `0/120`**.

---

## 5. Frozen Tuned No-Training Baseline & Stock-Anchored Kill-Gate Floors

**Frozen `r4_tuned_gpu` Config (controls R5 challengers & Pilot/V1 blind A/B):**
- Engine: `zonos3-lean` (`--gpu-decoder`, `VOICEAI_THREADS=3`, `ZAC_THREADS=6`)
- Compressor: `relaxed` (`-58.0 dBFS / 500.0 ms`)
- Sampling: `temperature=0.25`, `silence_prefill_frames=1`
- Steering: `steer.gguf` enabled (65 directions from `/v2/controls`)

**Remaining Stock Mini Gaps (What R5 Challengers / Future Distillation Must Beat):**
1. **`short_ack` word accuracy:** Whisper WER is still **`32.6%`** (Parakeet `19.6%`) across `1–4` word replies (`Jett`, `Savannah`, `Imogen`).
2. **Leading near-silence:** Raw TTFA is `129 ms`, while audible TTFA (`≥ -45 dBFS`) is **`424 ms` p50 / `975 ms` p95** (~295–790 ms of leading quiet inside Mini).
3. **Inline nonverbal tags (`[breath]`, `[sigh]`, `[laugh]`, `[whisper]`, custom cues):** Stock Mini only approximates mood/whisper via `steer.gguf`; it cannot act inline bracketed events.

**Per-Voice WeSpeaker Kill-Gate Floors (anchored to `r4_stock_gpu`):**
| Voice | Stock WeSpk | Neutral Floor (`-0.02`) | Expressive Floor (`-0.04`) |
|---|---:|---:|---:|
| Savannah | `0.7615` | `0.7415` | `0.7215` |
| Imogen | `0.7738` | `0.7538` | `0.7338` |
| Jett | `0.7826` | `0.7626` | `0.7426` |
| Cillian | `0.6687` | `0.6487` | `0.6287` |
| Wyatt | `0.6926` | `0.6726` | `0.6526` |
| Rupert | `0.7445` | `0.7245` | `0.7045` |

---

## 6. Human Blind-Listening Verdict (Stop Rule A)

After listening through `data/voice_lab/eval_v1_runs/r4_stock_vs_tuned_blind.html` (36 masked A/B pairs across all 6 voices), the user reported:

> *"none of them have any emotion, some are heavily robotic, and most are a tie"*

- **Decision:** **Stop Rule A is CLEARED / DISPROVED.** Inference-time tuning of `zonos3-lean` (`relaxed` dead-air compressor + `temperature=0.25` + `steer.gguf`) improves word accuracy and restores pauses acoustically, but it **does not** produce genuine emotion or eliminate robotic artifacts.
- **Next gate:** Proceed directly to **R5** (\$0 local challenger bake-off) and **R6** (multi-engine blind HTML listening room) to evaluate **Stop Rule B** before authorizing any cloud training spend.
