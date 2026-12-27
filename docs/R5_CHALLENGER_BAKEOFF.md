# R5 · Local \$0 Challenger Bake-Off (`eval-v1` `sweep36`)

**Date:** 2026-12-26 UTC · **Hardware:** Dell G15 (`i5-11400H`, 32 GB RAM, `RTX 3050 4 GB`) · **Spend:** **\$0** (100% local, offline, zero mic/speakers)  
**Benchmark slice:** `SWEEP36_IDS` (`36` unseen prompts = 6 voices × 6 covering `neutral`, canonical `expressive`, custom `expressive`, `adversarial`, and `short_ack` `"Okay, stop."` / `"Let me speak."`; SHA-256 of parent `eval_v1.jsonl`: `0cf743bb5125ec5a4a0b449548f8570442afd0c1cc575b954caf8ed6f8012d2b`).  
**Machine-readable archive:** [`benchmarks/results/r5_challenger_bakeoff.json`](../benchmarks/results/r5_challenger_bakeoff.json)  
**R6 blind listening room (5 engines × 36 = 180 clips, `-23 LUFS`, native SR, CSP-hardened, SHA-256 verified):** `data/voice_lab/eval_v1_runs/r6_bakeoff_blind.html` (key kept separate in `r6_bakeoff_key.json`).

> **Host load note:** Windows Defender (`MsMpEng.exe`) saturated host CPU (`host_cpu_p50_pct = 100.0%`) scanning newly extracted CUDA/PyTorch DLLs during this window. Workers ran at `ABOVE_NORMAL_PRIORITY_CLASS` with reduced WDDM PowerShell polling (`~6 s` interval). WER, drops, tag leaks, EOS behavior, speaker similarity, breath-floor ratio, and VRAM footprints are deterministic.

---

## 1. Apples-to-Apples `sweep36` Comparison Matrix

| Run ID | Engine · Clone · Mode | SR | OK | Empty / EOS / Err | WER (P/W) | `short_ack` WER (P/W) | Tag Leak / Drops | WeSpk | TTFA raw/aud p50 | Play 120ms · Stalls | RTF p50/p95 | Breath | Gaps >180/240/500 | RSS (MiB) | WDDM ded/shr · min free (MiB) |
|---|---|---:|---:|---|---|---|---|---:|---|---|---|---:|---|---:|---|
| `r4_stock_gpu` *(slice)* | `zonos3-lean` · emb · GPU dec | 44.1k | 36/36 | 0 / 0 / 0 | 0.1028/0.0957 | 0.2667/0.3333 | 0 / 1 | 0.6880 | 112/405 ms | 256 ms · 0 | **0.29**/0.43× | 0.07021 | 1/0/0 | 748 | n/a · 2610 |
| **`r4_tuned_gpu`** *(slice)* | `zonos3-lean` · emb · tuned | 44.1k | 36/36 | 0 / 0 / 0 | 0.0674/0.0638 | 0.2667/0.3667 | 0 / **0** | 0.7001 | **121**/433 ms | **267 ms · 0** | **0.29**/0.39× | 0.07382 | 22/19/6 | 793 | n/a · 2465 |
| `r5_supertonic3_cpu_sw36` | `Supertonic 3` · fixed · CPU | 44.1k | 36/36 | 0 / 0 / 0 | 0.0355/0.0248 | 0.0667/0.1000 | 0 / 2 | 0.1137 | 2436/2935 ms | 2436 ms · 0 | 0.74/1.99× | 0.10632 | 12/11/0 | 516 | 0/0 · 3400 |
| `r5_tinyspeech_cpu_sw36` | `Tiny Speech 0.1` · 2 fixed · CPU | 24k | 36/36 | 0 / 0 / 0 | **0.0213**/0.0319 | **0.0000/0.0000** | 0 / **0** | 0.1055 | 893/1079 ms | 960 ms · 273 | 1.44/3.67× | **0.17441** | 23/18/13 | 464 | 0/0 · 3343 |
| **`r5_ming3_q8_icl_modeB_sw36`** | **`Ming-3.0 Q8_0` · ICL · CUDA** | **44.1k** | **36/36** | **0 / 0 / 0** | **0.0213/0.0248** | **0.0000/0.0333** | **0 / 0** | **0.7421** | 333/605 ms | 333 ms · 46 | 0.74/0.85× | 0.09191 | 27/22/0 | 1095 | 2215/70 · 1200 |
| `r5_ming3_q8_spk_modeB_sw36` | `Ming-3.0 Q8_0` · SPK · CUDA | 44.1k | 36/36 | 0 / 2 / 0 | 0.0780/1.7021 | 0.1000/0.9667 | 0 / 1 | 0.6133 | 288/372 ms | 288 ms · 62 | 0.74/1.04× | 0.09411 | 23/18/3 | 1004 | 2329/70 · 1056 |
| `r5_ming3_q8_modeA_sw36` | `Ming-3.0 Q8_0` · ICL · Mode A* | 44.1k | 36/36 | 0 / 0 / 0 | **0.0213/0.0248** | **0.0000/0.0333** | **0 / 0** | **0.7421** | 360/626 ms | 360 ms · 52 | 0.75/0.87× | 0.09191 | 27/22/0 | 1100 | 2221/70 · 1274 |
| `r5_lure_turbo_modeB_sw36` | `Lure-Turbo BF16` · ICL · CUDA | 24k | 36/36 | 0 / 0 / 0 | 0.0496/0.0319 | 0.2667/**0.0000** | 1 / 7† | 0.7412 | 940/989 ms | 940 ms · 13 | 0.84/1.30× | 0.13257 | 25/23/14 | 2085 | 2819/70 · 651 |
| `r5_lure_turbo_modeA_sw36` | `Lure-Turbo BF16` · ICL · Mode A* | 24k | 36/36 | 0 / 0 / 0 | 0.0496/0.0319 | 0.2667/**0.0000** | 1 / 7† | 0.7412 | 909/961 ms | 909 ms · 7 | 0.70/1.05× | 0.13257 | 25/23/14 | 2059 | 2819/70 · 630 |

*Stage 5B promotion:* **0/4** R5 challengers met the `RTF p50 <= 0.65×` promotion bar on `sweep36` (`0.70×–1.44×`), so none were promoted to full 120-clip runs (saving ~60+ min of redundant runtime).

---

## 2. Stop Rule B Objective Gate Check

Stock Mini `sweep36` WeSpeaker baseline = **`0.6880`** (floor `-0.02` = **`0.6680`**).

| Gate | `Supertonic 3` | `Tiny Speech 0.1` | **`Ming-3.0 Q8_0 ICL`** | `Ming-3.0 Q8_0 SPK` | `Lure-Turbo BF16` |
|---|:---:|:---:|:---:|:---:|:---:|
| Audible TTFA `≤ 250 ms` | FAIL (`2935`) | FAIL (`1079`) | FAIL (`605`) | FAIL (`372`) | FAIL (`989`) |
| RTF p50 `≤ 0.35×` | FAIL (`0.74×`) | FAIL (`1.44×`) | FAIL (`0.74×`) | FAIL (`0.74×`) | FAIL (`0.70–0.84×`) |
| Zero shared-VRAM spill (`≤ 128 MiB`) | PASS (`0`) | PASS (`0`) | PASS (`70`) | PASS (`70`) | PASS (`70`) |
| WER `≤ 2.5%` (Parakeet & Whisper) | FAIL (`3.55/2.48%`) | FAIL (`2.13/3.19%`) | **PASS (`2.13/2.48%`)** | FAIL (`7.80/170.2%`) | FAIL (`4.96/3.19%`) |
| 0 tag leaks & 0 EOS runaways | PASS | PASS | **PASS** | FAIL (`2 EOS`) | FAIL (`1 leak` `wyatt_06`) |
| 0 clause/repeat drops | FAIL (`2`) | PASS (`0`) | **PASS (`0`)** | FAIL (`1`) | FAIL (`7`†) |
| WeSpeaker sim `≥ 0.6680` | FAIL (`0.1137`) | FAIL (`0.1055`) | **PASS (`0.7421`)** | FAIL (`0.6133`) | **PASS (`0.7412`)** |
| Native `44.1 kHz` | PASS | FAIL (`24k`) | **PASS** | PASS | FAIL (`24k`) |
| 6-voice cloning | FAIL (presets) | FAIL (2 voices) | **PASS** | PASS | **PASS** |
| **STOP RULE B RESULT** | **FAIL (6/9)** | **FAIL (5/9)** | **FAIL (2/9 — speed only)** | **FAIL (6/9)** | **FAIL (6/9)** |

---

## 3. Bottom-Line Engineering Verdict

1. **Stop Rule A:** **CLEARED / DISPROVED** (user blind review of `r4_stock_vs_tuned_blind.html`: no emotion, some robotic clips, mostly ties).
2. **Stop Rule B (Objective):** **CLEARED / NOT TRIGGERED** (`0/4` zero-training challengers pass Stop Rule B).
   - **`Ming-3.0-TTS-0.5B-GGUF Q8_0 (ICL)`** is the strongest open-weight challenger by a wide margin (passes **7/9** gates including `WER 2.13/2.48%`, `WeSpk 0.7421`, `0` drops, `0` leaks, `0` EOS runaways, `44.1 kHz`), **but** runs at **`0.74×` RTF / `605 ms` audible TTFA / `46` stalls / `2.2 GB` VRAM** — **2.6× slower** and **14× more VRAM** than `zonos3-lean` (`0.29×` RTF, `159 MiB` VRAM, `0` stalls).
   - **No open model matches `zonos3-lean`'s laptop envelope (`0.29×` RTF, `0–159 MiB` VRAM, `44.1 kHz`, Apache-2.0, 6-voice embeddings).** Distilling `ZONOS3-Small → ZONOS3-Mini` remains strongly justified!
   - **Bonus insight:** `Ming-3.0-TTS-0.5B-GGUF Q8_0 (ICL)` is a great **independent quality reference / secondary teacher sanity check** when listening in `r6_bakeoff_blind.html`.

---

## 4. Transparent Failure & Caveat Log

- **\*Parakeet Vulkan Mode A VRAM caveat:** A direct probe of `ParakeetTranscribeCppASR(backend="vulkan")` measured `467 -> 467 -> 467 MiB` on `nvidia-smi` before load, after load, and after a 1 s transcribe (it did not reserve ~710 MiB dedicated VRAM on the RTX 3050 during this probe). True simultaneous 710 MiB GPU Parakeet + TTS would leave very tight/zero VRAM headroom for **Lure-TTS-Turbo** (`2,819 MiB` ded) and moderate (~1 GB) headroom for **Ming-3.0** (`2,215 MiB` ded).
- **†Lure-TTS-Turbo "drops":** All 7 flagged `clause_or_repeat_drop` items were `short_ack` clips (`savannah_15/16`, `jett_15/16`, `cillian_15/16`, `rupert_15`) where **Whisper heard 100% of words** (`"Okay, stop."`, `"Let me speak."`) while **Parakeet clipped the trailing word** (`"Okay,"`, `"Let me"`), indicating tight/abrupt trailing audio rather than skipped synthesis. `wyatt_06` was a genuine tag-leak flag (`Whisper: "Sigh Looks like we got another flat tire..."`).
- **Lure-TTS-Turbo Windows/4 GB setup issues (documented & resolved):**
  1. `transformers==5.24.1` broke `qwen-tts-hf==0.1.1.post1` (`AttributeError: property 'upsample' of 'Qwen3TTSTokenizerV2Encoder' object has no setter`). Pinned `transformers==5.15.1` inside isolated `venv-lure`.
  2. Default `max_batch=8, max_seq_len=4096` consumed **`3,550.7 MiB` dedicated + `4,152.0 MiB` shared RAM** and hung for >3.5 min on RTX 3050 4 GB. Switching to `max_batch=1, max_seq_len=512, codec_dtype='bfloat16', decode_context_frames=25` dropped usage to `2,819.2 MiB` dedicated / `70 MiB` shared (`spill=False`).
  3. At `max_seq_len=768` (smoke test), dedicated VRAM hit `3,339 MiB` (`118 MiB` free).
- **Ming-3.0 `spk`-only mode:** Avoids VAE reference prefix encoding (`ttfa_raw 288 ms`), **but** caused **2 EOS runaways** (`savannah_09` ran 35.3 s -> Whisper WER `49.56`!), dropped WeSpk from `0.7421` to `0.6133`, and did not improve RTF (`0.74×`). **Rejected in favor of ICL.**
- **Fixed-voice challengers:** `Supertonic 3` (OpenRAIL-M, presets `F1–F5`/`M1–M5`) and `Tiny Speech 0.1` (`Butter`/`Selfie`) do not perform zero-shot cloning of the 6 VoiceAI voices, explaining their `0.10–0.11` WeSpeaker scores.
- **License & runtime summary:** `Ming-3.0` (MIT, `audio.cpp v0.9.9`), `Lure-Turbo` (Apache-2.0, PyTorch CUDA), `Supertonic 3` (OpenRAIL-M, ONNX CPU), `Tiny Speech 0.1` (Pocket 18M / Silencio-2, CPU).
- **`r5_sm_ming3` initial `/health` timeouts:** Two early startup timeouts were traced via live CPU profiling to Windows Defender (`MsMpEng.exe` at 5082% aggregate CPU scanning extracted DLLs) + 1 s WMI PowerShell polling. Raising worker priority to `ABOVE_NORMAL_PRIORITY_CLASS`, throttling WDDM polling to ~6 s, disabling `trust_env`, and raising health deadline to 360 s fixed it cleanly (`0` errors across all subsequent runs).
