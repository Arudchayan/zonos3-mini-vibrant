# ZONOS3-Mini-Expressive · 1 → 100 Master Plan & Pre-Training Readiness

**Status (2026-12-26):** **R1–R5 COMPLETE · PHASE 1 (STAGE 0) PASSED (`$0.33` H100, `120/120` clean, `6/6` ZAC-1 parity, `67.5%` QC yield, `0` tag leaks)** — see [`docs/STAGE0_TEACHER_SMOKE.md`](STAGE0_TEACHER_SMOKE.md), [R5 bake-off](R5_CHALLENGER_BAKEOFF.md), and R6 blind room `data/voice_lab/eval_v1_runs/r6_bakeoff_blind.html`. Ready to launch **Phase 2 (Stage 1 Pilot)**.

## North-Star End Goals ("100")

1. **VoiceAI Product Target (Dell G15 — `i5-11400H`, 32 GB RAM, `RTX 3050 4 GB`):**
   - Drop-in 44.1 kHz expressive model running at **≤120 ms TTFA / ≤0.18× RTF** (hybrid `--zac-gpu`) or **≤165 ms TTFA / ≤0.45× RTF** (CPU-only), **≤800 MiB** server RSS.
   - Preserves all **6 VoiceAI voices** (`Savannah`, `Wyatt`, `Jett`, `Rupert`, `Imogen`, `Cillian`), eliminates Wyatt's short-utterance empty-audio bug, and lifts Breathing & Emotion from **58–59 → ≥82/100** with **≥75% blind human preference** over the tuned no-training `zonos3-lean` baseline.
2. **Open-Source / Hugging Face Release:**
   - Publish an ungated **Apache-2.0** repo (`ZONOS3-Mini-Expressive`: BF16 weights + quantized `backbone-ptq.gguf` + reproducible eval benchmark + side-by-side playground) and clean up `zonos3-lean`'s `changes.patch` as an upstream PR to `Zyphra/ZONOS3-Mini` (`servers/ggml`).
   - Differentiators: dual-mode control (canonical + custom freeform `[stage directions]` coexisting with zero-shot speaker embeddings and `steer.gguf`), adversarial word-integrity benchmarking, and quantized-first GGUF gating.

## Verified Compute & Signed-In Platform Inventory (2026-12-25)

| Platform | Signed-In Account | Available | Role (Respecting Kernel Lock-In) |
|---|---|---|---|
| **Modal** | `arudchayan01` (Starter) | **\$100.20** (\$50/mo cap → **\$20.20** left before Dec 31) | **Hopper `sm_90a` teacher** (`zonos3-serve`, `q8`, pre-downloaded via <\$0.05 CPU Volume job + `QUACK_CACHE_DIR`) |
| **Hugging Face** | `ArudchayanMAN` | **\$50.00** | **V1 H200 teacher** (\$5.00/h) + **A100/L4 student training** (\$2.50/\$0.80/h; avoids Hopper FLA Triton GDN backward bug) |
| **Google Colab Pro** | `arudchayan01@gmail.com` (`CO PRO`) | **~199.92 CU** | **Independent QC / ASR / speaker scoring / preprocessing** (Blackwell G4 96 GB) |
| **Local Laptop** | Dell G15 (`i5-11400H`, 32 GB, `RTX 3050 4 GB`) | Unlimited (**\$0**) | **R1–R6 baselines, challenger bake-off, quantized GGUF gating, blind listening** |

*(Note: Real free VRAM on the Dell G15 during normal desktop use is ~1,462–1,722 MiB alongside 710 MiB GPU Parakeet ASR. Any GPU challenger >1.0 GB VRAM must be tested in Mode A [alongside GPU Parakeet] and Mode B [Parakeet on CPU 4T, freeing the 3050 for TTS].)*

## Verified Dec 2026 Open-Weight Expressive TTS Landscape

- **Ecosystem novelty:** Zero expressive `ZONOS3-Mini` fine-tunes/LoRAs and zero `ZONOS3-Small` distills exist on HF/GitHub (only quants/pruning + 1 Egyptian dialect FT; Zyphra GH Issue #1 gives no date/PR/target size).
- **Verified white space:** For pure-CPU / ultra-low-VRAM (`0–254 MiB` VRAM, 44.1 kHz, Apache-2.0, 6-voice cloning, `<200 ms` TTFA, controllable inline tags), no open model solves all requirements.
- **Serious \$0 challengers to benchmark locally before any training:**
  - `Ming-3.0-tts-0.5B` (`audio-cpp/Ming-3.0-TTS-0.5B-GGUF` `Q8_0`/`Q4_K`, MIT, 44.1 kHz, 14 inline tags + freeform control, GPU-only ~1.5–1.9 GB VRAM).
  - `Lure-TTS-Turbo` (0.6B, Apache-2.0, 24 kHz, 36 inline `(...)` tags + freeform `instruct`, GPU-only).
  - `Supertonic 3` (99M ONNX NAR, 44.1 kHz, OpenRAIL-M, `<laugh/breath/sigh>`, 10 fixed presets, CPU ~0.31× RTF).
  - Optional reference floors: `NeuTTS Mini 1` (1.07% EN WER, gated rev-cap, no inline tags), `Goldfinch` (24.9M / 44 MB, 1 fixed voice, spontaneous cues, Apache-2.0 + GPL-3.0 `espeak-ng`), and local `Tiny Speech 0.1` (`Silencio-2` / Pocket 18M, already blocked on word integrity).
- **Rejected:** `Phonon 31M/13M` (no public trainer/tags/cloning), `Kitten-TTS-2 1.7B` (Stellon license cap/reg), `Pokka Mini`/`Kokoro-82M`/`Soprano-80M` (no inline acting tags), `Orpheus-3B`/`Maya1`/`Higgs`/`Dia2`/`CSM`/`CosyVoice3`/`S1-mini` (exceed 4 GB VRAM or NC license).

## Key Technical Ideas

1. **Direct Un-Delayed ZAC-1 Distillation:** Capture `ZONOS3-Small`'s raw `ev.codes` (`int16[F,10]`, 15 Hz, already un-delayed) and 44.1 kHz lossless FLAC in one pass — zero codec round-trip loss for Mini, plus reusable FLACs for an optional Pocket 18M companion at \$0 extra teacher cost.
2. **Two-Tier Acting Grammar:** Tier 1 canonical cues (`[breath]`, `[sigh]`, `[laugh]`, `[chuckle]`, `[gasp]`, `[whisper]`, `[pause:x]`) + Tier 2 custom freeform natural-language cues (holding out 20% unseen to prove real generalization).
3. **Contrastive Negative Training:** 15% untagged literal-word negatives (`"breath"`, `"laugh"`, `"sigh"`, `"whisper"`, `"gasp"`, `"chuckle"`) so Mini separates bracketed directions from literal speech (`0%` read-aloud tags, `≥95%` literal retention).
4. **Neutral-Anchor Speaker Locking:** Always prompt `ZONOS3-Small` with a neutral reference clip for emotional renders; mix 15–20% clean `CC0`/`CC-BY` human speech (strictly zero `cc-by-sa`) + 24+ Voice-Design synthetic speakers.
5. **Pipeline-First De-Clogging:** Fix `_StreamingDeadAirCompressor` (`-45 dBFS / 180 ms` in `src/voiceai/tts/kokoro.py` clipping soft breaths/pauses) and greedy `temperature=0.0` before spending \$1.

---

## Pre-Training Readiness Checklist (`R1 → R6`, 100% Local, \$0)

| Step | Deliverable | Pass / Green-Light Criterion |
|---|---|---|
| **R1** | Freeze `benchmarks/data/eval_v1.jsonl` (120 unseen prompts = 6 voices × 20) + `eval_v1.manifest.json` + lossless 44.1 kHz reference WAVs | Zero overlap w/ existing `TTS_PROMPTS` or future training data; SHA-256 pinned; 24 neutral / 36 expressive (12 custom) / 24 adversarial / 18 short_ack / 18 literal_negative. |
| **R2** | Install isolated local eval deps (`faster-whisper` using cached local `whisper-public-small-en`, `pyloudnorm`, independent ONNX speaker verifier beside MECT `spk-encoder-cli.exe`) | Deterministic 6-clip smoke check; zero edits to `pyproject.toml`/`uv.lock`. |
| **R3** | Unified `benchmarks/bench_eval_v1.py` + generalized offline CSP-hardened `benchmarks/build_blind_room.py` | End-to-end schema-validated smoke run on `zonos3-lean` + `kokoro-int8` (native 24–44.1 kHz, dual WER, MECT + independent sim, `-23 LUFS`, raw & audible TTFA, breath-floor ratio, blind HTML SHA-256 verified). |
| **R4** | Full 120-clip `zonos3-lean` baseline (CPU-only & `--zac-gpu`) + compressor ablation (`-45/180` vs `-58/500` vs bypass) + `temp` sweep (`0.0/0.25/0.40/0.55`) + `short_text`/`prefill` Wyatt check + `steer.gguf` sweep + idle AVX2 / PR #17 check | Single frozen **Tuned No-Training `zonos3-lean` Baseline** with per-voice WER/sim/TTFA/RTF/RAM floors. |
| **R5** | Local \$0 challenger bake-off on `eval_v1.jsonl`: `Ming-3.0-TTS-0.5B-GGUF` (`Q8_0`/`Q4_K`, Mode A & B), `Lure-TTS-Turbo` (Mode A & B), `Supertonic 3` (CPU), `Tiny Speech 0.1` (+ optional `NeuTTS Mini 1`/`Goldfinch`) | Complete apples-to-apples matrix with live WDDM VRAM coexistence telemetry. |
| **R6** | Blind human listening gate (≥36–48 LUFS-matched pairs/groups across 6 voices) | Evaluate Stop Rules A & B below before unlocking Stage 0. |

### Mandatory "DO NOT TRAIN" Stop Rules (Checked at R6)

- **Stop Rule A (Tuned No-Training Mini Wins) — CLEARED / DISPROVED (2026-12-26):** User blindly reviewed `r4_stock_vs_tuned_blind.html` and reported *"none of them have any emotion, some are heavily robotic, and most are a tie."* Tuning alone does not meet the bar; proceed to R5/R6.
- **Stop Rule B (Zero-Training Challenger Wins):** `Ming-3.0-TTS-0.5B-GGUF` or `Lure-TTS-Turbo` achieves **audible TTFA ≤250 ms**, **RTF ≤0.35×**, **zero shared-VRAM spill** (Mode A, or Mode B if CPU Parakeet is accepted), **WER ≤2.5%**, **0% tag leaks/EOS drops**, **independent 6-voice sim ≥ stock Mini − 0.02**, and **≥75% blind human preference over Tuned `zonos3-lean`** → **adopt it for VoiceAI** (only distill Mini if a 0-VRAM pure-CPU 44.1 kHz Apache-2.0 HF release is still desired).

---

## Phases 0–5 (1 → 100 Roadmap)

| Phase | Steps | Scope & Compute | Hard Spend Cap | Go / No-Go Gate |
|---|---|---|---|---|
| **Phase 0 (R1–R6)** | 1–15 | Local baselines, compressor/temp/steer sweep, \$0 challenger bake-off, blind listen (Dell G15) | **\$0** | Pass Stop Rules A & B; lock R4/R5 floors |
| **Phase 1 (Stage 0)** | 16–30 | CPU pre-download `q8` (~65 GiB) to Modal Volume (<\$0.05) + H100 smoke (120 clips, FLAC + `ev.codes`) + local ZAC-1 decode parity | **Modal ≤\$5.50** · **HF \$0** · **Colab ≤5 CU** | Abort if `<10` clean h/GPU-h, 6 voices drift, or tag read-aloud `>10%`; fallback to WAV re-encode if ZAC-1 SNR `<18 dB` |
| **Phase 2 (Stage 1)** | 31–55 | Pilot 12–15 clean h (Modal H100) + independent QC (Colab G4) + `lora-all` vs `full` A/B (HF A100/L4, `--qb-update false --p-embedding 0.9 --p-reference 0.0 --no-normalize`) + RTN GGUF export & blind A/B (≥30 pairs) | **Modal ≤\$10.00** (Dec cum ≤\$15.50) · **HF ≤\$7.00** · **Colab ≤35 CU** | Kill if QC yield `<50%`, `<65%` blind win over Tuned Mini, WER `>3.0%`, any tag read-aloud, literal `<95%`, speaker Δ `< -0.03/-0.05`, or Wyatt fails |
| **Phase 3 (Stage 2)** | 56–80 | V1 90–120 clean h dual-format corpus (HF H200, 32 slots) + QC (Colab G4 + 50-clip human audit) + V1 Mini train (HF A100) + RTN GGUF + blind eval (60–120 pairs) | **HF ≤\$41.00** (cum ≤\$48/\$50) · **Modal Jan ≤\$5** · **Colab ≤115 CU** (cum ≤155 CU) | WER ≤2.5%, 0% read-aloud/EOS fails, Δ ≥-0.02/-0.04/-0.015 vs stock, ≥75% blind win (≥82/100 B&E), RTF ≤0.18×/0.45×, RSS ≤800 MiB |
| **Phase 4** | 81–92 | VoiceAI integration (offline pytest + 5-min soak + live room validation when quiet) + `zonos3-lean` upstream `changes.patch` PR | **\$0** | Full regression pass + dynamic `experts.bin` repack |
| **Phase 5 (Stage 3)** | 93–100 | HF Apache-2.0 release (`ZONOS3-Mini-Expressive`) + optional reserve: 3A V2 polish OR 3B Pocket 18M on archived V1 FLACs (\$0 teacher cost) | **Modal ≤\$35.00** (keeps ≥\$44.70 reserve) | 3A: stop if `<+3%` win/\$15; 3B: ≤1.5% adversarial WER & 0 dropped clauses/repeats/EOS hangs |

### Budget Summary Through V1 Release (Stages 0 → 2)
- **Modal:** ≤ **\$15.50** (Dec, under \$20.20 cap) + ≤ \$5 Jan overflow → **~\$80+ reserve**
- **Hugging Face:** ≤ **\$48.00** / \$50.00
- **Colab Pro:** ≤ **155 CU** / ~199.92 CU
- **Out-of-pocket cash:** **\$0**
