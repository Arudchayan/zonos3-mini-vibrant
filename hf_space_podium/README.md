---
title: ZONOS3-Mini-Vibrant Podium Arena
emoji: 🎧
colorFrom: indigo
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Zero-GPU blind podium TTS ranking (ties + Cue Hit)
tags:
  - tts
  - audio-evaluation
  - blind-listening
  - zonos3
  - activation-steering
  - distillation
  - speech
base_model: Zyphra/ZONOS3-Mini
---

# ZONOS3-Mini-Vibrant Podium Arena (`$0` Static Space)

Zero-GPU, static blind listening room for **community multi-rater validation** of [ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) V1.5 (`v15-q4_0-exp-q8_0-mix.gguf` + 5-direction `steer_v15.gguf`).

Why `sdk: static`?
- **Runs on the free static tier** with no backend or GPU.
- **Strict security & blindness**: SHA-free zero-inline Content Security Policy (`default-src 'none'; script-src 'self'; style-src 'self'; media-src 'self' https://*.hf.co https://*.huggingface.co data: blob:`), no external CDNs, no inline event handlers, no answer key ever shipped or referenced by the Space.
- **Zero telemetry**: all ratings stay in your browser's `localStorage` until you voluntarily click **Download JSON** or **Copy JSON**.

## Current Validation Status

The initial 24-card blind deck (`n = 24` cards, 3 anonymous engines: stock baseline, V1.5 + `steer_v15.gguf`, and 61B teacher) produced:
- `v15_steer_s1` vs `v1_base_stock_p3`: **13–2** (9 ties, exact two-sided binomial `p = 0.007385`)
- `v15_steer_s1` vs `v1_teacher_61b_ceiling`: **6–7** (11 ties, `p = 1.000000`)
- Mean podium rank (`1` = best): teacher `1.4583`, V1.5 steered `1.5417`, stock `2.3333`

**Limitation:** The initial 24-card deck has `n = 1` author-rater, and expressive `Cue Hit?` was left unrated (`0/10`). Submit downloaded JSON ratings to add independent listeners.

## How to Use

1. Play each clip (`Clip A`, `Clip B`, `Clip C`) using keys `1`–`3` (or the play buttons). Only one clip plays at a time.
2. Assign **Podium ranks (`1st / 2nd / 3rd`)**. **Ties are allowed** (e.g., two clips at `1st`, or press `T` for All Tied).
3. On `expressive` cards, rate **`Cue Hit?`** (`Yes [Y]`, `Partial [P]`, or `No [N]`) for whether the inline `[cue]` landed naturally.
4. Optionally mark defects (`dropped_word`, `repeated_word`, `tag_read_aloud`, `voice_drift`, `clipped_breath`, `robotic`) or expand the 5-axis rating panel.
5. Click **Download JSON** (or **Copy JSON**) and submit the file to the project's community validation thread. Exported JSON files contain **no audio and no PII** — compatible directly with `benchmarks/build_blind_room.py:unblind_podium_answers`.

## Staging Audio Clips (Do NOT Commit 29 MiB Base64 HTML)

The live Hugging Face Space hosts the 24 approved synthetic Zyphra-default-voice cards (`deck.json` + `audio/*.wav`). The GitHub source repository intentionally ships only `deck.sample.json` (metadata only, zero embedded WAVs). To stage approved public/synthetic clips into `audio/` + `deck.json` before deploying a Space copy:

```powershell
# PowerShell (dry run first to inspect voice license flags & blindness checks)
uv run python release/hf_space_podium/build_space_deck.py `
  --blind-html data/voice_lab/eval_v1_runs/v15_wave3_podium_blind/blind_room.html `
  --key data/voice_lab/eval_v1_runs/v15_wave3_podium_blind/blind_key.json `
  --out-dir release/hf_space_podium/staged_deck `
  --dry-run
```

Read **[PROVENANCE_AND_PRIVACY.md](PROVENANCE_AND_PRIVACY.md)** before uploading any audio file to a public Space. Never upload private user recordings, room captures, real-human clones, or answer keys.

## Credits & Upstream Attribution

This evaluation Space builds on **[ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini)** by **Zyphra, Inc.** ([GitHub](https://github.com/Zyphra/ZONOS3) · [arXiv:2611.16525](https://arxiv.org/abs/2611.16525)).
- Upstream `Zyphra/ZONOS3` repository is licensed under the **MIT License** (`Copyright (c) 2026 Zyphra, Inc.`), with third-party components documented in its `NOTICE` (including Apache-2.0 `NeMo-text-processing` and `FuseAlign`).
- This Space UI, staging script, and reproducibility tooling are released under **Apache-2.0**.
