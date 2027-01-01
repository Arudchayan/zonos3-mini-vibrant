---
title: ZONOS3-Mini-Vibrant Audio Showcase
emoji: 🎧
colorFrom: green
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: "Side-by-side audio: 633 MiB Vibrant vs Stock & 61B"
tags:
  - tts
  - audio-showcase
  - zonos3
  - activation-steering
  - distillation
  - speech
base_model: Zyphra/ZONOS3-Mini
---

# ZONOS3-Mini-Vibrant — Audio Showcase

> **Independent release:** This Space showcases an unofficial, community fine-tune. It is not affiliated with, sponsored by, or endorsed by Zyphra, Inc.

Zero-GPU static Space comparing **ZONOS3-Mini-Vibrant (`633 MiB` Q4_0/Q8_0-mix GGUF + `25 KB` Layer-9 `steer_v15.gguf`)** directly against **Stock `Zyphra/ZONOS3-Mini`** and the **61B Teacher (`Zyphra/ZONOS3-Small`)** across all 24 loudness-matched (`-23 LUFS`, `44.1 kHz`) synthetic demo prompts (72 WAV clips). These are pre-recorded Seed 1 showcase clips generated before later adapter fixes and include failure cases. The card 01 Vibrant clip was regenerated with the released v1.5.3 checkpoint (Savannah, seed 4), with 0.14 s of leading silence trimmed and a 20 ms fade-in.

The [v1.5.4 report and numeric results](https://github.com/Arudchayan/zonos3-mini-vibrant/releases/tag/v1.5.4) describe separate experiments. In 400 matched pairs, corpus WER went from 4.23% to 3.32% (change −0.92 percentage points, 95% interval [−2.34, +0.13]). WeSpeaker fell by 0.035. These results do not rank the showcase clips.

## Two Modes

1. **Side-by-Side Showcase (default):** Play **Stock ZONOS3-Mini**, **ZONOS3-Mini-Vibrant**, and **61B Teacher** side by side with category filters (`Featured`, `All`, `Expressive & Whispers`, `Short Acks`, `Neutral`, `Literal Negative`, `Adversarial`), highlighted inline `[cue]` tags, and mutually exclusive audio playback.
2. **Blind Ear Test:** Shuffles Stock, Vibrant, and 61B into **Clip A / B / C** per card. Pick your favorite (or Tie) to **reveal instantly** in-browser with a live personal scoreboard — no JSON download required.

## Links

- **Model Weights & GGUFs:** [`ArudchayanMAN/ZONOS3-Mini-Vibrant`](https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant)
- **Technical Report (PDF):** [`ZONOS3-Mini-Vibrant_Technical_Report.pdf`](https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant/blob/main/ZONOS3-Mini-Vibrant_Technical_Report.pdf)
- **Scrubbed Synthetic Dataset:** [`ArudchayanMAN/zonos3-vibrant-zac1`](https://huggingface.co/datasets/ArudchayanMAN/zonos3-vibrant-zac1)
- **GitHub & LaTeX Source:** [`Arudchayan/zonos3-mini-vibrant`](https://github.com/Arudchayan/zonos3-mini-vibrant)

## Security & Provenance

- Runs on the free `sdk: static` tier with strict zero-inline CSP (`default-src 'none'; script-src 'self'; style-src 'self'; media-src 'self' https://*.hf.co https://*.huggingface.co data: blob:`).
- Zero telemetry or server uploads; Blind Ear Test picks stay in your browser's `localStorage`.
- All 72 hosted WAV clips use synthetic **Zyphra default voices only** (zero real-human or private audio). See [`PROVENANCE_AND_PRIVACY.md`](PROVENANCE_AND_PRIVACY.md).

## Attribution

Built on **Zyphra's [`ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini)** and **[`ZONOS3-Small`](https://huggingface.co/Zyphra/ZONOS3-Small)** (Apache-2.0 weights; [`Zyphra/ZONOS3`](https://github.com/Zyphra/ZONOS3) MIT-licensed runtime, Copyright (c) 2026 Zyphra, Inc.). This is an independent, unaffiliated fine-tune and is not endorsed by Zyphra.
