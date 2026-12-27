---
license: apache-2.0
base_model: Zyphra/ZONOS3-Mini
language:
- en
pipeline_tag: text-to-speech
tags:
- tts
- expressive-speech
- distillation
- gguf
- zonos3
- on-device
---

# ZONOS3-Mini-Expressive *(Template — Populate After Stage 2)*

An ungated **Apache-2.0** expressive distillation of **`Zyphra/ZONOS3-Small`** (61B/3.9B-active MoE) into **`Zyphra/ZONOS3-Mini`** (`44.1 kHz` ZAC-1, `0–159 MiB` VRAM, laptop-ready GGML/GGUF).

## Highlights
- **Dual-mode expressive acting:** Tier-1 canonical inline tags (`[breath]`, `[sigh]`, `[laugh]`, `[chuckle]`, `[gasp]`, `[whisper]`, `[pause:x]`) + Tier-2 freeform `[stage directions]` (tested on 12 strictly held-out unseen cues).
- **Contrastive negative training:** 15% untagged literal-word negatives (`"breath"`, `"sigh"`, `"laugh"`, `"chuckle"`, `"gasp"`, `"whisper"`, `"pause"`) so directions never leak into literal speech.
- **Zero-shot voice cloning preserved:** Own-clip MECT embedding conditioning (`p_embedding=0.9`, `p_reference=0.0`, `qb_update=false`) across 6 reference voices + 24+ Voice-Design synthetic speakers.
- **Quantized-first GGUF release:** Ships BF16 `model.pth` alongside `backbone-ptq.gguf` (`q4_0-exp-q8_0-mix`).

## Benchmark (`eval-v1`, 120 unseen prompts, 6 voices)
| System | SR | WER (P / W) | Tag Leak | Literal Ret. | WeSpk Sim | TTFA (raw/aud) | RTF p50 | VRAM |
|---|---:|---|---:|---:|---:|---|---:|---|
| `ZONOS3-Mini` stock (`r4_stock_gpu`) | 44.1k | `0.0539 / 0.0589` | `0` | `18/18` | `0.7373` | `123 / 407 ms` | `0.28×` | `~4–159 MiB` |
| `ZONOS3-Mini` tuned (`r4_tuned_gpu`) | 44.1k | `0.0440 / 0.0506` | `0` | `18/18` | `0.7351` | `129 / 424 ms` | `0.28×` | `159 MiB` |
| `ZONOS3-Mini-Expressive` V1 | 44.1k | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

## Attribution & License
- Teacher: [`Zyphra/ZONOS3-Small`](https://huggingface.co/Zyphra/ZONOS3-Small) (Apache-2.0)
- Student base: [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini) (Apache-2.0)
- Trainer: [`Zyphra/ZONOS3_finetuning`](https://github.com/Zyphra/ZONOS3_finetuning) (Apache-2.0)
- Released weights & evaluation harness: **Apache-2.0** (no gating, no `cc-by-sa` data).
