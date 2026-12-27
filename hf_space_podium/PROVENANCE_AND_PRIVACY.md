# Audio Provenance, Licensing & Privacy Policy (HF Space Podium)

This document governs what audio may and may **never** be uploaded to the public `release/hf_space_podium` Hugging Face Space.

## 1. Strictly Prohibited (NEVER Upload)

- **Private VoiceAI user recordings** or any room/microphone capture (`data/voice_lab/round_a/`, `mic_*`, `room_*`, `call_*`, `session_*`, `user_*`, `private_*`, `customer_*`).
- **Real-human voice clones** created without explicit written speaker consent for public redistribution.
- **Unblind answer keys** (`blind_key.json`, `answer_key.json`, or any JSON mapping `clip_id` → `run_id`/`engine`).
- **Credentials, tokens, local memory databases, or private logs** (`HF_TOKEN`, `ZONOS3_ACCESS_TOKEN`, `journal.jsonl` raw entries with local paths/PII).
- **Monolithic `29 MB` base64 HTML decks** (`blind_room.html`): never commit them to git or Space source. Use `build_space_deck.py` to stage individual `audio/*.wav` files into a separate Space upload directory.

## 2. Public / Shipped Audio — License Check Required

| Source | Examples | Redistribution Guidance |
|---|---|---|
| **Synthetic TTS outputs conditioned on Zyphra default voices** | `Cillian`, `Imogen`, `Jett`, `Morgana`, `Rupert`, `Sakura`, `Savannah`, `Thaddeus`, `Willow`, `Wyatt` (from `Zyphra/ZONOS3-Mini` `assets/default_voices/`) | Upstream `Zyphra/ZONOS3` code is **MIT License** (`Copyright (c) 2026 Zyphra, Inc.`). **Flag for manual check:** confirm current `Zyphra/ZONOS3-Mini` model/voice card terms before publicly redistributing original reference `.wav`/`.mp3` clips or large synthetic packs. |
| **EmergentTTS-Eval** | `em_000..em_179` text prompts synthesized with Zyphra stock voices | Text prompts originate from EmergentTTS-Eval; verify prompt dataset license before publishing prompt text + audio pairs. |
| **Seed-TTS-eval EN (Common Voice refs)** | `seed_tts_en` (`n=200`) | Reference speakers come from Common Voice (CC0) / Seed-TTS-eval; **do NOT upload** reference recordings without checking attribution/terms. Excluded from this Space. |
| **`real_human_20` (LibriSpeech speakers)** | `ls_*` (`n=100`) | Derived from LibriSpeech (CC BY 4.0); **blocked by default** in `build_space_deck.py` to prevent accidental public redistribution of human speech recordings. |

## 3. Automated Guardrails in `build_space_deck.py`

1. **Blocked prefixes:** Unconditionally rejects any prompt ID or voice starting with `private_`, `user_`, `session_`, `room_`, `mic_`, `recording_`, `call_`, `customer_`, `round_a`, `rh_`, or `ls_`.
2. **Voice allowlist warning:** Flags any voice outside the 30 `Zyphra/ZONOS3-Mini` default voices; refuses to write files without explicit `--allow-unlisted-voices`.
3. **Anti-leak check:** When `--key` is supplied, verifies every extracted clip's SHA-256 matches the key and asserts **zero** `run_id` strings appear inside `deck.json`. The key file is **never copied**.

## 4. Listener Privacy

- The Space runs 100% client-side with `default-src 'none'; connect-src 'self'` CSP.
- No server backend, no cookies, no analytics, no IP logging, no external fonts or CDNs.
- Ratings are persisted only in the listener's own browser `localStorage`.
- Exported JSON files contain only prompt IDs, clip labels (`A/B/C`), podium ranks, optional `cue_hit` / defect tags / 5-axis scores, and an optional user-typed anonymous `rater_alias`.
