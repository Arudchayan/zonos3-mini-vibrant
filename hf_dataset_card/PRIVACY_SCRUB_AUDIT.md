# Privacy & Redistribution Scrub Audit — Scrubbed Synthetic ZAC-1 Dataset

**Scope:** Governs any public release of the `ZONOS3-Mini-Vibrant` (`ArudchayanMAN/zonos3-vibrant-zac1`) synthetic distillation dataset described in [`README.md`](README.md).
**Audit status:** Design & policy rules verified against training/packing scripts (`distill/modal_v15_real_speech_pack.py`, `distill/hf_v15_qc_pack.py`, `distill/hf_v15_sota_teacher.py`, `.gitignore`). **Verified prior to public upload of `v15_synth_dedup_16304.pt` (synthetic-only Apache-2.0 subset).**

---

## 1. Strict Allow / Deny Rules

### ALLOWED in Public Scrubbed Dataset Release
- Synthetic prompt texts (`text`, `bucket`, sanitized `id`) generated for distillation (`distill/data/*` prompts, excluding any personal names/secrets).
- Synthetic discrete **ZAC-1 tokens** (`int16[F, 10]`, 15 Hz) generated strictly by **`Zyphra/ZONOS3-Small`** (**Apache-2.0**).
- Synthetic **MECT-B2 speaker embeddings** (`float32[192]`) derived from synthetic `ZONOS3-Small` neutral anchors or shipped Apache-2.0 default voices.
- Numeric QC metadata (`wer`, `wespk`, `duration_s`, `qc_pass`, deduplicated flag).
- Aggregate JSON reports (`v15_qc_report.json`, `v15_pack_report.json`, `steer_v15_report.json`).

### STRICTLY DENIED (Must Never Be Included or Redistributed)
1. **Private user recordings & room captures:** Anything under `data/voice_lab/`, `data/*.wav`, `data/*.db*`, `data/journal.jsonl` raw audio, microphone captures, or live conversation logs.
2. **User audio or personal data:** Zero real user microphone recordings, transcripts, or identifiers.
3. **Secrets, credentials, & local config:** `HF_TOKEN`, Modal tokens, API keys, `config.toml`, `.env*`, bearer headers, or absolute local home paths referencing private accounts.
4. **Real-human benchmark & eval datasets:**
   - **Zero `Seed-TTS-eval` / `Common Voice` redistribution** (used strictly as read-only upstream evaluation inputs in a private staging repository).
   - **Zero `EmergentTTS-Eval` audio/prompt redistribution** (fetch upstream for evaluation).
   - **Zero `LibriSpeech test.clean` (`real_human_20`) audio or speakers** — all 20 eval speaker IDs are explicitly excluded in `distill/modal_v15_real_speech_pack.py` (`EVAL_EXCLUDE_SPEAKERS`: `1089, 1188, 121, 1221, 1284, 1320, 1580, 1995, 2094, 2300, 237, 260, 2830, 2961, 3570, 3575, 3729, 4077, 4446, 4507`).
5. **Real-human CC-BY-4.0 training pack (`v15_real_human_ccby.pt`):** Even though `mythicinfinity/libritts_r` and `MikhailT/hifi-tts` are CC-BY-4.0, they are **excluded** from the synthetic-only release so the public dataset remains 100% synthetic Apache-2.0 (`Zyphra/ZONOS3-Small` outputs only).
6. **Non-commercial corpora:** Zero **CC-BY-NC** datasets (explicitly excludes `Expresso` and `ESD`).
7. **Unscrubbed binary caches & blind keys:** Zero `*.experts.bin`, zero `blind_key.json`, zero base64-embedded `blind_room.html` decks containing real-human clips.

---

## 2. Deduplication Verification Note

Before publishing the synthetic dataset, remove the `4,110` upsampled duplicate rows documented in [`v15_pack_report.json`](v15_pack_report.json) and [`steer_v15_report.json`](steer_v15_report.json):
- `v15_synth_balanced.pt` packed rows: **`20,414`**
- Upsampled duplicates (`2,649` expressive + `1,461` whisper): **`4,110`**
- **Unique deduplicated synthetic rows to publish:** **`16,304`**

---

## 3. Pre-Upload Automated Scrub Commands (Read-Only)

Run against any staged dataset directory `<STAGED_DIR>` before creating a public dataset commit:

```powershell
# 1. Confirm zero private audio, DB, config, or secret files exist
Get-ChildItem -Recurse <STAGED_DIR> -Include `
  *.wav,*.flac,*.mp3,*.ogg,*.m4a,*.db,*.db-wal,*.db-shm,config.toml,.env*,*blind_key*

# 2. Scan text/JSON metadata for secrets, tokens, or local user paths
Select-String -Path (Get-ChildItem -Recurse <STAGED_DIR> -Include *.md,*.json,*.jsonl,*.py,*.yaml).FullName `
  -Pattern "hf_[A-Za-z0-9]{20,}|HF_TOKEN\s*=|MODAL_TOKEN|sk-[A-Za-z0-9]{20,}|C:\\Users\\|data\\voice_lab"

# 3. Verify zero real_human_20 LibriSpeech speaker IDs appear as speaker_id entries
Select-String -Path (Get-ChildItem -Recurse <STAGED_DIR> -Include *.jsonl).FullName `
  -Pattern '"speaker_id"\s*:\s*"?(ls_|1089|1188|121|1221|1284|1320|1580|1995|2094|2300|237|260|2830|2961|3570|3575|3729|4077|4446|4507)"?'
```

All three commands must return **zero hits** before publishing.

## 4. Separation of Training vs Public Release

| Artifact | Contains Real-Human Audio/Codes? | Public Release? |
|---|---|---|
| `v15_synth_balanced.pt` (deduped to `16,304` rows) | **No** (100% synthetic `ZONOS3-Small`) | **Yes** (after scrub scan above) |
| `v15_real_human_ccby.pt` (`4,395` rows, LibriTTS-R + HiFi-TTS) | Yes (CC-BY-4.0) | **No** (re-fetch upstream via `distill/modal_v15_real_speech_pack.py`) |
| `sota_teacher/sota_inputs.tar` & `sota_teacher_61b.tar` (private staging) | Yes (Seed-TTS-eval refs) | **No** (keep private) |
| `data/voice_lab/*` | Mixed / local captures | **No** (keep local) |
