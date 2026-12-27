# Reproducing ZONOS3-Mini-Vibrant (`v1.5.0`, Offline)

Exact offline commands for **Windows PowerShell** and **Linux/macOS bash** to verify release artifacts, gate scorecards, publication figures, provenance pointers, and local inference with `v15-q4_0-exp-q8_0-mix.gguf` + `steer_v15.gguf`.

> **Privacy & Offline Safety:** None of these commands upload files, push to GitHub/Hugging Face, or record from a microphone.

---

## 1. Verify GGUF & Steering Bundle Checksums

Example workstation model root (substitute your own `$ZONOS3_MODEL_ROOT`): `E:\C-overflow\voiceai-bench\models\zonos3-mini` (contains `distill/` and `gguf/`).
Note: `v15-model.safetensors` (`1,690.26 MiB`) is stored remotely on the Modal volume; its recorded SHA-256 (`07d9dfc614843479bede2bada44e69d713c333aebab0b47441fd7f3e476777cb`) is documented in `SHA256SUMS.txt` and `RELEASE_MANIFEST.json`.

### PowerShell
```powershell
uv run python release/repro/VERIFY_CHECKSUMS.py `
  --model-root "E:\C-overflow\voiceai-bench\models\zonos3-mini" `
  --check-reports

# Quick single-file native check:
Get-FileHash "E:\C-overflow\voiceai-bench\models\zonos3-mini\distill\v15-q4_0-exp-q8_0-mix.gguf" -Algorithm SHA256
Get-FileHash "E:\C-overflow\voiceai-bench\models\zonos3-mini\distill\steer_v15.gguf" -Algorithm SHA256
```

### bash
```bash
uv run python release/repro/VERIFY_CHECKSUMS.py \
  --model-root "$ZONOS3_MODEL_ROOT" \
  --check-reports

# Or native coreutils from inside $ZONOS3_MODEL_ROOT:
(cd "$ZONOS3_MODEL_ROOT" && sha256sum -c "$OLDPWD/release/repro/SHA256SUMS.txt")
```

---

## 2. Verify Gate Scorecards (`verify_v15_gate.py`)

Runs read-only on existing 120-prompt reliability runs (`eval-v1`) and Modal JSON reports (strict ID-keyed output, zero bare numeric lists).

### PowerShell
```powershell
uv run python benchmarks/verify_v15_gate.py `
  --eval-v1-run data/voice_lab/eval_v1_runs/v15_steer_s1 `
  --eval-v1-run data/voice_lab/eval_v1_runs/v15_steer_s2 `
  --eval-v1-run data/voice_lab/eval_v1_runs/v15_steer_s3 `
  --gate-a-json benchmarks/results/v15_gate_a_eval.json
```

### bash
```bash
uv run python benchmarks/verify_v15_gate.py \
  --eval-v1-run data/voice_lab/eval_v1_runs/v15_steer_s1 \
  --eval-v1-run data/voice_lab/eval_v1_runs/v15_steer_s2 \
  --eval-v1-run data/voice_lab/eval_v1_runs/v15_steer_s3 \
  --gate-a-json benchmarks/results/v15_gate_a_eval.json
```

---

## 3. Regenerate Publication SVGs

Generated from raw JSON files in `benchmarks/results/` via `benchmarks/generate_release_figures.py`:

### PowerShell / bash
```bash
uv run python benchmarks/generate_release_figures.py
```

Outputs `release/hf_v1/assets/figures/fig{1..6}_*.svg`.

---

## 4. Validate `RELEASE_MANIFEST.json` Pointers

Verify every headline metric in `release/repro/RELEASE_MANIFEST.json` resolves bit-for-bit to its cited raw JSON file + dotted key path:

```powershell
uv run python -c "
import json, pathlib
m = json.loads(pathlib.Path('release/repro/RELEASE_MANIFEST.json').read_text(encoding='utf-8'))
def get_ptr(obj, ptr):
    cur = obj
    for tok in ptr.split('.'):
        cur = cur[tok]
    return cur
bad = 0
for cid, item in m['claims'].items():
    data = json.loads(pathlib.Path(item['json_path']).read_text(encoding='utf-8'))
    got = get_ptr(data, item['json_key'])
    ok = got == item['value']
    if not ok:
        bad += 1
        print('MISMATCH', cid, got, '!=', item['value'])
print(f'Verified {len(m[\"claims\"])} claims, mismatches={bad}')
raise SystemExit(1 if bad else 0)
"
```

---

## 5. Run `zonos3-server.exe` with `v15-q4_0-exp-q8_0-mix.gguf` + `steer_v15.gguf`

Benchmark flags used for the `v1.5.0` local edge runs (`--batch 1`, `VOICEAI_ZONOS3_SHORT_KV=1`, `VOICEAI_ZONOS3_LAZY_ROWS=1`, `--zac-gpu`, `ZONOS3_SILENCE_PREFILL_FRAMES=3`, `temperature=0.25`, no `controls_cfg_scale` / `speaker_cfg_scale`).

### Windows PowerShell
```powershell
$env:PATH = "E:\C-overflow\voiceai-bench\bin\zonos3-lean\bin;" + $env:PATH
$env:ZONOS3_ACCESS_TOKEN = [guid]::NewGuid().ToString("N")
$env:VOICEAI_ZONOS3_SHORT_KV = "1"
$env:VOICEAI_ZONOS3_LAZY_ROWS = "1"
$env:VOICEAI_THREADS = "4"
$env:ZAC_THREADS = "6"
$env:ZONOS3_SILENCE_PREFILL_FRAMES = "3"

& "E:\C-overflow\voiceai-bench\bin\zonos3-lean\zonos3-server.exe" `
  "E:\C-overflow\voiceai-bench\models\zonos3-mini\distill\v15-q4_0-exp-q8_0-mix.gguf" `
  --zac "E:\C-overflow\voiceai-bench\models\zonos3-mini\gguf\zac-keep2.gguf" `
  --steer "E:\C-overflow\voiceai-bench\models\zonos3-mini\distill\steer_v15.gguf" `
  --host 127.0.0.1 --port 1919 `
  --cpu --zac-gpu --batch 1 --zac-threads 1 --max 450 `
  --stream-decode-default prefix `
  --tts-default-voices-dir "E:\C-overflow\zonos3-mini\assets\default_voices"
```

### Linux/macOS bash
```bash
export ZONOS3_ACCESS_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(16))')"
export VOICEAI_ZONOS3_SHORT_KV=1
export VOICEAI_ZONOS3_LAZY_ROWS=1
export VOICEAI_THREADS=4
export ZAC_THREADS=6
export ZONOS3_SILENCE_PREFILL_FRAMES=3

./zonos3-server \
  "$ZONOS3_MODEL_ROOT/distill/v15-q4_0-exp-q8_0-mix.gguf" \
  --zac "$ZONOS3_MODEL_ROOT/gguf/zac-keep2.gguf" \
  --steer "$ZONOS3_MODEL_ROOT/distill/steer_v15.gguf" \
  --host 127.0.0.1 --port 1919 \
  --cpu --zac-gpu --batch 1 --zac-threads 1 --max 450 \
  --stream-decode-default prefix \
  --tts-default-voices-dir "$ZONOS3_REPO/assets/default_voices"
```

### Sample Request (Inspecting Available Steer Controls + Whisper)
```bash
curl -fsS -H "Authorization: Bearer $ZONOS3_ACCESS_TOKEN" http://127.0.0.1:1919/v2/controls

curl -fsS -X POST http://127.0.0.1:1919/v2/generate \
  -H "Authorization: Bearer $ZONOS3_ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Keep your voice low until the hallway door clicks shut.",
    "language": "en_us",
    "speaker_embedding_id": "default_de4d191ca7574982",
    "speaker_mode": "embedding",
    "temperature": 0.25,
    "controls": {"delivery.whisper": 1.0},
    "steer_hold": 1.0,
    "stream": false,
    "format": "wav",
    "seed": 1
  }' -o whisper_test.wav
```

For inline `[tag]` routing with per-speaker calibration (`benchmarks/results/steer_v15_wave3_cal.json`), use `benchmarks/tag_steer_adapter.py` (`steer_exclamations=False`, `enable_urgent_shout=False` by default; the shipped URL-masking regex excludes URL/IPv6 literals like EmergentTTS prompt `em_101` `[2001:0db8:...]`, yielding `0/180` triggers on EmergentTTS, while still matching generic plain-text alpha brackets like `[abc]`).

> **Shutdown:** Stop only the server process you launched (`Ctrl+C`) and verify port `1919` is free before running other workloads.

---

## 6. Offline Unit Tests & HF Space Deck Dry-Run

```powershell
# Targeted eval & distill pipeline unit tests (no live audio devices):
uv run pytest tests/test_eval_v1.py tests/test_distill_pipeline.py -v

# Audit static HF Space podium staging without writing audio or copying keys:
uv run python release/hf_space_podium/build_space_deck.py `
  --blind-html data/voice_lab/eval_v1_runs/v15_wave3_podium_blind/blind_room.html `
  --key data/voice_lab/eval_v1_runs/v15_wave3_podium_blind/blind_key.json `
  --out-dir release/hf_space_podium/staged_deck `
  --dry-run
```
