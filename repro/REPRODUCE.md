# Reproducing ZONOS3-Mini-Vibrant (V1.5 weights, report v1.5.4)

This guide separates workflows that run cleanly in a **fresh public checkout** (zero private modules or workstation paths) from **local inference**, **custom timing benchmarks**, and **full retraining**.

---

## 1. Clean Public Checkout Verification (Zero Private Dependencies)

Everything in this section uses Python's standard library only and runs from the root of this repository.

```bash
# 1. Verify the standalone steering adapter + 6x5 calibration wrapper (0/30 mismatches)
python tag_steer_adapter.py

# 2. Replay published JSON tables, paired whisper contrast and gate status
python repro/replay_results.py

# 3. Regenerate all 6 release SVG figures under assets/figures/
python benchmarks/generate_release_figures.py

# 4. Verify SHA-256 checksums against the HF snapshot manifest (exits 1 if 0 files match)
python repro/VERIFY_CHECKSUMS.py \
  --sums repro/HF_SNAPSHOT_SHA256SUMS.txt \
  --model-root . \
  --allow-missing
```

To verify a full downloaded Hugging Face snapshot (`ArudchayanMAN/ZONOS3-Mini-Vibrant`):

```bash
python repro/VERIFY_CHECKSUMS.py \
  --sums repro/HF_SNAPSHOT_SHA256SUMS.txt \
  --model-root /path/to/hf-snapshot \
  --check-reports
```

*(Note: `repro/SHA256SUMS.txt` is retained only for the internal workstation archive layout with `distill/` and `gguf/` subdirectories and optional intermediate checkpoints. Use `repro/HF_SNAPSHOT_SHA256SUMS.txt` for public downloads.)*

---

### Revision analyses

Run these commands from the repository root using Python 3.12. The two audit scripts require NumPy and SciPy. They replay numeric records without model access. See [the evidence audit](V15_AUDIT.md) for the provenance, caveats and proposed compute budget.

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q
python repro/replay_v15_audit.py
python benchmarks/audit_whisper.py
```

To regenerate the plot, install matplotlib and add `--plot paper/figures/fig6_whisper_pareto.png` to the last command. The archived study scores preserve the original zero coding. The audit uses the active frame counts to exclude undefined measurements. To rebuild the peak sensitivity file from all 816 original WAVs, add `--audio-root PATH` where PATH contains the recorded `data/voice_lab/` tree. This writes numeric results only. Historical rankings remain available via `python repro/replay_results.py --historical-podium`.

Extract `paper/arxiv_submission.tar.gz` to an empty directory and run `pdflatex -interaction=nonstopmode -halt-on-error main.tex` twice from that directory. Check the final log for unresolved citations and references.

## 2. Local Inference with Upstream `Zyphra/ZONOS3` (`zonos3-server`)

Upstream runtime verified offline on Windows 11 with **`Zyphra/ZONOS3` commit `77a3baf`** (`servers/ggml`). Generic `llama.cpp` cannot load ZONOS3-Mini GGUFs.

### Required Files (`1,107.4 MiB` / `1.08 GiB` total before binary & voice files)
- From [`ArudchayanMAN/ZONOS3-Mini-Vibrant`](https://huggingface.co/ArudchayanMAN/ZONOS3-Mini-Vibrant): `v15-q4_0-exp-q8_0-mix.gguf` (`632.71 MiB`), `steering/steer_v15.gguf` (`25,152 B`), `steering/steer_v15_wave3_cal.json` (`2,240 B`), `tag_steer_adapter.py`.
- From [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini): `gguf/zac-keep2.gguf` (`431.37 MiB`), `gguf/spk-encoder.gguf` (`43.28 MiB`), and reference voice files (e.g. `assets/default_voices` from `Zyphra/ZONOS3`).

### Start the Server

The upstream parser takes the backbone GGUF as positional `argv[1]` (not `--backbone`) and `--zac` for the codec decoder.

**Linux / macOS (bash):**
```bash
export ZONOS3_ACCESS_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(16))')"
./zonos3-server v15-q4_0-exp-q8_0-mix.gguf \
  --zac gguf/zac-keep2.gguf \
  --spk-encoder gguf/spk-encoder.gguf \
  --steer steering/steer_v15.gguf \
  --tts-default-voices-dir /path/to/ZONOS3/assets/default_voices \
  --host 127.0.0.1 --port 1919 --batch 1
```

**Windows (PowerShell):**
```powershell
$env:PATH = "C:\path\to\ZONOS3\servers\ggml\build\bin;" + $env:PATH
$env:ZONOS3_ACCESS_TOKEN = [guid]::NewGuid().ToString("N")
& "C:\path\to\ZONOS3\servers\ggml\build\zonos3-server.exe" `
  "v15-q4_0-exp-q8_0-mix.gguf" `
  --zac "gguf\zac-keep2.gguf" `
  --spk-encoder "gguf\spk-encoder.gguf" `
  --steer "steering\steer_v15.gguf" `
  --tts-default-voices-dir "C:\path\to\ZONOS3\assets\default_voices" `
  --host 127.0.0.1 --port 1919 --batch 1
```

### Generate Your First Playable WAV (`GET /v2/speakers` + `POST /v2/generate`)

```python
import json, os, urllib.request
from tag_steer_adapter import apply_tag_steering

base = "http://127.0.0.1:1919"
token = os.environ["ZONOS3_ACCESS_TOKEN"]
auth = {"Authorization": f"Bearer {token}"}

with urllib.request.urlopen(urllib.request.Request(f"{base}/v2/speakers", headers=auth)) as r:
    speakers = json.loads(r.read())["speakers"]
spk_id = speakers[0]["id"]  # e.g. "default_853b30a7338f306e"

with open("steering/steer_v15_wave3_cal.json", encoding="utf-8") as f:
    cal = json.load(f)

payload = apply_tag_steering(
    {
        "text": "[whisper] Keep your voice low until the hallway door clicks shut.",
        "language": "en_us",
        "speaker_embedding_id": spk_id,
        "speaker_mode": "embedding",
        "temperature": 0.25,
        "stream": False,
        "format": "wav",
        "seed": 1,
    },
    speaker=None,  # or pass a calibrated voice key, e.g. "Wyatt_en-American_M_1" -> whisper 1.25
    calibration=cal,
)
req = urllib.request.Request(
    f"{base}/v2/generate",
    data=json.dumps(payload).encode("utf-8"),
    headers={**auth, "Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=90) as r:
    assert r.status == 200
    wav = r.read()
assert wav[:4] == b"RIFF"
with open("example.wav", "wb") as f:
    f.write(wav)
print(f"Wrote example.wav ({len(wav):,} bytes) using speaker {spk_id}")
```

**Observed offline smoke test** (`Zyphra/ZONOS3` `77a3baf`, `default_853b30a7338f306e`, seed `1`, same text with/without `[whisper]`):
- Neutral: HTTP 200, `299,924 B`, RIFF/WAV, `44100 Hz`, mono 16-bit, `3.40 s`, RMS `0.0897`.
- Whisper: HTTP 200, `299,924 B`, RIFF/WAV, `44100 Hz`, mono 16-bit, `3.40 s`, RMS `0.0311`.

*(Latency numbers in the report — `0.22–0.26× RTF p50`, `128–143 ms raw TTFA p50` — were measured on our custom `zonos3-lean` build adding `--cpu --zac-gpu --zac-threads 1 --max 450 --stream-decode-default prefix`, `VOICEAI_ZONOS3_SHORT_KV=1`, `VOICEAI_ZONOS3_LAZY_ROWS=1`, `ZONOS3_SILENCE_PREFILL_FRAMES=3`, and read-only `experts.bin` prefetching on an RTX 3050 4 GB + i5-11400H laptop. See `docs/SW_LATENCY_OPTIMIZATION_AUDIT.md`.)*

---

## 3. External Dependencies for Full Training & New Synthesis

Some historical scripts are archived in this repo for transparency rather than drop-in public execution:

- **Evaluation runners** (`benchmarks/bench_eval_v1.py`, `benchmarks/verify_v15_gate.py`, `benchmarks/score_v1_suite.py`, `benchmarks/run_wave3*.py`) import private workstation modules (`voiceai`, `voice_lab`, `utils`) and expect local `data/voice_lab/eval_v1_runs/` directories. Use `repro/replay_results.py` to inspect published JSON outputs without those dependencies.
- **Training scripts** (`distill/modal_v15_train_export.py`) expect the 20,414-row upsampled `v15_synth_balanced.pt` plus the non-redistributed CC-BY-4.0 real-human pack (`v15_real_human_ccby.pt` from `LibriTTS-R` and `HiFi-TTS`). The public dataset [`ArudchayanMAN/zonos3-vibrant-zac1`](https://huggingface.co/datasets/ArudchayanMAN/zonos3-vibrant-zac1) ships the **16,304 deduplicated unique synthetic rows** (`v15_synth_dedup_16304.pt`). Reproducing the exact V1.5 training mix requires re-applying the upsampling counts recorded in `benchmarks/results/v15_pack_report.json` (`+2,649` expressive, `+1,461` whisper) and building the real-human slice directly from upstream CC-BY-4.0 `LibriTTS-R` and `HiFi-TTS`.

## Targeted V1.5 experiments

Run `python repro/v15_experiments.py` with NumPy to recompute all three summaries from numeric observations. The [execution record](V15_EXPERIMENTS.md) describes the original software and inputs.
