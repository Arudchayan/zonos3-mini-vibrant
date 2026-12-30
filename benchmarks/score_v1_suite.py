"""Phase 3 Part 3A evaluation & stress suite for ZONOS3-Mini V1.

Runs strictly offline ($0, zero speakers/mic, one engine server at a time):
  1. Scores the 120-clip 61B Teacher ceiling (`teacher_eval_v1`) into
     `data/voice_lab/eval_v1_runs/v1_teacher_61b_ceiling/results.json` (+ raw/norm WAVs).
  2. OOD Unseen-Speaker Zero-Shot Test (`50` clips: 5 stratified x 10 unseen synthetic
     speakers from `unseen_synth_150`) using `MectVerifier` -> `.npy` -> `speaker_embedding_base64`.
  3. Long-Form Premature-EOA Stress Test (`20` multi-sentence 35-60 word paragraphs across 4 voices:
     10 neutral + 10 expressive with internal pauses/tags/custom cues).
  4. Hard Raw-LLM ITN Stress Test (`20` prompts with currency, times, decimals/units, acronyms,
     phones, dates, percentages, speeds) -> Whisper WER + digit/unit recall.
  5. Statistical comparison (`paired_bootstrap_ci` + `wilcoxon_pvalue`) and Seat-2 Go/No-Go
     scorecard -> `benchmarks/results/v1_full_comparison.json` + `docs/V1_EVAL_DIAGNOSTICS.md`.
  6. Builds & verifies `data/voice_lab/eval_v1_runs/v1_eval_blind.html` (36 groups x 4 engines).

Usage:
    uv run python benchmarks/score_v1_suite.py --winner-q8-run-id v1_s2a_q8_p3
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import json
import pathlib
import re
import sys
from collections import Counter
from typing import Any

import numpy as np
import soundfile as sf

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT_DIR / "benchmarks"
RUNS_DIR = ROOT_DIR / "data" / "voice_lab" / "eval_v1_runs"
V1_EVAL_DIR = ROOT_DIR / "data" / "voice_lab" / "distill_runs" / "v1_eval"
DISTILL_MODELS = pathlib.Path(r"E:\C-overflow\voiceai-bench\models\zonos3-mini\distill")
RESULTS_DIR = ROOT_DIR / "benchmarks" / "results"
DOCS_DIR = ROOT_DIR / "docs"

sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from bench_eval_v1 import Zonos3LeanAdapter, _summarize  # noqa: E402
from build_blind_room import build_blind_room, verify_blind_html  # noqa: E402
from eval_v1_metrics import (  # noqa: E402
    MectVerifier,
    WeSpeakerVerifier,
    WhisperLocalASR,
    compute_babble_or_runaway,
    compute_clause_or_repeat_drop,
    compute_literal_word_retained,
    compute_lufs,
    compute_prosody_features,
    compute_tag_read_aloud,
    cosine_similarity,
    normalize_lufs,
    paired_bootstrap_ci,
    resample_audio,
    wilcoxon_pvalue,
)
from eval_v1_spec import EVAL_MANIFEST, load_eval_v1  # noqa: E402
from utils import compute_wer, normalize_text  # noqa: E402
from voice_lab.voices import stock_dir  # noqa: E402
from voiceai.asr.parakeet import ParakeetTranscribeCppASR  # noqa: E402
from voiceai.config import DEFAULT_HEX_PARAKEET  # noqa: E402

STRESS_VOICES = [
    "Savannah_en-American_F_1",
    "Imogen_en-British_F_1",
    "Cillian_en-Irish_M_1",
    "Rupert_en-British_M_1",
]

# 20 multi-sentence 35-60 word paragraphs (10 neutral, 10 expressive with internal pauses/cues)
LONG_FORM_PROMPTS: list[dict[str, Any]] = [
    # 10 Neutral
    {
        "id": "lf_n01", "kind": "neutral", "voice": STRESS_VOICES[0],
        "text": "When we moved the server rack into the back hallway last Tuesday, the afternoon sun heated the door frame faster than expected. We checked the airflow sensors every twenty minutes, adjusted the rear baffle slightly, and confirmed that the fans stayed quiet all evening.",
        "plain_text": "When we moved the server rack into the back hallway last Tuesday, the afternoon sun heated the door frame faster than expected. We checked the airflow sensors every twenty minutes, adjusted the rear baffle slightly, and confirmed that the fans stayed quiet all evening.",
        "tags": [],
    },
    {
        "id": "lf_n02", "kind": "neutral", "voice": STRESS_VOICES[1],
        "text": "Before sending the quarterly notes to the regional team, please compare the draft timeline against the warehouse checklist from Monday morning. Two shipments are still waiting on customs clearance, while the remaining pallets have already been scanned, labeled, and staged near loading bay four.",
        "plain_text": "Before sending the quarterly notes to the regional team, please compare the draft timeline against the warehouse checklist from Monday morning. Two shipments are still waiting on customs clearance, while the remaining pallets have already been scanned, labeled, and staged near loading bay four.",
        "tags": [],
    },
    {
        "id": "lf_n03", "kind": "neutral", "voice": STRESS_VOICES[2],
        "text": "The library workshop starts right after lunch in the upstairs reading room, so bring a notebook and a spare charger if you plan to follow along on a laptop. We will review three short case studies first, then leave twenty minutes for open questions at the end.",
        "plain_text": "The library workshop starts right after lunch in the upstairs reading room, so bring a notebook and a spare charger if you plan to follow along on a laptop. We will review three short case studies first, then leave twenty minutes for open questions at the end.",
        "tags": [],
    },
    {
        "id": "lf_n04", "kind": "neutral", "voice": STRESS_VOICES[3],
        "text": "Although the coastal road looked clear from the weather map, light fog rolled across the harbor just before dusk and slowed commuter traffic to a crawl. Ferry crews posted updated departure times on the terminal board, and every passenger boarded safely twenty minutes behind schedule.",
        "plain_text": "Although the coastal road looked clear from the weather map, light fog rolled across the harbor just before dusk and slowed commuter traffic to a crawl. Ferry crews posted updated departure times on the terminal board, and every passenger boarded safely twenty minutes behind schedule.",
        "tags": [],
    },
    {
        "id": "lf_n05", "kind": "neutral", "voice": STRESS_VOICES[0],
        "text": "To keep audio recordings consistent across meetings, place the microphone roughly one hand span from your chin and angle it slightly away from the laptop vent. Avoid resting your wrists on the desk near the stand, because even soft taps travel straight into the capsule.",
        "plain_text": "To keep audio recordings consistent across meetings, place the microphone roughly one hand span from your chin and angle it slightly away from the laptop vent. Avoid resting your wrists on the desk near the stand, because even soft taps travel straight into the capsule.",
        "tags": [],
    },
    {
        "id": "lf_n06", "kind": "neutral", "voice": STRESS_VOICES[1],
        "text": "Our neighborhood bakery switches to its autumn schedule this Friday, opening half an hour later on weekdays while keeping the Saturday pastry counter fully stocked. If you want seeded sourdough loaves reserved for the weekend, leave your name at the register before Thursday afternoon.",
        "plain_text": "Our neighborhood bakery switches to its autumn schedule this Friday, opening half an hour later on weekdays while keeping the Saturday pastry counter fully stocked. If you want seeded sourdough loaves reserved for the weekend, leave your name at the register before Thursday afternoon.",
        "tags": [],
    },
    {
        "id": "lf_n07", "kind": "neutral", "voice": STRESS_VOICES[2],
        "text": "During the maintenance window tonight, the authentication service will restart twice while the certificate bundle rotates automatically across all three edge regions. Active sessions should remain signed in throughout the switchover, though any queued background report may pause for several seconds before finishing normally.",
        "plain_text": "During the maintenance window tonight, the authentication service will restart twice while the certificate bundle rotates automatically across all three edge regions. Active sessions should remain signed in throughout the switchover, though any queued background report may pause for several seconds before finishing normally.",
        "tags": [],
    },
    {
        "id": "lf_n08", "kind": "neutral", "voice": STRESS_VOICES[3],
        "text": "When planning a long train journey with two transfers, build at least fifteen minutes of cushion between connections even when the app promises a tight platform change. Rain along the valley corridor often introduces minor delays, and a calm walk beats sprinting down crowded stairs.",
        "plain_text": "When planning a long train journey with two transfers, build at least fifteen minutes of cushion between connections even when the app promises a tight platform change. Rain along the valley corridor often introduces minor delays, and a calm walk beats sprinting down crowded stairs.",
        "tags": [],
    },
    {
        "id": "lf_n09", "kind": "neutral", "voice": STRESS_VOICES[0],
        "text": "First, rinse the red lentils under cold running water until the bowl runs mostly clear. Next, warm olive oil with diced onion and garlic in a heavy pot, add the lentils and vegetable stock, and simmer gently with the lid half open for twenty-five minutes.",
        "plain_text": "First, rinse the red lentils under cold running water until the bowl runs mostly clear. Next, warm olive oil with diced onion and garlic in a heavy pot, add the lentils and vegetable stock, and simmer gently with the lid half open for twenty-five minutes.",
        "tags": [],
    },
    {
        "id": "lf_n10", "kind": "neutral", "voice": STRESS_VOICES[1],
        "text": "The garden volunteers cleared the north footpath after last week's storm, stacked the fallen branches beside the compost shed, and spread fresh cedar mulch around the young apple trees. Tomorrow morning they will repair the wooden latch on the back gate before noon.",
        "plain_text": "The garden volunteers cleared the north footpath after last week's storm, stacked the fallen branches beside the compost shed, and spread fresh cedar mulch around the young apple trees. Tomorrow morning they will repair the wooden latch on the back gate before noon.",
        "tags": [],
    },
    # 10 Expressive (with internal pauses, canonical tags, and custom cues)
    {
        "id": "lf_e01", "kind": "expressive", "voice": STRESS_VOICES[0],
        "text": "[sigh] Honestly, I thought we had fixed that layout bug three builds ago. [pause:0.5] Then I opened the tablet view this morning, saw the sidebar floating right across the headline, and just stared at my coffee until it went completely cold again.",
        "plain_text": "Honestly, I thought we had fixed that layout bug three builds ago. Then I opened the tablet view this morning, saw the sidebar floating right across the headline, and just stared at my coffee until it went completely cold again.",
        "tags": ["[sigh]", "[pause:0.5]"],
    },
    {
        "id": "lf_e02", "kind": "expressive", "voice": STRESS_VOICES[1],
        "text": "[quietly, almost whispering] Listen carefully before you turn around, because the owl is perched right on the fence post behind us. [pause:0.6] Do not raise your phone or switch on the flashlight. Just watch how still it sits while the wind moves through the grass.",
        "plain_text": "Listen carefully before you turn around, because the owl is perched right on the fence post behind us. Do not raise your phone or switch on the flashlight. Just watch how still it sits while the wind moves through the grass.",
        "tags": ["[quietly, almost whispering]", "[pause:0.6]"],
    },
    {
        "id": "lf_e03", "kind": "expressive", "voice": STRESS_VOICES[2],
        "text": "[chuckle] You should have seen my brother trying to parallel park that enormous borrowed van outside the grocery store. [pause:0.4] Three neighbors stopped to give conflicting hand signals, a dog started barking encouragement, and somehow he nailed it cleanly on the very last turn.",
        "plain_text": "You should have seen my brother trying to parallel park that enormous borrowed van outside the grocery store. Three neighbors stopped to give conflicting hand signals, a dog started barking encouragement, and somehow he nailed it cleanly on the very last turn.",
        "tags": ["[chuckle]", "[pause:0.4]"],
    },
    {
        "id": "lf_e04", "kind": "expressive", "voice": STRESS_VOICES[3],
        "text": "[breath] Take one more look at the blueprint before we sign off on the framing order tonight. [pause:0.5] If that kitchen doorway shifts even four inches toward the staircase, the fridge will never clear the corner, and we will regret rushing this decision tomorrow morning.",
        "plain_text": "Take one more look at the blueprint before we sign off on the framing order tonight. If that kitchen doorway shifts even four inches toward the staircase, the fridge will never clear the corner, and we will regret rushing this decision tomorrow morning.",
        "tags": ["[breath]", "[pause:0.5]"],
    },
    {
        "id": "lf_e05", "kind": "expressive", "voice": STRESS_VOICES[0],
        "text": "[warm, genuinely relieved] I cannot tell you how good it feels to finally hear that the lab tests came back completely normal. [pause:0.5] We spent all week bracing for the worst news, so tonight let us close our laptops early and celebrate properly with everyone.",
        "plain_text": "I cannot tell you how good it feels to finally hear that the lab tests came back completely normal. We spent all week bracing for the worst news, so tonight let us close our laptops early and celebrate properly with everyone.",
        "tags": ["[warm, genuinely relieved]", "[pause:0.5]"],
    },
    {
        "id": "lf_e06", "kind": "expressive", "voice": STRESS_VOICES[1],
        "text": "[gasp] Wait a second, did you seriously leave the passport folder sitting on the café table across from the station? [pause:0.4] Stay right here with the suitcases while I run back inside and ask the cashier before the next train pulls into the platform.",
        "plain_text": "Wait a second, did you seriously leave the passport folder sitting on the café table across from the station? Stay right here with the suitcases while I run back inside and ask the cashier before the next train pulls into the platform.",
        "tags": ["[gasp]", "[pause:0.4]"],
    },
    {
        "id": "lf_e07", "kind": "expressive", "voice": STRESS_VOICES[2],
        "text": "[tired, flat exhaustion] We ran the migration twice, cleared the stale cache across both clusters, and verified every single index after midnight. [pause:0.6] Everything is green now, finally, but please do not ask me to explain why that one lock file refused to release.",
        "plain_text": "We ran the migration twice, cleared the stale cache across both clusters, and verified every single index after midnight. Everything is green now, finally, but please do not ask me to explain why that one lock file refused to release.",
        "tags": ["[tired, flat exhaustion]", "[pause:0.6]"],
    },
    {
        "id": "lf_e08", "kind": "expressive", "voice": STRESS_VOICES[3],
        "text": "[dry, amused sarcasm] Oh, what a brilliant idea it was to schedule an outdoor team lunch on the single rainiest afternoon of November. [pause:0.4] Nothing builds company spirit quite like holding cardboard sandwich boxes under a leaking tent while the wind steals every napkin.",
        "plain_text": "Oh, what a brilliant idea it was to schedule an outdoor team lunch on the single rainiest afternoon of November. Nothing builds company spirit quite like holding cardboard sandwich boxes under a leaking tent while the wind steals every napkin.",
        "tags": ["[dry, amused sarcasm]", "[pause:0.4]"],
    },
    {
        "id": "lf_e09", "kind": "expressive", "voice": STRESS_VOICES[0],
        "text": "[laugh] Wait, stop, you literally read the wrong slide out loud in front of the entire finance committee? [pause:0.5] Please tell me nobody caught the typo on the budget chart before you clicked forward to the summary page at the end.",
        "plain_text": "Wait, stop, you literally read the wrong slide out loud in front of the entire finance committee? Please tell me nobody caught the typo on the budget chart before you clicked forward to the summary page at the end.",
        "tags": ["[laugh]", "[pause:0.5]"],
    },
    {
        "id": "lf_e10", "kind": "expressive", "voice": STRESS_VOICES[1],
        "text": "[whisper] If they start walking up the stairwell, shut off the desk lamp and wait until the hallway door clicks closed again. [pause:0.5] We only need two quiet minutes to pack the binder safely and slip out through the courtyard entrance downstairs.",
        "plain_text": "If they start walking up the stairwell, shut off the desk lamp and wait until the hallway door clicks closed again. We only need two quiet minutes to pack the binder safely and slip out through the courtyard entrance downstairs.",
        "tags": ["[whisper]", "[pause:0.5]"],
    },
]

# 20 raw-LLM ITN stress prompts (currency, times, decimals/units, acronyms, phones, dates, URLs)
ITN_STRESS_PROMPTS: list[dict[str, Any]] = [
    {"id": "itn_01", "voice": STRESS_VOICES[0], "text": "Your total comes to $418.75 including shipping.", "expect_digits": ["418", "75"]},
    {"id": "itn_02", "voice": STRESS_VOICES[1], "text": "The European invoice is €89.99, due Friday.", "expect_digits": ["89", "99"]},
    {"id": "itn_03", "voice": STRESS_VOICES[2], "text": "The early train leaves at 06:45 AM from track 3.", "expect_digits": ["6", "45", "3"]},
    {"id": "itn_04", "voice": STRESS_VOICES[3], "text": "Sample the microphone at 44.1 kHz with -12.5 dB gain.", "expect_digits": ["44", "1", "12", "5"]},
    {"id": "itn_05", "voice": STRESS_VOICES[0], "text": "Enable HTTP/2 and verify TLS 1.3 certificates.", "expect_digits": ["2", "1", "3"]},
    {"id": "itn_06", "voice": STRESS_VOICES[1], "text": "CUDA 12.8 drivers run our SQL query in 14 ms.", "expect_digits": ["12", "8", "14"]},
    {"id": "itn_07", "voice": STRESS_VOICES[2], "text": "Call the front desk at 555-0148 after 9:00 PM.", "expect_digits": ["555", "0148", "9"]},
    {"id": "itn_08", "voice": STRESS_VOICES[3], "text": "Archive the snapshot dated 2026-12-26 immediately.", "expect_digits": ["2026", "12", "26"]},
    {"id": "itn_09", "voice": STRESS_VOICES[0], "text": "Uptime reached 99.95% across all 12 nodes.", "expect_digits": ["99", "95", "12"]},
    {"id": "itn_10", "voice": STRESS_VOICES[1], "text": "The wind gusted up to 1,250 km/h on the ridge.", "expect_digits": ["1250"]},
    {"id": "itn_11", "voice": STRESS_VOICES[2], "text": "Wire £1,240.50 to account ending in 8832.", "expect_digits": ["1240", "50", "8832"]},
    {"id": "itn_12", "voice": STRESS_VOICES[3], "text": "Supply power at 24.0 V DC and 3.5 A peak.", "expect_digits": ["24", "3", "5"]},
    {"id": "itn_13", "voice": STRESS_VOICES[0], "text": "Version 3.14.2 fixed 78% of API timeouts.", "expect_digits": ["3", "14", "2", "78"]},
    {"id": "itn_14", "voice": STRESS_VOICES[1], "text": "The room sits at 21.5 °C and 48% humidity.", "expect_digits": ["21", "5", "48"]},
    {"id": "itn_15", "voice": STRESS_VOICES[2], "text": "Send the JSON export to ops@example.org now.", "expect_digits": []},
    {"id": "itn_16", "voice": STRESS_VOICES[3], "text": "Visit https://huggingface.co/docs for the CLI guide.", "expect_digits": []},
    {"id": "itn_17", "voice": STRESS_VOICES[0], "text": "Ticket #4092 moved from P1 to P2 at 13:20.", "expect_digits": ["4092", "1", "2", "13", "20"]},
    {"id": "itn_18", "voice": STRESS_VOICES[1], "text": "Memory dropped from 2,215 MiB to 465 MiB.", "expect_digits": ["2215", "465"]},
    {"id": "itn_19", "voice": STRESS_VOICES[2], "text": "CPU usage stayed under 0.25x RTF for 60 min.", "expect_digits": ["0", "25", "60"]},
    {"id": "itn_20", "voice": STRESS_VOICES[3], "text": "Order 15 units of SKU-904B by Jan 5, 2027.", "expect_digits": ["15", "904", "5", "2027"]},
]

MODELS_MAP = {
    "stock": None,
    "v1_s2a": DISTILL_MODELS / "v1_s2a-q4_0-exp-q8_0-mix.gguf",
    "v1_s2b": DISTILL_MODELS / "v1_s2b-q4_0-exp-q8_0-mix.gguf",
}


def _emb_to_npy_b64(vec: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, np.asarray(vec, dtype=np.float32).reshape(-1), allow_pickle=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _synth_custom_request(
    adapter: Zonos3LeanAdapter,
    *,
    text: str,
    seed: int,
    max_tokens: int,
    speaker_id: str | None = None,
    speaker_embedding_b64: str | None = None,
    speaker_embedding_name: str = "unseen.npy",
    tags: list[str] | None = None,
) -> tuple[np.ndarray, int, float, bool, str | None]:
    import re as _re
    from bench_eval_v1 import _build_compressor

    assert adapter._client is not None
    send_text = text
    if getattr(adapter, "strip_trailing_pause", False) and "[" in send_text:
        send_text = _re.sub(r"(?:\s*\[pause:\s*[\d.]+\s*\])+\s*$", "", send_text, flags=_re.I).strip()
    is_tagged = bool(tags) or ("[" in send_text and "]" in send_text)
    req_temp = (
        adapter.expressive_temperature
        if (getattr(adapter, "expressive_temperature", None) is not None and is_tagged)
        else adapter.temperature
    )
    payload: dict[str, Any] = {
        "text": send_text,
        "stream": True,
        "format": "pcm",
        "language": "en_us",
        "speaker_mode": "embedding",
        "stream_decode": "prefix",
        "stream_codebooks": 1,
        "stream_codebooks_scope": "first",
        "decode_context": False,
        "silence_prefill_frames": adapter.silence_prefill_frames,
        "temperature": req_temp,
        "seed": int(seed),
        "max_tokens": int(max_tokens),
    }
    if getattr(adapter, "top_p", None) is not None:
        payload["top_p"] = float(adapter.top_p)
    if getattr(adapter, "min_p", None) is not None:
        payload["min_p"] = float(adapter.min_p)
    rep_p = (
        adapter.expressive_repetition_penalty
        if (getattr(adapter, "expressive_repetition_penalty", None) is not None and is_tagged)
        else getattr(adapter, "repetition_penalty", None)
    )
    rep_w = (
        adapter.expressive_repetition_window
        if (getattr(adapter, "expressive_repetition_window", None) is not None and is_tagged)
        else getattr(adapter, "repetition_window", None)
    )
    if rep_p is not None:
        payload["repetition_penalty"] = float(rep_p)
    if rep_w is not None:
        payload["repetition_window"] = int(rep_w)
    tn = getattr(adapter, "text_normalization", "auto")
    if tn == "true":
        payload["text_normalization"] = True
    elif tn == "false":
        payload["text_normalization"] = False
    elif tn == "auto" and is_tagged and "[pause:" in send_text.lower():
        payload["text_normalization"] = False
    if speaker_embedding_b64 is not None:
        payload["speaker_embedding_base64"] = speaker_embedding_b64
        payload["speaker_embedding_name"] = speaker_embedding_name
    elif speaker_id is not None:
        payload["speaker_embedding_id"] = speaker_id
    else:
        raise ValueError("Provide speaker_id or speaker_embedding_b64")

    import time

    sr = 44100
    comp = _build_compressor(getattr(adapter, "compressor_mode", "relaxed"), sr)
    chunks: list[np.ndarray] = []
    pending = bytearray()
    t0 = time.perf_counter()
    err: str | None = None
    try:
        with adapter._client.stream("POST", "/v2/generate", json=payload) as resp:
            if resp.status_code != 200:
                err = f"HTTP {resp.status_code}: {resp.read().decode('utf-8', 'replace')[:200]}"
            else:
                hsr = resp.headers.get("X-Sample-Rate")
                if hsr and hsr.isdigit():
                    sr = int(hsr)
                    comp = _build_compressor(getattr(adapter, "compressor_mode", "relaxed"), sr)
                for data in resp.iter_raw():
                    if not data:
                        continue
                    pending.extend(data)
                    aligned = (len(pending) // 4) * 4
                    if aligned <= 0:
                        continue
                    arr = np.frombuffer(bytes(pending[:aligned]), dtype="<f4").copy()
                    del pending[:aligned]
                    if comp is not None:
                        arr = comp.process(arr, flush=False)
                    if arr.size > 0:
                        chunks.append(arr)
                if comp is not None:
                    flushed = comp.process(np.empty(0, dtype=np.float32), flush=True)
                    if flushed.size > 0:
                        chunks.append(flushed)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
    gen_ms = (time.perf_counter() - t0) * 1000.0
    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    audio_s = audio.size / sr if sr else 0.0
    hit_cap = (audio_s >= ((max_tokens - 9) / 15.0) - 0.15) if max_tokens > 12 else False
    return audio, sr, gen_ms, hit_cap, err


def score_teacher_ceiling(
    parakeet: ParakeetTranscribeCppASR,
    whisper: WhisperLocalASR,
    wespeaker: WeSpeakerVerifier,
    mect: MectVerifier,
) -> dict[str, Any]:
    out_dir = RUNS_DIR / "v1_teacher_61b_ceiling"
    res_path = out_dir / "results.json"
    if res_path.is_file():
        print(f"[teacher] reusing existing {res_path}", flush=True)
        return json.loads(res_path.read_text(encoding="utf-8"))

    raw_dir = out_dir / "raw"
    norm_dir = out_dir / "norm"
    raw_dir.mkdir(parents=True, exist_ok=True)
    norm_dir.mkdir(parents=True, exist_ok=True)

    t_dir = V1_EVAL_DIR / "teacher_eval_v1"
    t_rows = {
        r["prompt_id"]: r
        for r in (json.loads(l) for l in (t_dir / "manifest_raw.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    eval_rows = load_eval_v1()
    manifest = json.loads(EVAL_MANIFEST.read_text(encoding="utf-8"))
    ref_wesp = {v: wespeaker.embed_file(ROOT_DIR / manifest["voices"][v]["ref_wav"]) for v in manifest["voices"]}
    ref_mect = {v: np.load(stock_dir() / f"{v}.embedding.npy", allow_pickle=False).astype(np.float32) for v in manifest["voices"]}
    from bench_eval_v1 import MECT_STRATIFIED_IDS

    records: list[dict[str, Any]] = []
    print(f"[teacher] scoring {len(eval_rows)} clips from {t_dir}...", flush=True)
    for row in eval_rows:
        tr = t_rows.get(row["id"])
        audio_path = (t_dir / tr["audio"]) if tr and tr.get("audio") else None
        raw_wav = raw_dir / f"{row['id']}.wav"
        norm_wav = norm_dir / f"{row['id']}.wav"
        if audio_path is not None and audio_path.is_file():
            audio, sr = sf.read(audio_path, dtype="float32", always_2d=False)
            if audio.ndim == 2:
                audio = audio.mean(axis=1)
            sf.write(raw_wav, np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16")
            sf.write(norm_wav, normalize_lufs(audio, sr, target_lufs=-23.0), sr, subtype="PCM_16")
            peak = float(np.max(np.abs(audio))) if audio.size else 0.0
            empty = bool(audio.size == 0 or peak < 0.001)
            err = None
        else:
            audio, sr, peak, empty, err = np.zeros(0, dtype=np.float32), 44100, 0.0, True, "missing_teacher_audio"

        audio_s = round(audio.size / sr, 3) if sr and audio.size else 0.0
        if not empty:
            hyp_p = parakeet._transcribe_blocking(resample_audio(audio, sr, 16000)).text
            hyp_w = whisper.transcribe(audio, sr)
            wer_p = compute_wer([row["plain_text"]], [hyp_p])
            wer_w = compute_wer([row["plain_text"]], [hyp_w])
            sim_w = round(cosine_similarity(wespeaker.embed(audio, sr), ref_wesp[row["voice"]]), 4)
            sim_m = (
                round(cosine_similarity(mect.embed_file(raw_wav), ref_mect[row["voice"]]), 4)
                if row["id"] in MECT_STRATIFIED_IDS else None
            )
            pros = compute_prosody_features(audio, sr, row["plain_text"])
            lufs_val = compute_lufs(audio, sr)
            tag_leak = compute_tag_read_aloud(row["tags"], row["plain_text"], hyp_p, hyp_w)
            lit_ok = compute_literal_word_retained(row["target_literal_words"], hyp_p, hyp_w)
            drop = compute_clause_or_repeat_drop(row["plain_text"], hyp_p) or compute_clause_or_repeat_drop(row["plain_text"], hyp_w)
            eos_flag = bool((tr and tr.get("runaway")) or compute_babble_or_runaway(row["plain_text"], hyp_w, audio_s, False, bucket=row["bucket"]))
            gaps = pros["quiet_gaps_norm"]
            breath = pros["breath_floor_norm"]
        else:
            hyp_p = hyp_w = ""
            wer_p = wer_w = 1.0
            sim_w, sim_m, lufs_val, breath = 0.0, None, None, 0.0
            pros = {"f0_median_hz": None, "f0_iqr_semitones": None, "rms_dynamic_range_db": 0.0, "spectral_tilt_db": 0.0, "speaking_rate_wps": 0.0, "pause_ratio": 0.0}
            gaps = {"gt180ms": 0, "gt240ms": 0, "gt500ms": 0}
            tag_leak, lit_ok, drop, eos_flag = False, (False if row["target_literal_words"] else None), True, False

        records.append({
            "id": row["id"], "voice": row["voice"], "bucket": row["bucket"], "custom": row["custom"],
            "text": row["text"], "plain_text": row["plain_text"], "sample_rate": sr,
            "raw_wav": str(raw_wav.relative_to(ROOT_DIR)).replace("\\", "/"),
            "norm_wav": str(norm_wav.relative_to(ROOT_DIR)).replace("\\", "/"),
            "audio_s": audio_s, "ttfa_raw_ms": 0.0, "ttfa_audible_ms": 0.0, "playable_120ms_ms": 0.0,
            "playout_stalls": 0, "gen_ms": 0.0, "rtf": 0.0, "cpu_s_per_audio_s": 0.0, "host_cpu_pct": 0.0,
            "rss_mib": 0.0, "private_mib": 0.0, "peak_rss_mib": 0.0,
            "wer_parakeet": wer_p, "wer_whisper": wer_w, "hyp_parakeet": hyp_p, "hyp_whisper": hyp_w,
            "empty_or_silent": empty, "eos_runaway": eos_flag, "tag_read_aloud": tag_leak,
            "literal_word_retained": lit_ok, "clause_or_repeat_drop": drop,
            "sim_mect": sim_m, "sim_independent": sim_w, "lufs": lufs_val,
            "soft_breath_floor_ratio": breath,
            "f0_median_hz": pros["f0_median_hz"], "f0_iqr_semitones": pros["f0_iqr_semitones"],
            "rms_dynamic_range_db": pros["rms_dynamic_range_db"], "spectral_tilt_db": pros["spectral_tilt_db"],
            "speaking_rate_wps": pros["speaking_rate_wps"], "pause_ratio": pros["pause_ratio"],
            "quiet_gaps_gt180ms": gaps["gt180ms"], "quiet_gaps_gt240ms": gaps["gt240ms"], "quiet_gaps_gt500ms": gaps["gt500ms"],
            "error": err,
        })

    summary = _summarize(records)
    payload = {
        "meta": {
            "schema": "voiceai.eval_v1_run/2",
            "run_id": "v1_teacher_61b_ceiling",
            "engine": "zonos3-small-61b-q8",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "config": {"source": "teacher_eval_v1", "precision": "q8"},
        },
        "summary": summary,
        "results": records,
    }
    res_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[teacher] DONE: WER(P/W)={summary['wer_parakeet']:.4f}/{summary['wer_whisper']:.4f} WeSpk={summary['sim_independent_mean']:.4f} tag_leak={summary['tag_read_aloud']} runaway={summary['eos_runaway']}", flush=True)
    return payload


def _select_unseen_50() -> tuple[list[dict[str, Any]], dict[str, pathlib.Path]]:
    u_dir = V1_EVAL_DIR / "unseen_synth_150"
    rows = [json.loads(l) for l in (u_dir / "manifest_raw.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_spk: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_spk.setdefault(r["voice"], []).append(r)
    chosen: list[dict[str, Any]] = []
    for spk in sorted(by_spk):
        srows = sorted(by_spk[spk], key=lambda x: x["prompt_id"])
        picked: list[dict[str, Any]] = []
        seen_b: set[str] = set()
        for r in srows:
            if r["bucket"] not in seen_b:
                picked.append(r)
                seen_b.add(r["bucket"])
                if len(picked) == 5:
                    break
        if len(picked) < 5:
            for r in srows:
                if r not in picked:
                    picked.append(r)
                    if len(picked) == 5:
                        break
        chosen.extend(picked)
    anchors = {p.stem: p for p in sorted((u_dir / "synth_anchors").glob("*.wav"))}
    return chosen, anchors


def _digit_groups(text: str) -> list[str]:
    clean = re.sub(r",(?=\d{3}\b)", "", text)
    return re.findall(r"\d+", clean)


def _count_digit_hits(hyp_w: str, expect_digits: list[str]) -> int:
    hyp_groups = Counter(g.lstrip("0") or "0" for g in _digit_groups(hyp_w))
    hits = 0
    for d in expect_digits:
        key = str(d).lstrip("0") or "0"
        if hyp_groups[key] > 0:
            hits += 1
            hyp_groups[key] -= 1
    return hits


def run_stress_tests(
    parakeet: ParakeetTranscribeCppASR,
    whisper: WhisperLocalASR,
    wespeaker: WeSpeakerVerifier,
    mect: MectVerifier,
    *,
    skip_synth: bool = False,
) -> dict[str, Any]:
    out_json = RESULTS_DIR / "v1_stress_suite.json"
    if skip_synth and out_json.is_file():
        print(f"[stress] reusing {out_json}", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    u_rows, u_anchors = _select_unseen_50()
    print(f"[stress] unseen OOD: {len(u_rows)} clips, {len(u_anchors)} anchors", flush=True)
    u_mect_b64: dict[str, str] = {}
    u_wesp_ref: dict[str, np.ndarray] = {}
    for spk, apath in u_anchors.items():
        u_mect_b64[spk] = _emb_to_npy_b64(mect.embed_file(apath))
        u_wesp_ref[spk] = wespeaker.embed_file(apath)

    # Score teacher on the same 50 unseen clips
    u_dir = V1_EVAL_DIR / "unseen_synth_150"
    teacher_unseen_recs = []
    for r in u_rows:
        ap = u_dir / r["audio"]
        audio, sr = sf.read(ap, dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        hyp_w = whisper.transcribe(audio, sr)
        hyp_p = parakeet._transcribe_blocking(resample_audio(audio, sr, 16000)).text
        sim_w = round(cosine_similarity(wespeaker.embed(audio, sr), u_wesp_ref[r["voice"]]), 4)
        pros = compute_prosody_features(audio, sr, r["plain_text"])
        teacher_unseen_recs.append({
            "id": r["prompt_id"], "voice": r["voice"], "bucket": r["bucket"],
            "plain_text": r["plain_text"], "hyp_p": hyp_p, "hyp_w": hyp_w, "sim_w": sim_w,
            "audio_s": round(audio.size / sr, 3),
            "tag_leak": compute_tag_read_aloud(r.get("tags") or [], r["plain_text"], hyp_p, hyp_w),
            "lit_ok": compute_literal_word_retained(r.get("target_literal_words") or [], hyp_p, hyp_w),
            "babble": compute_babble_or_runaway(r["plain_text"], hyp_w, audio.size / sr, False, bucket=r["bucket"]),
            "pros": pros,
        })

    stress_root = RUNS_DIR / "v1_stress"
    stress_root.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {
        "unseen_50": {"teacher_61b": _summarize_unseen(teacher_unseen_recs)},
        "long_form_20": {},
        "itn_20": {},
    }

    for label, gguf in MODELS_MAP.items():
        text_mode = "plain" if label == "stock" else "inline"
        print(f"[stress] starting zonos3-lean for {label} (text_mode={text_mode})...", flush=True)
        adapter = Zonos3LeanAdapter(
            gpu_decoder=True,
            compressor="relaxed",
            temperature=0.25,
            silence_prefill_frames=3,
            use_steer=False,
            backbone_gguf=gguf,
            text_mode=text_mode,
        )
        mdir = stress_root / label
        mdir.mkdir(parents=True, exist_ok=True)
        try:
            adapter.start()
            # 1) Unseen 50
            u_recs = []
            for r in u_rows:
                txt = r["text"] if text_mode == "inline" else r["plain_text"]
                mt = max(45, min(450, int(18 + max(len(txt), 12) * 2.1)))
                audio, sr, _, hit_cap, err = _synth_custom_request(
                    adapter, text=txt, seed=int(r.get("seed", 20261226)), max_tokens=mt,
                    speaker_embedding_b64=u_mect_b64[r["voice"]], speaker_embedding_name=f"{r['voice']}.npy",
                )
                audio_s = round(audio.size / sr, 3) if sr and audio.size else 0.0
                empty = bool(err or audio.size == 0 or float(np.max(np.abs(audio))) < 0.001)
                if not empty:
                    sf.write(mdir / f"u_{r['prompt_id']}.wav", np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16")
                    hyp_p = parakeet._transcribe_blocking(resample_audio(audio, sr, 16000)).text
                    hyp_w = whisper.transcribe(audio, sr)
                    sim_w = round(cosine_similarity(wespeaker.embed(audio, sr), u_wesp_ref[r["voice"]]), 4)
                    pros = compute_prosody_features(audio, sr, r["plain_text"])
                    tag_leak = compute_tag_read_aloud(r.get("tags") or [], r["plain_text"], hyp_p, hyp_w)
                    lit_ok = compute_literal_word_retained(r.get("target_literal_words") or [], hyp_p, hyp_w)
                    babble = compute_babble_or_runaway(r["plain_text"], hyp_w, audio_s, hit_cap, bucket=r["bucket"])
                else:
                    hyp_p, hyp_w, sim_w, tag_leak, lit_ok, babble = "", "", 0.0, False, (False if r.get("target_literal_words") else None), hit_cap
                    pros = {"breath_floor_norm": 0.0, "f0_iqr_semitones": None, "rms_dynamic_range_db": 0.0, "spectral_tilt_db": 0.0, "pause_ratio": 0.0}
                u_recs.append({
                    "id": r["prompt_id"], "voice": r["voice"], "bucket": r["bucket"],
                    "plain_text": r["plain_text"], "hyp_p": hyp_p, "hyp_w": hyp_w,
                    "sim_w": sim_w, "audio_s": audio_s, "empty": empty, "error": err,
                    "tag_leak": tag_leak, "lit_ok": lit_ok, "babble": babble, "pros": pros,
                })
            results["unseen_50"][label] = _summarize_unseen(u_recs)
            print(f"  [unseen_50:{label}] {json.dumps(results['unseen_50'][label]['overall'])}", flush=True)

            # 2) Long-form 20
            lf_recs = []
            for i, p in enumerate(LONG_FORM_PROMPTS):
                txt = p["text"] if text_mode == "inline" else p["plain_text"]
                sid = adapter._speakers[p["voice"]]
                audio, sr, _, hit_cap, err = _synth_custom_request(
                    adapter, text=txt, seed=20261300 + i, max_tokens=450, speaker_id=sid,
                )
                audio_s = round(audio.size / sr, 3) if sr and audio.size else 0.0
                empty = bool(err or audio.size == 0 or float(np.max(np.abs(audio))) < 0.001)
                if not empty:
                    sf.write(mdir / f"{p['id']}.wav", np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16")
                    hyp_p = parakeet._transcribe_blocking(resample_audio(audio, sr, 16000)).text
                    hyp_w = whisper.transcribe(audio, sr)
                    ref_toks = normalize_text(p["plain_text"]).split()
                    tail5 = ref_toks[-5:]
                    hyp_toks = set(normalize_text(hyp_w).split())
                    tail5_hits = sum(1 for t in tail5 if t in hyp_toks)
                    premature_eoa = bool(tail5_hits <= 2 or compute_clause_or_repeat_drop(p["plain_text"], hyp_w))
                    tag_leak = compute_tag_read_aloud(p["tags"], p["plain_text"], hyp_p, hyp_w)
                    pros = compute_prosody_features(audio, sr, p["plain_text"])
                else:
                    hyp_p, hyp_w, tail5_hits, premature_eoa, tag_leak = "", "", 0, True, False
                    pros = {"breath_floor_norm": 0.0, "f0_iqr_semitones": None, "rms_dynamic_range_db": 0.0}
                lf_recs.append({
                    "id": p["id"], "kind": p["kind"], "voice": p["voice"], "plain_text": p["plain_text"],
                    "hyp_p": hyp_p, "hyp_w": hyp_w, "audio_s": audio_s, "empty": empty, "error": err,
                    "wer_w": compute_wer([p["plain_text"]], [hyp_w]),
                    "wer_p": compute_wer([p["plain_text"]], [hyp_p]),
                    "tail5_hits": tail5_hits, "premature_eoa": premature_eoa, "tag_leak": tag_leak,
                    "pros": pros,
                })
            results["long_form_20"][label] = {
                "n": len(lf_recs),
                "empty": sum(r["empty"] for r in lf_recs),
                "premature_eoa": sum(r["premature_eoa"] for r in lf_recs),
                "premature_eoa_pct": round(sum(r["premature_eoa"] for r in lf_recs) / len(lf_recs) * 100.0, 2),
                "tag_leak": sum(r["tag_leak"] for r in lf_recs),
                "wer_whisper": compute_wer([r["plain_text"] for r in lf_recs], [r["hyp_w"] for r in lf_recs]),
                "wer_parakeet": compute_wer([r["plain_text"] for r in lf_recs], [r["hyp_p"] for r in lf_recs]),
                "wer_whisper_neutral": compute_wer([r["plain_text"] for r in lf_recs if r["kind"] == "neutral"], [r["hyp_w"] for r in lf_recs if r["kind"] == "neutral"]),
                "wer_whisper_expressive": compute_wer([r["plain_text"] for r in lf_recs if r["kind"] == "expressive"], [r["hyp_w"] for r in lf_recs if r["kind"] == "expressive"]),
                "mean_audio_s": round(float(np.mean([r["audio_s"] for r in lf_recs])), 2),
                "clips": lf_recs,
            }
            print(f"  [long_form_20:{label}] eoa={results['long_form_20'][label]['premature_eoa']}/20 wer_w={results['long_form_20'][label]['wer_whisper']:.4f} tag_leak={results['long_form_20'][label]['tag_leak']}", flush=True)

            # 3) Raw-LLM ITN 20
            itn_recs = []
            for i, p in enumerate(ITN_STRESS_PROMPTS):
                sid = adapter._speakers[p["voice"]]
                audio, sr, _, hit_cap, err = _synth_custom_request(
                    adapter, text=p["text"], seed=20261400 + i, max_tokens=220, speaker_id=sid,
                )
                audio_s = round(audio.size / sr, 3) if sr and audio.size else 0.0
                empty = bool(err or audio.size == 0 or float(np.max(np.abs(audio))) < 0.001)
                if not empty:
                    sf.write(mdir / f"{p['id']}.wav", np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16")
                    hyp_w = whisper.transcribe(audio, sr)
                    exp = p["expect_digits"]
                    hits = _count_digit_hits(hyp_w, exp)
                else:
                    hyp_w, exp, hits = "", p["expect_digits"], 0
                itn_recs.append({
                    "id": p["id"], "text": p["text"], "hyp_w": hyp_w, "audio_s": audio_s,
                    "empty": empty, "error": err, "wer_w": compute_wer([p["text"]], [hyp_w]),
                    "expect_digits": exp, "digit_hits": hits,
                })
            tot_exp = sum(len(r["expect_digits"]) for r in itn_recs)
            tot_hit = sum(r["digit_hits"] for r in itn_recs)
            results["itn_20"][label] = {
                "n": len(itn_recs),
                "empty": sum(r["empty"] for r in itn_recs),
                "wer_whisper_raw": compute_wer([r["text"] for r in itn_recs], [r["hyp_w"] for r in itn_recs]),
                "digit_recall_pct": round(tot_hit / tot_exp * 100.0, 2) if tot_exp else 100.0,
                "digits_hit": f"{tot_hit}/{tot_exp}",
                "clips": itn_recs,
            }
            print(f"  [itn_20:{label}] wer_w={results['itn_20'][label]['wer_whisper_raw']:.4f} digits={tot_hit}/{tot_exp} ({results['itn_20'][label]['digit_recall_pct']}%)", flush=True)
        finally:
            adapter.close()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def _summarize_unseen(recs: list[dict[str, Any]]) -> dict[str, Any]:
    lit = [r["lit_ok"] for r in recs if r["lit_ok"] is not None]
    by_b: dict[str, Any] = {}
    for b in ("neutral", "expressive", "adversarial", "short_ack", "literal_negative"):
        br = [r for r in recs if r["bucket"] == b]
        if not br:
            continue
        by_b[b] = {
            "n": len(br),
            "wer_w": compute_wer([x["plain_text"] for x in br], [x["hyp_w"] for x in br]),
            "wer_p": compute_wer([x["plain_text"] for x in br], [x["hyp_p"] for x in br]),
            "wespk": round(float(np.mean([x["sim_w"] for x in br])), 4),
            "babble": sum(bool(x["babble"]) for x in br),
            "tag_leak": sum(bool(x["tag_leak"]) for x in br),
        }
    return {
        "overall": {
            "n": len(recs),
            "empty": sum(bool(r.get("empty")) for r in recs),
            "wer_whisper": compute_wer([r["plain_text"] for r in recs], [r["hyp_w"] for r in recs]),
            "wer_parakeet": compute_wer([r["plain_text"] for r in recs], [r["hyp_p"] for r in recs]),
            "wespk_mean": round(float(np.mean([r["sim_w"] for r in recs])), 4),
            "babble": sum(bool(r["babble"]) for r in recs),
            "tag_leak": sum(bool(r["tag_leak"]) for r in recs),
            "literal_retained": f"{sum(lit)}/{len(lit)}" if lit else "n/a",
        },
        "by_bucket": by_b,
    }


def _prosody_delta(run_payload: dict[str, Any]) -> dict[str, Any]:
    b = run_payload["summary"].get("by_bucket", {})
    exp = b.get("expressive", {})
    neu = b.get("neutral", {})

    def _d(k: str) -> float | None:
        ev, nv = exp.get(k), neu.get(k)
        return round(float(ev) - float(nv), 4) if (ev is not None and nv is not None) else None

    return {
        "f0_iqr_st_delta": _d("f0_iqr_semitones_mean"),
        "rms_dr_db_delta": _d("rms_dynamic_range_db_mean"),
        "spectral_tilt_db_delta": _d("spectral_tilt_db_mean"),
        "pause_ratio_delta": _d("pause_ratio_mean"),
        "breath_floor_norm_delta": _d("soft_breath_floor_mean"),
    }


def _pair_stats(run_a: dict[str, Any], run_b: dict[str, Any], metric: str) -> dict[str, Any]:
    ma = {r["id"]: r.get(metric) for r in run_a["results"]}
    mb = {r["id"]: r.get(metric) for r in run_b["results"]}
    common = [k for k in sorted(ma) if k in mb and ma[k] is not None and mb[k] is not None]
    va = [float(ma[k]) for k in common]
    vb = [float(mb[k]) for k in common]
    ci = paired_bootstrap_ci(va, vb, n_resamples=2000, seed=42)
    ci["wilcoxon_p"] = wilcoxon_pvalue(va, vb)
    return ci


def build_comparison_and_blind(winner_q8_id: str | None, stress: dict[str, Any]) -> None:
    run_ids = ["v1_base_stock_p3", "v1_s2a_mix_p3", "v1_s2b_mix_p3", "v1_teacher_61b_ceiling"]
    if winner_q8_id and (RUNS_DIR / winner_q8_id / "results.json").is_file():
        run_ids.insert(3, winner_q8_id)
    if (RUNS_DIR / "v1_s1b_inline_sw36" / "results.json").is_file():
        run_ids.append("v1_s1b_inline_sw36")

    runs = {rid: json.loads((RUNS_DIR / rid / "results.json").read_text(encoding="utf-8")) for rid in run_ids}
    stock = runs["v1_base_stock_p3"]
    s2a = runs["v1_s2a_mix_p3"]
    s2b = runs["v1_s2b_mix_p3"]
    teacher = runs["v1_teacher_61b_ceiling"]

    paired = {}
    for cand_id in ("v1_s2a_mix_p3", "v1_s2b_mix_p3"):
        c = runs[cand_id]
        paired[f"{cand_id}_vs_stock"] = {
            "wespk": _pair_stats(c, stock, "sim_independent"),
            "wer_whisper": _pair_stats(c, stock, "wer_whisper"),
            "wer_parakeet": _pair_stats(c, stock, "wer_parakeet"),
            "breath_floor_norm": _pair_stats(c, stock, "soft_breath_floor_ratio"),
        }
    paired["v1_s2b_vs_v1_s2a"] = {
        "wespk": _pair_stats(s2b, s2a, "sim_independent"),
        "wer_whisper": _pair_stats(s2b, s2a, "wer_whisper"),
        "wer_parakeet": _pair_stats(s2b, s2a, "wer_parakeet"),
    }

    # Seat-2 Hard Go/No-Go Scorecard
    def _gate_eval(rid: str, label: str) -> dict[str, Any]:
        s = runs[rid]["summary"]
        lf = stress["long_form_20"][label]
        itn = stress["itn_20"][label]
        un = stress["unseen_50"][label]["overall"]
        sa = s["by_bucket"]["short_ack"]
        tag_pct = s["tag_read_aloud"] / max(1, s["n_total"]) * 100.0
        sa_babble_pct = sa["eos_runaway"] / max(1, sa["n_total"]) * 100.0
        lit_hit, lit_tot = (int(x) for x in s["literal_retained"].split("/")) if "/" in str(s["literal_retained"]) else (0, 1)
        lit_drop_pct = (1.0 - lit_hit / max(1, lit_tot)) * 100.0
        return {
            "long_form_eoa_le_2pct": {"pass": lf["premature_eoa_pct"] <= 2.0 and lf["wer_whisper_neutral"] <= 0.04, "val": f"{lf['premature_eoa_pct']}% eoa, neutral WER {lf['wer_whisper_neutral']:.4f}"},
            "unseen_wespk_ge_0p68": {"pass": un["wespk_mean"] >= 0.68 and (un["wespk_mean"] >= stress["unseen_50"]["stock"]["overall"]["wespk_mean"] - 0.05), "val": f"{un['wespk_mean']:.4f} (stock {stress['unseen_50']['stock']['overall']['wespk_mean']:.4f})"},
            "itn_wer_le_8pct_digits_ge_95": {"pass": itn["wer_whisper_raw"] <= 0.08 and itn["digit_recall_pct"] >= 95.0, "val": f"WER {itn['wer_whisper_raw']:.4f}, digits {itn['digits_hit']} ({itn['digit_recall_pct']}%)"},
            "tag_leak_le_2pct": {"pass": tag_pct <= 2.0, "val": f"{s['tag_read_aloud']}/{s['n_total']} ({tag_pct:.2f}%)"},
            "literal_drop_le_2pct": {"pass": lit_drop_pct <= 2.0, "val": f"{s['literal_retained']} ({lit_drop_pct:.2f}% drop)"},
            "short_ack_babble_le_3pct": {"pass": sa_babble_pct <= 3.0, "val": f"{sa['eos_runaway']}/{sa['n_total']} ({sa_babble_pct:.2f}%), WER {sa['wer_parakeet']:.4f}/{sa['wer_whisper']:.4f}"},
        }

    scorecard = {
        "v1_s2a": _gate_eval("v1_s2a_mix_p3", "v1_s2a"),
        "v1_s2b": _gate_eval("v1_s2b_mix_p3", "v1_s2b"),
    }
    full = {
        "schema": "voiceai.v1_full_comparison/1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "runs": {rid: {"config": p["meta"]["config"], "summary": p["summary"], "prosody_delta_exp_minus_neu": _prosody_delta(p)} for rid, p in runs.items()},
        "paired_stats": paired,
        "stress_summary": {
            "unseen_50": stress["unseen_50"],
            "long_form_20": {k: {fk: fv for fk, fv in v.items() if fk != "clips"} for k, v in stress["long_form_20"].items()},
            "itn_20": {k: {fk: fv for fk, fv in v.items() if fk != "clips"} for k, v in stress["itn_20"].items()},
        },
        "seat2_scorecard": scorecard,
    }
    (RESULTS_DIR / "v1_full_comparison.json").write_text(json.dumps(full, indent=2) + "\n", encoding="utf-8")

    # Build Markdown diagnostics report
    lines = [
        "# V1 Unconfounded Evaluation & OOD Diagnostics",
        "",
        f"Generated: `{full['timestamp_utc']}` · Common flags: `--gpu-decoder --compressor relaxed --temperature 0.25 --silence-prefill 3`, no `--steer`, per-clip frozen `seed`, `-23 LUFS` normalized prosody, penalized WER.",
        "",
        "## 1. Frozen `eval-v1` (120 clips, 6 voices)",
        "",
        "| Run | OK | Empty | Babble/EOS | WER (P/W) | WER OK-only (P/W) | Tag Leak | Literal | WeSpk | RTF p50 | TTFA raw/aud | Peak RSS |",
        "|---|---:|---:|---:|---|---|---:|---|---:|---:|---|---:|",
    ]
    for rid in run_ids:
        s = runs[rid]["summary"]
        lines.append(
            f"| `{rid}` | {s['n_ok']}/{s['n_total']} | {s['empty_or_silent']} | {s['eos_runaway']} | "
            f"{s['wer_parakeet']:.4f}/{s['wer_whisper']:.4f} | {s['wer_parakeet_ok_only']:.4f}/{s['wer_whisper_ok_only']:.4f} | "
            f"{s['tag_read_aloud']} | {s['literal_retained']} | {s['sim_independent_mean']:.4f} | "
            f"{s['rtf_p50']:.2f}x | {s['ttfa_raw_p50_ms']:.0f}/{s['ttfa_audible_p50_ms']:.0f} ms | {s['peak_rss_mib']:.0f} MiB |"
        )
    lines.extend(["", "## 2. Per-Bucket WER (Parakeet/Whisper, penalized)", "", "| Run | Neutral | Expressive | Adversarial | Short Ack | Literal Neg |", "|---|---|---|---|---|---|"])
    for rid in run_ids:
        b = runs[rid]["summary"]["by_bucket"]
        cols = [f"{b[k]['wer_parakeet']:.4f}/{b[k]['wer_whisper']:.4f}" if k in b else "n/a" for k in ("neutral", "expressive", "adversarial", "short_ack", "literal_negative")]
        lines.append(f"| `{rid}` | " + " | ".join(cols) + " |")

    lines.extend(["", "## 3. `-23 LUFS` Prosody Delta (`expressive - neutral`)", "", "| Run | F0 IQR Δ (st) | RMS DR Δ (dB) | Spectral Tilt Δ (dB) | Pause Ratio Δ | Breath Floor Δ |", "|---|---:|---:|---:|---:|---:|"])
    for rid in run_ids:
        pd = _prosody_delta(runs[rid])
        lines.append(f"| `{rid}` | {pd['f0_iqr_st_delta']} | {pd['rms_dr_db_delta']} | {pd['spectral_tilt_db_delta']} | {pd['pause_ratio_delta']} | {pd['breath_floor_norm_delta']} |")

    lines.extend(["", "## 4. Unseen-Speaker Zero-Shot (`unseen_synth_150`, 50 clips / 10 unseen speakers)", "", "| Engine | Empty | WER (P/W) | WeSpk | Babble | Tag Leak | Literal |", "|---|---:|---|---:|---:|---:|---|"])
    for k in ("teacher_61b", "stock", "v1_s2a", "v1_s2b"):
        o = stress["unseen_50"][k]["overall"]
        lines.append(f"| `{k}` | {o['empty']} | {o['wer_parakeet']:.4f}/{o['wer_whisper']:.4f} | {o['wespk_mean']:.4f} | {o['babble']} | {o['tag_leak']} | {o['literal_retained']} |")

    lines.extend(["", "## 5. Long-Form Premature-EOA Stress (`20` paragraphs, 35–60 words)", "", "| Engine | Empty | Premature EOA | WER (W) Neu/Exp | WER (P) | Tag Leak | Mean Dur |", "|---|---:|---:|---|---:|---:|---:|"])
    for k in ("stock", "v1_s2a", "v1_s2b"):
        lf = stress["long_form_20"][k]
        lines.append(f"| `{k}` | {lf['empty']} | {lf['premature_eoa']}/20 ({lf['premature_eoa_pct']}%) | {lf['wer_whisper_neutral']:.4f}/{lf['wer_whisper_expressive']:.4f} | {lf['wer_parakeet']:.4f} | {lf['tag_leak']} | {lf['mean_audio_s']:.2f}s |")

    lines.extend(["", "## 6. Raw-LLM ITN Stress (`20` prompts: currency, times, units, acronyms, URLs)", "", "| Engine | Empty | WER (Whisper Raw) | Digit Recall |", "|---|---:|---:|---|"])
    for k in ("stock", "v1_s2a", "v1_s2b"):
        it = stress["itn_20"][k]
        lines.append(f"| `{k}` | {it['empty']} | {it['wer_whisper_raw']:.4f} | {it['digits_hit']} ({it['digit_recall_pct']}%) |")

    lines.extend(["", "## 7. Seat-2 Hard Go/No-Go Scorecard", "", "| Gate | `v1_s2a` | `v1_s2b` |", "|---|---|---|"])
    for gk in scorecard["v1_s2a"]:
        a = scorecard["v1_s2a"][gk]
        b = scorecard["v1_s2b"][gk]
        lines.append(f"| `{gk}` | {'PASS' if a['pass'] else 'FAIL'} ({a['val']}) | {'PASS' if b['pass'] else 'FAIL'} ({b['val']}) |")

    lines.extend(["", "## 8. Paired Bootstrap 95% CIs & Wilcoxon p-values", "", "```json", json.dumps(paired, indent=2), "```"])
    (DOCS_DIR / "V1_EVAL_DIAGNOSTICS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[report] wrote {RESULTS_DIR / 'v1_full_comparison.json'} and {DOCS_DIR / 'V1_EVAL_DIAGNOSTICS.md'}", flush=True)

    # Build V1 blind listening room (36 groups x 4 engines = 144 clips)
    blind_runs = [
        RUNS_DIR / "v1_base_stock_p3",
        RUNS_DIR / "v1_s2a_mix_p3",
        RUNS_DIR / "v1_s2b_mix_p3",
        RUNS_DIR / "v1_teacher_61b_ceiling",
    ]
    blind_html = RUNS_DIR / "v1_eval_blind.html"
    blind_key = RUNS_DIR / "v1_eval_key.json"
    build_blind_room(blind_runs, blind_html, blind_key, seed=20261226, title="ZONOS3-Mini V1 vs Stock vs 61B Teacher (Blind ABX)")
    ver = verify_blind_html(blind_html, blind_key)
    print(f"[blind] {blind_html} -> {ver}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--winner-q8-run-id", default=None)
    p.add_argument("--skip-synth", action="store_true")
    args = p.parse_args()

    parakeet = ParakeetTranscribeCppASR(model_path=DEFAULT_HEX_PARAKEET, backend="cpu", n_threads=4)
    whisper = WhisperLocalASR(cpu_threads=2)
    wespeaker = WeSpeakerVerifier()
    mect = MectVerifier()

    score_teacher_ceiling(parakeet, whisper, wespeaker, mect)
    stress = run_stress_tests(parakeet, whisper, wespeaker, mect, skip_synth=args.skip_synth)

    winner = args.winner_q8_run_id
    if winner is None:
        for cand in ("v1_s2a_q8_p3", "v1_s2b_q8_p3"):
            if (RUNS_DIR / cand / "results.json").is_file():
                winner = cand
                break
    build_comparison_and_blind(winner, stress)


if __name__ == "__main__":
    main()
