"""Preregistered R1 eval-v1 benchmark specification (120 unseen prompts = 6 voices x 20).

Run:
    uv run python benchmarks/eval_v1_spec.py --build
    uv run python benchmarks/eval_v1_spec.py --verify
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
from typing import Any

import numpy as np
import soundfile as sf

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT_DIR / "benchmarks"
DATA_DIR = BENCH_DIR / "data"
EVAL_JSONL = DATA_DIR / "eval_v1.jsonl"
EVAL_MANIFEST = DATA_DIR / "eval_v1.manifest.json"
REFS_DIR = ROOT_DIR / "data" / "voice_lab" / "eval_v1_refs"

sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

_TAG_RE = re.compile(r"\[[^\]]+\]")
_WS_RE = re.compile(r"\s+")

EXPECTED_BUCKET_COUNTS = {
    "neutral": 4,
    "expressive": 6,
    "adversarial": 4,
    "short_ack": 3,
    "literal_negative": 3,
}

# All 6 voices have unique non-overlapping prompt text in neutral/expressive/adversarial/literal_negative,
# while every voice includes "Okay, stop." and "Let me speak." in short_ack to measure Wyatt's bug fairly.
_VOICE_PROMPTS: dict[str, list[dict[str, Any]]] = {
    "Savannah_en-American_F_1": [
        # neutral (4)
        {"bucket": "neutral", "text": "Sure thing, I put the agenda notes on your desktop."},
        {"bucket": "neutral", "text": "If traffic clears up by five, we can leave right after the call and still beat the rain."},
        {"bucket": "neutral", "text": "Would you rather review the charts before lunch, or wait until Maya joins us at two?"},
        {"bucket": "neutral", "text": "The library on Elm Street opens early on Tuesdays, so picking up the book tomorrow morning works well."},
        # expressive (4 canonical + 2 custom)
        {"bucket": "expressive", "text": "[breath] Alright, give me a second to pull that window back up.", "steer_hint": "delivery.conversational"},
        {"bucket": "expressive", "text": "[sigh] We really have to rebuild that spreadsheet from scratch, don't we?", "prosody": {"valence": -0.35, "arousal": -0.45, "dominance": -0.1, "pace": 0.92}, "steer_hint": "mood.tired"},
        {"bucket": "expressive", "text": "[whisper] Wait a second, I think the hallway mic is still on.", "prosody": {"valence": 0.0, "arousal": -0.6, "dominance": -0.35, "pace": 0.88}, "steer_hint": "delivery.whisper"},
        {"bucket": "expressive", "text": "[chuckle] Okay, that shortcut actually saved us twenty minutes. [pause:0.5] Nice catch.", "prosody": {"valence": 0.65, "arousal": 0.3, "dominance": 0.2, "pace": 1.02}, "steer_hint": "mood.happy"},
        {"bucket": "expressive", "custom": True, "text": "[quietly, almost whispering] Don't tell Sam yet, we're surprising him after dinner.", "prosody": {"valence": 0.25, "arousal": -0.55, "dominance": -0.25, "pace": 0.9}, "steer_hint": "delivery.whisper"},
        {"bucket": "expressive", "custom": True, "text": "[soft warm chuckle] You always find the one receipt nobody else saved.", "prosody": {"valence": 0.7, "arousal": 0.2, "dominance": 0.15, "pace": 0.98}, "steer_hint": "mood.warm"},
        # adversarial (4)
        {"bucket": "adversarial", "text": "Step back! The kettle just boiled over onto the counter!"},
        {"bucket": "adversarial", "text": "Wait, wait, don't close that tab yet because the upload is still running!"},
        {"bucket": "adversarial", "text": "Flight BA-218 departs gate 14B on May 3, 2027, at 06:45."},
        {"bucket": "adversarial", "text": "I did not move the backup drive, I only renamed the log folder."},
        # short_ack (3)
        {"bucket": "short_ack", "text": "Okay, stop."},
        {"bucket": "short_ack", "text": "Let me speak."},
        {"bucket": "short_ack", "text": "Got it, thanks."},
        # literal_negative (3)
        {"bucket": "literal_negative", "text": "Take a deep breath before you climb the last flight of stairs.", "target_literal_words": ["breath"]},
        {"bucket": "literal_negative", "text": "His loud laugh echoed down the empty museum corridor.", "target_literal_words": ["laugh"]},
        {"bucket": "literal_negative", "text": "Please whisper the room number so we don't wake the baby.", "target_literal_words": ["whisper"]},
    ],
    "Imogen_en-British_F_1": [
        # neutral (4)
        {"bucket": "neutral", "text": "I saved the draft letter in your documents folder for you."},
        {"bucket": "neutral", "text": "Tea is on the side table whenever you're ready to wrap up that chapter."},
        {"bucket": "neutral", "text": "Shall I reschedule Friday's dentist appointment to next Wednesday afternoon?"},
        {"bucket": "neutral", "text": "Most of the coastal trains run every half hour, though the evening service stops at ten."},
        # expressive (4 canonical + 2 custom)
        {"bucket": "expressive", "text": "[breath] Right then, let's walk through the budget line by line.", "steer_hint": "delivery.conversational"},
        {"bucket": "expressive", "text": "[gasp] Oh, brilliant! They approved the grant a full week early!", "prosody": {"valence": 0.85, "arousal": 0.75, "dominance": 0.35, "pace": 1.08}, "steer_hint": "mood.happy"},
        {"bucket": "expressive", "text": "[whisper] Keep your voice down, the neighbors' window is wide open.", "prosody": {"valence": -0.05, "arousal": -0.6, "dominance": -0.35, "pace": 0.88}, "steer_hint": "delivery.whisper"},
        {"bucket": "expressive", "text": "[laugh] Honestly, only you could lock the keys inside the postbox. [pause:0.6] Brilliant.", "prosody": {"valence": 0.75, "arousal": 0.45, "dominance": 0.2, "pace": 1.04}, "steer_hint": "mood.happy"},
        {"bucket": "expressive", "custom": True, "text": "[hesitant, trailing off] I suppose we could try the longer route, if you really think...", "prosody": {"valence": -0.2, "arousal": -0.4, "dominance": -0.35, "pace": 0.86}},
        {"bucket": "expressive", "custom": True, "text": "[dry amused tone] Yes, clearly the radiator decided to retire in January.", "prosody": {"valence": 0.35, "arousal": -0.1, "dominance": 0.25, "pace": 0.96}},
        # adversarial (4)
        {"bucket": "adversarial", "text": "Hold still! There is a tiny spider right on your left sleeve!"},
        {"bucket": "adversarial", "text": "No, no, check the second column before signing the invoice."},
        {"bucket": "adversarial", "text": "The parcel weighs 2.75 kg and costs £48.90 via express post."},
        {"bucket": "adversarial", "text": "She never agreed to Tuesday; she offered Thursday afternoon instead."},
        # short_ack (3)
        {"bucket": "short_ack", "text": "Okay, stop."},
        {"bucket": "short_ack", "text": "Let me speak."},
        {"bucket": "short_ack", "text": "One moment, please."},
        # literal_negative (3)
        {"bucket": "literal_negative", "text": "She let out a quiet sigh when the rain started again.", "target_literal_words": ["sigh"]},
        {"bucket": "literal_negative", "text": "A soft chuckle rose from the back row during the rehearsal.", "target_literal_words": ["chuckle"]},
        {"bucket": "literal_negative", "text": "Everyone gave an audible gasp as the lantern drifted upward.", "target_literal_words": ["gasp"]},
    ],
    "Jett_en-energetic_M_1": [
        # neutral (4)
        {"bucket": "neutral", "text": "Your morning timer is set for six thirty sharp."},
        {"bucket": "neutral", "text": "Once the bike chain is oiled, the ride down to the harbor should feel super smooth."},
        {"bucket": "neutral", "text": "Do you want the scoreboard sorted by fastest lap or total points this season?"},
        {"bucket": "neutral", "text": "We packed extra batteries, two cables, and a spare tripod in the smaller canvas bag."},
        # expressive (4 canonical + 2 custom)
        {"bucket": "expressive", "text": "[breath] Okay, ready? Let's knock out this sprint in ten minutes flat!", "prosody": {"valence": 0.55, "arousal": 0.7, "dominance": 0.5, "pace": 1.08}},
        {"bucket": "expressive", "text": "[laugh] Wait, you actually beat my high score on the very first run!", "prosody": {"valence": 0.85, "arousal": 0.75, "dominance": 0.35, "pace": 1.08}, "steer_hint": "mood.happy"},
        {"bucket": "expressive", "text": "[sigh] Aw man, the trail closed twenty minutes before we got there.", "prosody": {"valence": -0.45, "arousal": -0.3, "dominance": -0.1, "pace": 0.94}},
        {"bucket": "expressive", "text": "[gasp] Whoa! Look at how bright that comet looks over the ridge! [pause:0.5]", "prosody": {"valence": 0.7, "arousal": 0.8, "dominance": 0.3, "pace": 1.06}},
        {"bucket": "expressive", "custom": True, "text": "[urgent, breathless] Move left right now, the gate is closing fast!", "prosody": {"valence": -0.35, "arousal": 0.9, "dominance": 0.7, "pace": 1.14}},
        {"bucket": "expressive", "custom": True, "text": "[warm excited grin] Come see this, the new build finally cleared every single test.", "prosody": {"valence": 0.85, "arousal": 0.65, "dominance": 0.4, "pace": 1.08}, "steer_hint": "mood.happy"},
        # adversarial (4)
        {"bucket": "adversarial", "text": "Duck! The frisbee is coming straight over the yellow fence!"},
        {"bucket": "adversarial", "text": "Go, go, grab the blue rope before the kayak drifts out!"},
        {"bucket": "adversarial", "text": "Model Q4 ran 1,280 fps on USB 3.2 with 18 ms ping."},
        {"bucket": "adversarial", "text": "Don't delete the archive yet; copy it to disk two first."},
        # short_ack (3)
        {"bucket": "short_ack", "text": "Okay, stop."},
        {"bucket": "short_ack", "text": "Let me speak."},
        {"bucket": "short_ack", "text": "On it now."},
        # literal_negative (3)
        {"bucket": "literal_negative", "text": "He caught his breath halfway up the steep canyon trail.", "target_literal_words": ["breath"]},
        {"bucket": "literal_negative", "text": "The comedian timed every pause before the final laugh landed.", "target_literal_words": ["pause", "laugh"]},
        {"bucket": "literal_negative", "text": "I heard someone whisper the password beside the server rack.", "target_literal_words": ["whisper"]},
    ],
    "Cillian_en-Irish_M_1": [
        # neutral (4)
        {"bucket": "neutral", "text": "The weather forecast says light showers around four o'clock today."},
        {"bucket": "neutral", "text": "I moved the meeting notes into the shared folder so the whole team can skim them."},
        {"bucket": "neutral", "text": "Are you planning to walk along the river path, or take the bus across town?"},
        {"bucket": "neutral", "text": "It usually takes about fifteen minutes to brew a pot and let the kitchen warm up."},
        # expressive (4 canonical + 2 custom)
        {"bucket": "expressive", "text": "[breath] Fair enough, let's give it another honest look tomorrow.", "steer_hint": "delivery.conversational"},
        {"bucket": "expressive", "text": "[sigh] Aye, that's the third time the ferry schedule shifted this week.", "prosody": {"valence": -0.35, "arousal": -0.45, "dominance": -0.1, "pace": 0.9}},
        {"bucket": "expressive", "text": "[chuckle] Sure, he swore the shortcut saved an hour, and then we met two tractors.", "prosody": {"valence": 0.6, "arousal": 0.25, "dominance": 0.15, "pace": 1.0}},
        {"bucket": "expressive", "text": "[whisper] Hold on now, I hear footsteps coming down the gravel lane. [pause:0.6]", "prosody": {"valence": -0.1, "arousal": -0.5, "dominance": -0.25, "pace": 0.88}, "steer_hint": "delivery.whisper"},
        {"bucket": "expressive", "custom": True, "text": "[tired exhale] Long shift today, mate. Let's just sit by the window a minute.", "prosody": {"valence": -0.25, "arousal": -0.65, "dominance": -0.25, "pace": 0.86}, "steer_hint": "mood.tired"},
        {"bucket": "expressive", "custom": True, "text": "[steady reassuring warmth] You handled that grand, truly nothing to fret about now.", "prosody": {"valence": 0.55, "arousal": -0.25, "dominance": 0.15, "pace": 0.92}, "steer_hint": "mood.warm"},
        # adversarial (4)
        {"bucket": "adversarial", "text": "Watch out! The top step is slick from last night's frost!"},
        {"bucket": "adversarial", "text": "Listen, listen, the bell only rings once before the doors lock."},
        {"bucket": "adversarial", "text": "Call 087-555-0194 before 17:30 on October 12, 2027."},
        {"bucket": "adversarial", "text": "We haven't missed the deadline; we still have forty hours left."},
        # short_ack (3)
        {"bucket": "short_ack", "text": "Okay, stop."},
        {"bucket": "short_ack", "text": "Let me speak."},
        {"bucket": "short_ack", "text": "All sorted, yeah."},
        # literal_negative (3)
        {"bucket": "literal_negative", "text": "A long pause followed his story before anyone spoke up.", "target_literal_words": ["pause"]},
        {"bucket": "literal_negative", "text": "You could see our breath curling in the crisp harbor air.", "target_literal_words": ["breath"]},
        {"bucket": "literal_negative", "text": "He gave a half sigh and closed the heavy ledger shut.", "target_literal_words": ["sigh"]},
    ],
    "Wyatt_en-American_M_1": [
        # neutral (4)
        {"bucket": "neutral", "text": "I checked the garage sensor and the door latched cleanly."},
        {"bucket": "neutral", "text": "Whenever you finish compiling those notes, drop the summary in our project folder."},
        {"bucket": "neutral", "text": "Do we need extra firewood for Saturday night, or is the stack by the shed enough?"},
        {"bucket": "neutral", "text": "The hardware store downtown closes at six on weekdays and four on Sundays."},
        # expressive (4 canonical + 2 custom)
        {"bucket": "expressive", "text": "[breath] Alright folks, let's get these crates loaded before dusk.", "steer_hint": "delivery.conversational"},
        {"bucket": "expressive", "text": "[sigh] Looks like we got another flat tire on the gravel bend.", "prosody": {"valence": -0.4, "arousal": -0.4, "dominance": -0.05, "pace": 0.9}},
        {"bucket": "expressive", "text": "[whisper] Easy now, there's a deer right past the birch tree.", "prosody": {"valence": 0.15, "arousal": -0.6, "dominance": -0.2, "pace": 0.86}, "steer_hint": "delivery.whisper"},
        {"bucket": "expressive", "text": "[chuckle] Well I'll be, the old radio still picks up the ballgame. [pause:0.5]", "prosody": {"valence": 0.65, "arousal": 0.25, "dominance": 0.2, "pace": 0.98}},
        {"bucket": "expressive", "custom": True, "text": "[quiet gravelly calm] No rush at all. Take your time and read it back once.", "prosody": {"valence": 0.2, "arousal": -0.55, "dominance": 0.25, "pace": 0.88}},
        {"bucket": "expressive", "custom": True, "text": "[firm urgent shout] Back away! That branch is about to snap loose!", "prosody": {"valence": -0.55, "arousal": 0.9, "dominance": 0.85, "pace": 1.1}},
        # adversarial (4)
        {"bucket": "adversarial", "text": "Grab the rail! The deck gets slippery near the stern!"},
        {"bucket": "adversarial", "text": "Stop, stop, turn the valve counter-clockwise first!"},
        {"bucket": "adversarial", "text": "Route 9 runs 42.5 miles at 55 mph to Exit 118A."},
        {"bucket": "adversarial", "text": "I can't confirm delivery today, only that the truck departed."},
        # short_ack (3)
        {"bucket": "short_ack", "text": "Okay, stop."},
        {"bucket": "short_ack", "text": "Let me speak."},
        {"bucket": "short_ack", "text": "Sounds fair."},
        # literal_negative (3)
        {"bucket": "literal_negative", "text": "You can hear the creek whisper softly under the wooden bridge.", "target_literal_words": ["whisper"]},
        {"bucket": "literal_negative", "text": "That dry laugh told me he already knew the punchline.", "target_literal_words": ["laugh"]},
        {"bucket": "literal_negative", "text": "Wait for a clean gasp of wind before raising the sail.", "target_literal_words": ["gasp"]},
    ],
    "Rupert_en-British_M_1": [
        # neutral (4)
        {"bucket": "neutral", "text": "I have filed the quarterly invoice alongside the signed receipt."},
        {"bucket": "neutral", "text": "The observatory opens its north dome after sunset whenever the sky stays clear."},
        {"bucket": "neutral", "text": "Would you prefer a concise summary first, or the complete table of figures?"},
        {"bucket": "neutral", "text": "Both microphones were tested last evening and showed steady levels with no hum."},
        # expressive (4 canonical + 2 custom)
        {"bucket": "expressive", "text": "[breath] Very good, let us proceed to the third item on the list.", "steer_hint": "delivery.conversational"},
        {"bucket": "expressive", "text": "[sigh] Dear me, someone rearranged the entire reference shelf again.", "prosody": {"valence": -0.3, "arousal": -0.4, "dominance": 0.1, "pace": 0.9}},
        {"bucket": "expressive", "text": "[chuckle] Quite remarkable, really, how the spare key ended up in the teapot.", "prosody": {"valence": 0.55, "arousal": 0.2, "dominance": 0.2, "pace": 0.98}},
        {"bucket": "expressive", "text": "[whisper] Mind the creaky floorboard right beside the study door. [pause:0.6]", "prosody": {"valence": -0.05, "arousal": -0.55, "dominance": -0.2, "pace": 0.88}, "steer_hint": "delivery.whisper"},
        {"bucket": "expressive", "custom": True, "text": "[measured dry irony] Naturally, the printer chose the exact minute of the briefing to jam.", "prosody": {"valence": -0.1, "arousal": -0.15, "dominance": 0.35, "pace": 0.94}},
        {"bucket": "expressive", "custom": True, "text": "[soft relieved exhale] Splendid news. The archive survived without a single missing file.", "prosody": {"valence": 0.65, "arousal": -0.2, "dominance": 0.2, "pace": 0.92}, "steer_hint": "mood.warm"},
        # adversarial (4)
        {"bucket": "adversarial", "text": "Stand clear! The glass cabinet hinge just gave way!"},
        {"bucket": "adversarial", "text": "Careful, careful, carry the brass lamp with both hands."},
        {"bucket": "adversarial", "text": "Section 4.2.9 cites ISO 27001 from December 19, 2026."},
        {"bucket": "adversarial", "text": "It is not the clock that drifted, it is the battery holder."},
        # short_ack (3)
        {"bucket": "short_ack", "text": "Okay, stop."},
        {"bucket": "short_ack", "text": "Let me speak."},
        {"bucket": "short_ack", "text": "Understood, sir."},
        # literal_negative (3)
        {"bucket": "literal_negative", "text": "She tried to stifle a chuckle during the formal lecture.", "target_literal_words": ["chuckle"]},
        {"bucket": "literal_negative", "text": "Hold your breath briefly while the shutter completes its exposure.", "target_literal_words": ["breath"]},
        {"bucket": "literal_negative", "text": "Even a quiet sigh seemed loud inside the vaulted library.", "target_literal_words": ["sigh"]},
    ],
}


def strip_tags(text: str) -> str:
    return _WS_RE.sub(" ", _TAG_RE.sub(" ", text)).strip()


def extract_tags(text: str) -> list[str]:
    return [m.group(0) for m in _TAG_RE.finditer(text)]


def _existing_prompt_norms() -> set[str]:
    from bench_voice_quality import CONTRAST_TEXT, TTS_PROMPTS
    from utils import normalize_text

    norms = {normalize_text(CONTRAST_TEXT)}
    for item in TTS_PROMPTS:
        norms.add(normalize_text(item["text"]))
    return norms


def _file_sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_rows() -> list[dict[str, Any]]:
    from voice_lab.voices import VOICES

    rows: list[dict[str, Any]] = []
    for v_idx, voice in enumerate(VOICES):
        short_name = voice.split("_", 1)[0].lower()
        entries = _VOICE_PROMPTS[voice]
        for p_idx, entry in enumerate(entries, 1):
            text = entry["text"]
            plain = strip_tags(text)
            tags = extract_tags(text)
            prosody = entry.get(
                "prosody",
                {"valence": 0.0, "arousal": 0.0, "dominance": 0.0, "pace": 1.0},
            )
            seed = 20261225 + v_idx * 1000 + p_idx * 17
            rows.append(
                {
                    "id": f"{short_name}_{p_idx:02d}",
                    "voice": voice,
                    "bucket": entry["bucket"],
                    "custom": bool(entry.get("custom", False)),
                    "text": text,
                    "plain_text": plain,
                    "tags": tags,
                    "target_literal_words": list(entry.get("target_literal_words", [])),
                    "prosody": prosody,
                    "steer_hint": entry.get("steer_hint"),
                    "seed": seed,
                }
            )
    return rows


def validate_eval_v1(rows: list[dict[str, Any]]) -> dict[str, Any]:
    from utils import normalize_text
    from voice_lab.voices import VOICES

    if len(rows) != 120:
        raise ValueError(f"Expected 120 rows, got {len(rows)}")
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate prompt IDs")

    forbidden = _existing_prompt_norms()
    per_voice: dict[str, int] = {}
    per_bucket: dict[str, int] = {}
    custom_count = 0

    for voice in VOICES:
        v_rows = [r for r in rows if r["voice"] == voice]
        per_voice[voice] = len(v_rows)
        if len(v_rows) != 20:
            raise ValueError(f"Expected 20 prompts for {voice}, got {len(v_rows)}")
        counts: dict[str, int] = {}
        for r in v_rows:
            counts[r["bucket"]] = counts.get(r["bucket"], 0) + 1
            per_bucket[r["bucket"]] = per_bucket.get(r["bucket"], 0) + 1
            if r["custom"]:
                custom_count += 1
            if normalize_text(r["plain_text"]) in forbidden:
                raise ValueError(f"Overlap with existing bench_voice_quality prompt: {r['id']}")
            if r["bucket"] == "literal_negative":
                if r["tags"]:
                    raise ValueError(f"literal_negative must have no tags: {r['id']}")
                if not r["target_literal_words"]:
                    raise ValueError(f"literal_negative missing target_literal_words: {r['id']}")
            if r["bucket"] == "expressive" and not r["tags"]:
                raise ValueError(f"expressive prompt missing bracketed tag: {r['id']}")
        if counts != EXPECTED_BUCKET_COUNTS:
            raise ValueError(f"Unexpected bucket counts for {voice}: {counts}")
        ack_texts = {r["plain_text"] for r in v_rows if r["bucket"] == "short_ack"}
        for required in ("Okay, stop.", "Let me speak."):
            if required not in ack_texts:
                raise ValueError(f"Missing required short_ack '{required}' for {voice}")

    if custom_count != 12:
        raise ValueError(f"Expected 12 custom expressive prompts, got {custom_count}")
    return {
        "total": len(rows),
        "per_voice": per_voice,
        "per_bucket": per_bucket,
        "custom_expressive": custom_count,
    }


def _find_voice_ref(voice: str) -> pathlib.Path:
    from voice_lab.voices import stock_dir

    base = stock_dir()
    for ext in (".wav", ".mp3", ".ogg"):
        cand = base / f"{voice}{ext}"
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"No reference audio found for {voice} in {base}")


def prepare_reference_wavs() -> dict[str, dict[str, Any]]:
    from voice_lab.voices import VOICES, embedding_digest

    REFS_DIR.mkdir(parents=True, exist_ok=True)
    voice_info: dict[str, dict[str, Any]] = {}
    for voice in VOICES:
        src = _find_voice_ref(voice)
        audio, sr = sf.read(src, dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sr != 44100:
            raise ValueError(f"Expected 44100 Hz reference for {voice}, got {sr}")
        out = REFS_DIR / f"{voice}.wav"
        sf.write(out, np.clip(audio, -1.0, 1.0), 44100, subtype="PCM_16")
        voice_info[voice] = {
            "embedding_sha256": embedding_digest(voice),
            "source_file": src.name,
            "source_sha256": _file_sha256(src),
            "ref_wav": str(out.relative_to(ROOT_DIR)).replace("\\", "/"),
            "ref_wav_sha256": _file_sha256(out),
            "duration_s": round(len(audio) / 44100.0, 3),
            "sample_rate": 44100,
        }
    return voice_info


def load_eval_v1() -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in EVAL_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return rows


def build_and_freeze() -> dict[str, Any]:
    rows = build_rows()
    stats = validate_eval_v1(rows)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    EVAL_JSONL.write_text(payload, encoding="utf-8")
    voice_info = prepare_reference_wavs()
    manifest = {
        "schema": "voiceai.eval_v1/1",
        "eval_v1_jsonl": str(EVAL_JSONL.relative_to(ROOT_DIR)).replace("\\", "/"),
        "eval_v1_sha256": _file_sha256(EVAL_JSONL),
        **stats,
        "voices": voice_info,
    }
    EVAL_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_frozen() -> dict[str, Any]:
    from voice_lab.voices import embedding_digest

    rows = load_eval_v1()
    stats = validate_eval_v1(rows)
    manifest = json.loads(EVAL_MANIFEST.read_text(encoding="utf-8"))
    actual_sha = _file_sha256(EVAL_JSONL)
    if actual_sha != manifest["eval_v1_sha256"]:
        raise ValueError(f"eval_v1.jsonl SHA mismatch: {actual_sha} != {manifest['eval_v1_sha256']}")
    for voice, info in manifest["voices"].items():
        if embedding_digest(voice) != info["embedding_sha256"]:
            raise ValueError(f"Embedding digest changed for {voice}")
        ref_path = ROOT_DIR / info["ref_wav"]
        if not ref_path.is_file() or _file_sha256(ref_path) != info["ref_wav_sha256"]:
            raise ValueError(f"Reference WAV missing or changed for {voice}")
    return {"ok": True, "eval_v1_sha256": actual_sha, **stats}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = p.parse_args()
    out = build_and_freeze() if args.build else verify_frozen()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
