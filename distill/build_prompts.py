"""Deterministic prompt curriculum builder & zero-leakage validator for ZONOS3 distillation.

Generates:
- distill/data/stage0_smoke_120.jsonl (120 prompts = 6 VoiceAI voices x 20)
- distill/data/stage1_pilot_prompts.jsonl (6,000 prompts = ~12-15 clean h target post-QC)
- distill/data/curriculum_manifest.json (SHA-256 pinned counts & zero-leakage attestation)

Guarantees zero normalized-text overlap with:
- benchmarks/data/eval_v1.jsonl (including short_ack sentences!)
- benchmarks/bench_voice_quality.py (TTS_PROMPTS & CONTRAST_TEXT)
- All 12 held-out custom bracket cues in eval_v1.jsonl

Run:
    uv run python distill/build_prompts.py --build
    uv run python distill/build_prompts.py --verify
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import re
import sys
from typing import Any

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
DISTILL_DIR = ROOT_DIR / "distill"
DATA_DIR = DISTILL_DIR / "data"
STAGE0_JSONL = DATA_DIR / "stage0_smoke_120.jsonl"
STAGE1_JSONL = DATA_DIR / "stage1_pilot_prompts.jsonl"
STAGE1_10K_JSONL = DATA_DIR / "stage1_pilot_10k.jsonl"
MANIFEST_JSON = DATA_DIR / "curriculum_manifest.json"
EVAL_V1_JSONL = ROOT_DIR / "benchmarks" / "data" / "eval_v1.jsonl"

sys.path.insert(0, str(ROOT_DIR / "benchmarks"))
sys.path.insert(0, str(ROOT_DIR / "src"))

from utils import normalize_text  # noqa: E402
from voice_lab.voices import VOICES  # noqa: E402

_TAG_RE = re.compile(r"\[[^\]]+\]")
_WS_RE = re.compile(r"\s+")

# Strictly held-out custom cues from benchmarks/data/eval_v1.jsonl (never used in training).
HELD_OUT_CUSTOM_CUES = frozenset(
    {
        "[dry amused tone]",
        "[firm urgent shout]",
        "[hesitant, trailing off]",
        "[measured dry irony]",
        "[quiet gravelly calm]",
        "[quietly, almost whispering]",
        "[soft relieved exhale]",
        "[soft warm chuckle]",
        "[steady reassuring warmth]",
        "[tired exhale]",
        "[urgent, breathless]",
        "[warm excited grin]",
    }
)

# Tier-1 canonical inline tags (mapped faithfully to ZONOS3-Small native spellings).
CANONICAL_TAGS: list[tuple[str, str, str]] = [
    ("[breath]", "[breath]", "Natural conversational delivery with an audible inhale before speaking."),
    ("[sigh]", "[Sigh]", "Let out a genuine audible sigh before speaking with weary resignation."),
    ("[laugh]", "[Laughter]", "Warm natural laugh woven into the line."),
    ("[chuckle]", "[chuckle]", "Soft, natural chuckle before delivering the remark."),
    ("[gasp]", "[gasp]", "Sharp surprised gasp before reacting."),
    ("[whisper]", "[Whispering]", "Soft close-mic whisper with clear enunciation."),
    ("[pause:0.5]", "[pause:0.5]", "Respect the short beat pause naturally between phrases."),
    ("[pause:0.8]", "[pause:0.8]", "Hold a natural reflective pause before finishing the sentence."),
]

# Tier-2 seen custom stage directions (disjoint from all 12 eval_v1 held-out cues!).
SEEN_CUSTOM_CUES: list[tuple[str, str]] = [
    ("[weary, quiet sigh]", "Sound tired and softly resigned, keeping the words clear."),
    ("[warm, playful chuckle]", "Speak with a light, playful warmth and a gentle smile in the voice."),
    ("[hushed and conspiratorial]", "Lower the voice closely as if sharing a secret across a table."),
    ("[fast, rushing slightly]", "Deliver briskly with slight urgency while articulating every word."),
    ("[relieved, letting go]", "Exhale softly with relief and calm, settled pacing."),
    ("[gentle, comforting tone]", "Soft, unhurried, and genuinely reassuring."),
    ("[bright, delighted energy]", "Sound genuinely pleased and upbeat without shouting."),
    ("[skeptical, eyebrow raised]", "Subtle dry skepticism and crisp conversational timing."),
    ("[hesitant, pausing to think]", "Search slightly for the next phrase with natural micro-pauses."),
    ("[low, serious warning]", "Grounded, calm, and firm with clear emphasis on the warning."),
    ("[wry, understated humor]", "Light dry wit with subtle inflection rather than broad comedy."),
    ("[sleepy, late-night calm]", "Relaxed, slightly slower cadence as if winding down after midnight."),
    ("[crisp, focused urgency]", "Direct, alert, and sharply paced for an action moment."),
    ("[tender, softly smiling]", "Affectionate, quiet warmth with relaxed breath support."),
    ("[exasperated, half-laughing]", "Mild disbelief mixed with reluctant amusement."),
    ("[breathless, just arrived]", "Slightly winded opening breath, settling by the end of the line."),
    ("[calm, matter-of-fact]", "Even, steady, unhurried delivery with clean pauses."),
    ("[curious, leaning in]", "Inquisitive rising tone showing genuine interest."),
]

# 24 synthetic Voice-Design speakers so Mini generalizes zero-shot MECT embeddings.
SYNTHETIC_SPEAKERS: list[tuple[str, str]] = [
    ("syn_f_01", "Young American woman in her mid-twenties with a clear, warm alto voice and natural pacing."),
    ("syn_f_02", "British woman in her thirties with a crisp RP accent and calm studio articulation."),
    ("syn_f_03", "Irish woman in her forties with a melodic Dublin lilt and gentle warmth."),
    ("syn_f_04", "Scottish woman in her late twenties with a bright, energetic delivery."),
    ("syn_f_05", "Australian woman in her thirties with a relaxed, friendly conversational tone."),
    ("syn_f_06", "Canadian woman in her fifties with a rich, steady documentary narrator voice."),
    ("syn_f_07", "Soft-spoken young woman with slight vocal breathiness and intimate mic presence."),
    ("syn_f_08", "Southern American woman in her thirties with warm, unhurried storytelling cadence."),
    ("syn_f_09", "Indian English woman in her late twenties with articulate, cheerful clarity."),
    ("syn_f_10", "Older British woman in her sixties with dignified, dryly amused phrasing."),
    ("syn_f_11", "New Zealand woman in her twenties with lively, upbeat conversational energy."),
    ("syn_f_12", "Mid-Atlantic woman in her forties with crisp, composed newsroom poise."),
    ("syn_m_01", "American man in his thirties with a smooth baritone and relaxed conversational pace."),
    ("syn_m_02", "British man in his forties with a refined London accent and measured cadence."),
    ("syn_m_03", "Irish man in his thirties with a warm Cork inflection and natural humor."),
    ("syn_m_04", "Scottish man in his fifties with a resonant gravelly bass and steady warmth."),
    ("syn_m_05", "Australian man in his twenties with an upbeat, candid everyday speaking style."),
    ("syn_m_06", "Canadian man in his forties with a calm, reassuring technical host tone."),
    ("syn_m_07", "Young American man in his early twenties with crisp, energetic curiosity."),
    ("syn_m_08", "Older American man in his sixties with thoughtful, unhurried fireside warmth."),
    ("syn_m_09", "Indian English man in his thirties with articulate, friendly pacing."),
    ("syn_m_10", "Midwest American man in his fifties with grounded, plainspoken clarity."),
    ("syn_m_11", "Soft-spoken British man in his thirties with gentle late-night radio timbre."),
    ("syn_m_12", "Texan man in his forties with an easygoing, slightly gravelly conversational tone."),
]

# Combinatorial sentence banks (guarantees thousands of unique, natural spoken lines).
_SUBJECTS = [
    "the morning train", "our shared calendar", "the backup drive", "the north porch lamp",
    "that draft proposal", "the harbor ferry", "the kitchen timer", "the weather radar",
    "the new firmware build", "your guitar case", "the downstairs radiator", "the archive folder",
    "the coffee grinder", "the trail map", "the conference room projector", "the cedar workbench",
    "the evening forecast", "the bicycle pump", "the upstairs window latch", "the shipping crate",
    "the pantry shelf", "the audio interface", "the corner bakery", "the garden hose",
    "the winter coat rack", "the local bookstore", "the test bench power supply", "the notebook cover",
    "the spare charger", "the bridge traffic lane", "the studio microphone", "the dining table",
]
_NEUTRAL_VERBS = [
    "is finally ready whenever you want to inspect it",
    "should be cleared out before the afternoon rush begins",
    "looks much tidier after we reorganized the lower drawer",
    "needs another quick look before we send out the update",
    "stayed remarkably quiet throughout the entire second half",
    "turned out simpler to fix than we expected last Tuesday",
    "might run ten minutes behind because of the crosswind",
    "arrived right on schedule despite the drizzle outside",
    "works smoothly as long as we keep the cable coiled loosely",
    "already moved over to the main shelf beside the folder",
    "holds up well even when the room gets fairly loud",
    "fits cleanly inside the canvas bag with room to spare",
]
_TAIL_CLAUSES = [
    "so we can wrap up early.",
    "if you still want to join us.",
    "right after the next meeting ends.",
    "without touching any of the older files.",
    "before the sky clouds over again.",
    "just let me know what works best.",
    "so nothing gets left behind tomorrow.",
    "while the light is still good outside.",
    "and I left a note beside the door.",
    "once everyone checks back in.",
]
_SHORT_ACKS = [
    "Got it.", "Sure thing.", "Hold on.", "Right away.", "One second.", "Fair enough.",
    "Sounds good.", "All set.", "Noted.", "Wait, stop.", "Go ahead.", "Understood.",
    "Makes sense.", "Almost done.", "Good point.", "On my way.", "Leave it.", "Try again.",
    "Check that.", "All clear.", "Fine by me.", "Copy that.", "No worries.", "Let's check.",
    "Just a sec.", "Very well.", "Stay put.", "Look closely.", "I hear you.", "Nice work.",
    "Slow down.", "Keep going.", "Done already.", "Wait a beat.", "That works.", "Right here.",
]
_EXPRESSIVE_BODIES = [
    "I completely forgot we scheduled two reviews back to back.",
    "we actually pulled that off with five minutes to spare.",
    "the spare cable was sitting right underneath my elbow the whole time.",
    "nobody warned us the wind would pick up this fast on the ridge.",
    "that might be the cleanest take we recorded all month.",
    "I think someone flipped the breaker in the hallway closet again.",
    "you managed to find the exact tiny screw that rolled under the bench.",
    "the whole street looks completely different once the snow settles.",
    "we probably should have brought the heavier umbrella today.",
    "every single green light stayed open from the dock to the park.",
    "I swear the kettle always waits until I sit down before whistling.",
    "that second chorus gave me chills right away.",
    "I kept checking the wrong folder for nearly twenty minutes.",
    "look at how sharp the mountains look right after the storm.",
    "maybe we just sit quietly for a minute before tackling the inbox.",
    "I cannot believe the old thermostat held steady through the freeze.",
    "keep your eyes on the far left step near the railing.",
    "that shortcut turned a twenty minute detour into a breeze.",
    "my desk finally stayed clear for two whole days in a row.",
    "the backup battery clicked on before anyone noticed the blink.",
    "we forgot to grab the extra batteries sitting by the fridge.",
    "that last chord echoed through the stairwell longer than expected.",
    "she solved the wiring puzzle before I finished pouring coffee.",
    "the fog lifted right as the morning boat cleared the breakwater.",
    "I dropped my keys straight between the seat cushion and the rail.",
    "everyone smiled the instant the projector finally found the signal.",
]
_ADV_PREFIXES = [
    "Watch out! ", "Listen, listen, ", "Wait, wait, ", "No, no, ", "Careful now, ",
    "Hold on, hold on, ", "Move back! ", "Stop, stop, ", "Do not forget: ", "Double-check! ",
]
_ADV_BODIES = [
    "flight KL-409 boards at gate 22C on August 14, 2027, at 07:35.",
    "the server returned 503 for 14.2 seconds at 1,840 requests per second.",
    "I did not rename the staging table, I only updated index four.",
    "invoice #7842 totals $319.45 including 8.25% local shipping.",
    "unit B-19 requires 24.0 V DC, never 48 V AC on the control pin.",
    "the package measures 38.5 cm by 21.0 cm and weighs 4.65 kg.",
    "we haven't finalized Friday's slot; we proposed Monday morning instead.",
    "press Escape twice, then enter code 94-11-60 before the relay resets.",
    "section 7.3.1 supersedes draft revision 2.0 effective October 9, 2027.",
    "temperature dropped from 18.4 C to 6.9 C in under forty minutes.",
]
_LITERAL_TEMPLATES: list[tuple[str, str]] = [
    ("breath", "Slow your breath for a count of four before starting {s}."),
    ("breath", "He took a steadying breath and checked {s} one more time."),
    ("breath", "Our breath turned misty in the cold air beside {s}."),
    ("sigh", "She gave a faint sigh when she noticed {s}."),
    ("sigh", "A tired sigh drifted across the room near {s}."),
    ("sigh", "Even a quiet sigh sounded unmistakable beside {s}."),
    ("laugh", "His sudden laugh echoed off the tiles near {s}."),
    ("laugh", "A bright laugh broke the tension once we opened {s}."),
    ("laugh", "Everyone shared a short laugh while fixing {s}."),
    ("chuckle", "A gentle chuckle escaped him as he pointed at {s}."),
    ("chuckle", "She hid a quiet chuckle behind her notebook near {s}."),
    ("chuckle", "That warm chuckle made checking {s} feel far easier."),
    ("gasp", "A soft gasp swept the front row beside {s}."),
    ("gasp", "You could hear a sharp gasp right after {s} tilted."),
    ("gasp", "The crowd let out a gasp when they spotted {s}."),
    ("whisper", "We kept every whisper low enough not to disturb {s}."),
    ("whisper", "A faint whisper carried straight down the corridor past {s}."),
    ("whisper", "Even a careful whisper echoed softly beside {s}."),
    ("pause", "Leave a thoughtful pause after summarizing {s}."),
    ("pause", "There was an awkward pause before anyone answered about {s}."),
    ("pause", "A brief pause made the punchline about {s} land better."),
]


def _strip_tags(text: str) -> str:
    return _WS_RE.sub(" ", _TAG_RE.sub(" ", text)).strip()


def _extract_tags(text: str) -> list[str]:
    return [m.group(0) for m in _TAG_RE.finditer(text)]


def _prompt_id(prefix: str, voice: str, bucket: str, text: str, idx: int) -> str:
    digest = hashlib.sha256(f"{prefix}|{voice}|{bucket}|{idx}|{text}".encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _forbidden_norms() -> set[str]:
    norms: set[str] = set()
    if EVAL_V1_JSONL.is_file():
        for line in EVAL_V1_JSONL.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            norms.add(normalize_text(row["plain_text"]))
            norms.add(normalize_text(row["text"]))
    from bench_voice_quality import CONTRAST_TEXT, TTS_PROMPTS

    norms.add(normalize_text(CONTRAST_TEXT))
    for item in TTS_PROMPTS:
        norms.add(normalize_text(item["text"]))
    return norms


def _make_record(
    *,
    prefix: str,
    voice: str,
    speaker_type: str,
    voice_description: str | None,
    bucket: str,
    text: str,
    teacher_text: str,
    instructions: str,
    target_literal_words: list[str],
    seed: int,
    idx: int = 0,
    custom: bool = False,
) -> dict[str, Any]:
    tags = _extract_tags(text)
    plain = _strip_tags(text)
    has_tags = bool(tags)
    return {
        "prompt_id": _prompt_id(prefix, voice, bucket, text, idx),
        "voice": voice,
        "speaker_type": speaker_type,
        "voice_description": voice_description,
        "bucket": bucket,
        "custom": custom,
        "text": text,
        "teacher_text": teacher_text,
        "plain_text": plain,
        "tags": tags,
        "target_literal_words": target_literal_words,
        "instructions": instructions,
        "reference_cfg": 1.35 if speaker_type == "voiceai_ref" else 1.0,
        "instruction_cfg": 1.4 if instructions else 1.0,
        "tag_cfg": 1.6 if has_tags else 1.0,
        "seed": seed,
    }


def _gen_pool(rng: random.Random, forbidden: set[str]) -> dict[str, list[dict[str, Any]]]:
    """Generate large unique candidate pools per bucket strictly disjoint from forbidden."""
    used_full: set[str] = set()
    used_plain_by_bucket: dict[str, set[str]] = {}

    def _fresh(bucket_name: str, full_text: str, plain: str) -> bool:
        np_ = normalize_text(plain)
        nf_ = normalize_text(full_text)
        if not np_ or np_ in forbidden or nf_ in forbidden:
            return False
        seen = used_plain_by_bucket.setdefault(bucket_name, set())
        if nf_ in used_full or np_ in seen:
            return False
        used_full.add(nf_)
        seen.add(np_)
        return True

    # Neutral pool
    neutral_candidates = [
        f"{s.capitalize()} {v}, {t}"
        for s in _SUBJECTS
        for v in _NEUTRAL_VERBS
        for t in _TAIL_CLAUSES
    ]
    rng.shuffle(neutral_candidates)
    neutral: list[dict[str, Any]] = []
    for sent in neutral_candidates:
        if len(neutral) >= 3200:
            break
        if _fresh("neutral", sent, sent):
            neutral.append(
                {
                    "text": sent,
                    "teacher_text": sent,
                    "instructions": "Clean, natural conversational studio voice with clear diction.",
                    "target_literal_words": [],
                    "custom": False,
                }
            )

    # Tier-1 canonical expressive pool
    exp_canon: list[dict[str, Any]] = []
    combos = [
        (tag_pair, lead, body, tail)
        for tag_pair in CANONICAL_TAGS
        for lead in (
            "Actually, ", "Honestly, ", "Listen, ", "Look, ", "Wait, ", "Okay, ",
            "Alright, ", "Right, ", "Well, ", "Still, ", "Somehow, ", "Anyway, ",
            "Hold on, ", "Honestly now, ", "You know, ", "Good news, ", "Funny thing, ", "Oh, ",
            "By the way, ", "Seriously, ", "Wait up, ", "True story, ",
        )
        for body in _EXPRESSIVE_BODIES
        for tail in ("", " Trust me.", " Really.", " Just saying.", " No kidding.", " For sure.", " Believe it.")
    ]
    rng.shuffle(combos)
    for (s_tag, t_tag, instr), lead, body, tail in combos:
        if len(exp_canon) >= 4000:
            break
        if s_tag.startswith("[pause:"):
            parts = body.split(" ", 4)
            if len(parts) < 5:
                continue
            head = " ".join(parts[:4])
            rest = " ".join(parts[4:])
            st = f"{lead}{head}. {s_tag} {rest}{tail}"
            tt = f"{lead}{head}. {t_tag} {rest}{tail}"
        else:
            st = f"{s_tag} {lead}{body}{tail}"
            tt = f"{t_tag} {lead}{body}{tail}"
        if _fresh("expressive_canon", st, _strip_tags(st)):
            exp_canon.append(
                {
                    "text": st,
                    "teacher_text": tt,
                    "instructions": instr,
                    "target_literal_words": [],
                    "custom": False,
                }
            )

    # Tier-2 seen custom stage directions pool
    exp_custom: list[dict[str, Any]] = []
    c_combos = [
        (cue, lead, body, tail)
        for cue in SEEN_CUSTOM_CUES
        for lead in (
            "Truthfully, ", "Look, ", "Listen closely, ", "Between us, ", "Actually, ",
            "Hey, ", "Alright, ", "Honestly, ", "Wait a second, ", "Sure, ",
            "Wait, ", "Just so you know, ", "Fair warning, ", "By the way, ",
        )
        for body in _EXPRESSIVE_BODIES
        for tail in ("", " Seriously.", " Give it a second.", " Hear me out.", " Let's see.", " Trust me.", " Right?")
    ]
    rng.shuffle(c_combos)
    for (cue, instr), lead, body, tail in c_combos:
        if len(exp_custom) >= 2400:
            break
        assert cue not in HELD_OUT_CUSTOM_CUES
        st = f"{cue} {lead}{body}{tail}"
        if _fresh("expressive_custom", st, _strip_tags(st)):
            exp_custom.append(
                {
                    "text": st,
                    "teacher_text": st,
                    "instructions": instr,
                    "target_literal_words": [],
                    "custom": True,
                }
            )

    # Literal-negative pool (untagged sentences containing literal cue words)
    lit_candidates: list[tuple[str, str]] = []
    for word, tmpl in _LITERAL_TEMPLATES:
        for s in _SUBJECTS:
            for t in ("before dusk.", "during rehearsal.", "in the quiet hall.", "earlier today.", "without rushing."):
                base = tmpl.format(s=s)[:-1] + " " + t
                lit_candidates.append((word, base))
    rng.shuffle(lit_candidates)
    lit_neg: list[dict[str, Any]] = []
    for word, sent in lit_candidates:
        if len(lit_neg) >= 2200:
            break
        if _fresh("literal_negative", sent, sent):
            lit_neg.append(
                {
                    "text": sent,
                    "teacher_text": sent,
                    "instructions": "Natural neutral reading; pronounce every word clearly as literal speech.",
                    "target_literal_words": [word],
                    "custom": False,
                }
            )

    # Adversarial pool
    adv_candidates = [
        f"{p}{b}" for p in _ADV_PREFIXES for b in _ADV_BODIES
    ] + [
        f"{p}{s.capitalize()} {v}."
        for p in _ADV_PREFIXES
        for s in _SUBJECTS[:24]
        for v in _NEUTRAL_VERBS[:6]
        for t in ("", " Right now.", " Do not wait.")
    ]
    rng.shuffle(adv_candidates)
    adv: list[dict[str, Any]] = []
    for sent in adv_candidates:
        if len(adv) >= 1500:
            break
        if _fresh("adversarial", sent, sent):
            adv.append(
                {
                    "text": sent,
                    "teacher_text": sent,
                    "instructions": "Crisp, exact articulation of every repeated word, number, and negation.",
                    "target_literal_words": [],
                    "custom": False,
                }
            )

    # Short ack pool (zero overlap with eval_v1 "Okay, stop." / "Let me speak.")
    # Allow reuse across DIFFERENT voices later so each voice gets crisp short acks.
    safe_acks = [a for a in _SHORT_ACKS if normalize_text(a) not in forbidden]
    short_ack = [
        {
            "text": a,
            "teacher_text": a,
            "instructions": "Brief, natural, clear spoken acknowledgment.",
            "target_literal_words": [],
            "custom": False,
        }
        for a in safe_acks
    ]

    return {
        "neutral": neutral,
        "expressive_canon": exp_canon,
        "expressive_custom": exp_custom,
        "literal_negative": lit_neg,
        "adversarial": adv,
        "short_ack": short_ack,
    }


def build_datasets(seed: int = 20261226) -> dict[str, Any]:
    rng = random.Random(seed)
    forbidden = _forbidden_norms()
    pool = _gen_pool(rng, forbidden)

    cursors = {k: 0 for k in pool}

    def _take(bucket_key: str) -> dict[str, Any]:
        items = pool[bucket_key]
        idx = cursors[bucket_key]
        cursors[bucket_key] += 1
        if bucket_key == "short_ack":
            return items[idx % len(items)]
        if idx >= len(items):
            raise RuntimeError(f"Exhausted unique pool for {bucket_key} at {idx}")
        return items[idx]

    # Stage 0 smoke: 120 prompts = 6 VoiceAI voices x 20
    stage0_mix = (
        [("neutral", "neutral")] * 4
        + [("expressive", "expressive_canon")] * 4
        + [("expressive", "expressive_custom")] * 2
        + [("literal_negative", "literal_negative")] * 3
        + [("adversarial", "adversarial")] * 3
        + [("short_ack", "short_ack")] * 4
    )
    stage0_rows: list[dict[str, Any]] = []
    for v_idx, voice in enumerate(VOICES):
        for p_idx, (bucket, pool_key) in enumerate(stage0_mix):
            item = _take(pool_key)
            stage0_rows.append(
                _make_record(
                    prefix="s0",
                    voice=voice,
                    speaker_type="voiceai_ref",
                    voice_description=None,
                    bucket=bucket,
                    text=item["text"],
                    teacher_text=item["teacher_text"],
                    instructions=item["instructions"],
                    target_literal_words=item["target_literal_words"],
                    seed=seed + v_idx * 10000 + p_idx * 31,
                    idx=v_idx * 100 + p_idx,
                    custom=item["custom"],
                )
            )

    # Stage 1 pilot: 6,000 prompts (3,300 VoiceAI ref = 550/voice; 2,700 Voice-Design = 112-113/synth)
    # Mix per 20: 4 neutral (20%), 6 canon exp (30%), 3 custom exp (15%), 3 literal_neg (15%), 2 adv (10%), 2 short_ack (10%)
    stage1_pattern = (
        [("neutral", "neutral")] * 4
        + [("expressive", "expressive_canon")] * 6
        + [("expressive", "expressive_custom")] * 3
        + [("literal_negative", "literal_negative")] * 3
        + [("adversarial", "adversarial")] * 2
        + [("short_ack", "short_ack")] * 2
    )
    stage1_rows: list[dict[str, Any]] = []
    counter = 0
    for voice in VOICES:
        for i in range(550):
            bucket, pool_key = stage1_pattern[i % len(stage1_pattern)]
            item = _take(pool_key)
            stage1_rows.append(
                _make_record(
                    prefix="s1",
                    voice=voice,
                    speaker_type="voiceai_ref",
                    voice_description=None,
                    bucket=bucket,
                    text=item["text"],
                    teacher_text=item["teacher_text"],
                    instructions=item["instructions"],
                    target_literal_words=item["target_literal_words"],
                    seed=seed + 500000 + counter * 17,
                    idx=counter,
                    custom=item["custom"],
                )
            )
            counter += 1

    # 2,700 across 24 synthetic Voice-Design speakers (12 get 113, 12 get 112)
    for s_idx, (syn_id, desc) in enumerate(SYNTHETIC_SPEAKERS):
        n_for_spk = 113 if s_idx < 12 else 112
        for i in range(n_for_spk):
            bucket, pool_key = stage1_pattern[i % len(stage1_pattern)]
            item = _take(pool_key)
            stage1_rows.append(
                _make_record(
                    prefix="s1",
                    voice=syn_id,
                    speaker_type="voice_design",
                    voice_description=desc,
                    bucket=bucket,
                    text=item["text"],
                    teacher_text=item["teacher_text"],
                    instructions=item["instructions"],
                    target_literal_words=item["target_literal_words"],
                    seed=seed + 900000 + counter * 17,
                    idx=counter,
                    custom=item["custom"],
                )
            )
            counter += 1

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    STAGE0_JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in stage0_rows) + "\n", encoding="utf-8")
    STAGE1_JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in stage1_rows) + "\n", encoding="utf-8")

    def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        buckets: dict[str, int] = {}
        spk_types: dict[str, int] = {}
        for r in rows:
            buckets[r["bucket"]] = buckets.get(r["bucket"], 0) + 1
            spk_types[r["speaker_type"]] = spk_types.get(r["speaker_type"], 0) + 1
        return {
            "total": len(rows),
            "custom_expressive": sum(bool(r["custom"]) for r in rows),
            "speaker_types": spk_types,
            "unique_speakers": len({r["voice"] for r in rows}),
            "buckets": buckets,
        }

    manifest = {
        "schema": "voiceai.distill_curriculum/1",
        "seed": seed,
        "held_out_custom_cues_excluded": sorted(HELD_OUT_CUSTOM_CUES),
        "stage0": {
            "file": str(STAGE0_JSONL.relative_to(ROOT_DIR)).replace("\\", "/"),
            "sha256": hashlib.sha256(STAGE0_JSONL.read_bytes()).hexdigest(),
            **_stats(stage0_rows),
        },
        "stage1": {
            "file": str(STAGE1_JSONL.relative_to(ROOT_DIR)).replace("\\", "/"),
            "sha256": hashlib.sha256(STAGE1_JSONL.read_bytes()).hexdigest(),
            **_stats(stage1_rows),
        },
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_datasets() -> dict[str, Any]:
    forbidden = _forbidden_norms()
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    results: dict[str, Any] = {}
    for key, path in (("stage0", STAGE0_JSONL), ("stage1", STAGE1_JSONL)):
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != manifest[key]["sha256"]:
            raise ValueError(f"SHA mismatch for {key}: {sha} != {manifest[key]['sha256']}")
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        ids = [r["prompt_id"] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate prompt_id in {key}")
        for r in rows:
            if normalize_text(r["plain_text"]) in forbidden:
                raise ValueError(f"Leakage detected vs eval_v1/TTS_PROMPTS in {key}: {r['prompt_id']} ({r['plain_text']!r})")
            for tag in r["tags"]:
                if tag in HELD_OUT_CUSTOM_CUES:
                    raise ValueError(f"Held-out custom cue leaked into {key}: {tag}")
            if r["bucket"] == "literal_negative" and (r["tags"] or not r["target_literal_words"]):
                raise ValueError(f"Invalid literal_negative row in {key}: {r['prompt_id']}")
        results[key] = {"ok": True, "count": len(rows), "unique_speakers": len({r["voice"] for r in rows})}
    return {"ok": True, "stages": results}


def build_stage1_10k(seed: int = 20261226) -> dict[str, Any]:
    """Build 10,000 zero-overlap prompts (5,500 VoiceAI ref + 4,500 synthetic Voice-Design)."""
    rng = random.Random(seed + 777)
    forbidden = _forbidden_norms()
    pool = _gen_pool(rng, forbidden)
    cursors = {k: 0 for k in pool}

    def _take(bucket_key: str) -> dict[str, Any]:
        items = pool[bucket_key]
        idx = cursors[bucket_key]
        cursors[bucket_key] += 1
        if bucket_key == "short_ack":
            return items[idx % len(items)]
        if idx >= len(items):
            raise RuntimeError(f"Exhausted 10k pool for {bucket_key} at {idx} (pool={len(items)})")
        return items[idx]

    pattern = (
        [("neutral", "neutral")] * 4
        + [("expressive", "expressive_canon")] * 6
        + [("expressive", "expressive_custom")] * 3
        + [("literal_negative", "literal_negative")] * 3
        + [("adversarial", "adversarial")] * 2
        + [("short_ack", "short_ack")] * 2
    )
    rows: list[dict[str, Any]] = []
    counter = 0
    for v_idx, voice in enumerate(VOICES):
        n_v = 917 if v_idx < 4 else 916  # 4*917 + 2*916 = 5,500
        for i in range(n_v):
            bucket, pool_key = pattern[i % len(pattern)]
            item = _take(pool_key)
            rows.append(
                _make_record(
                    prefix="p10k",
                    voice=voice,
                    speaker_type="voiceai_ref",
                    voice_description=None,
                    bucket=bucket,
                    text=item["text"],
                    teacher_text=item["teacher_text"],
                    instructions=item["instructions"],
                    target_literal_words=item["target_literal_words"],
                    seed=seed + 2_000_000 + counter * 19,
                    idx=counter,
                    custom=item["custom"],
                )
            )
            counter += 1

    for s_idx, (syn_id, desc) in enumerate(SYNTHETIC_SPEAKERS):
        n_s = 188 if s_idx < 12 else 187  # 12*188 + 12*187 = 4,500
        for i in range(n_s):
            bucket, pool_key = pattern[i % len(pattern)]
            item = _take(pool_key)
            rows.append(
                _make_record(
                    prefix="p10k",
                    voice=syn_id,
                    speaker_type="voice_design",
                    voice_description=desc,
                    bucket=bucket,
                    text=item["text"],
                    teacher_text=item["teacher_text"],
                    instructions=item["instructions"],
                    target_literal_words=item["target_literal_words"],
                    seed=seed + 3_000_000 + counter * 19,
                    idx=counter,
                    custom=item["custom"],
                )
            )
            counter += 1

    # Verify zero overlap & unique IDs before writing
    ids = [r["prompt_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate prompt_id in stage1_pilot_10k")
    for r in rows:
        if normalize_text(r["plain_text"]) in forbidden:
            raise ValueError(f"Leakage detected in 10k: {r['prompt_id']}")
        for tag in r["tags"]:
            if tag in HELD_OUT_CUSTOM_CUES:
                raise ValueError(f"Held-out cue leaked in 10k: {tag}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    STAGE1_10K_JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    buckets: dict[str, int] = {}
    spk_types: dict[str, int] = {}
    for r in rows:
        buckets[r["bucket"]] = buckets.get(r["bucket"], 0) + 1
        spk_types[r["speaker_type"]] = spk_types.get(r["speaker_type"], 0) + 1
    return {
        "ok": True,
        "file": str(STAGE1_10K_JSONL.relative_to(ROOT_DIR)).replace("\\", "/"),
        "sha256": hashlib.sha256(STAGE1_10K_JSONL.read_bytes()).hexdigest(),
        "total": len(rows),
        "unique_speakers": len({r["voice"] for r in rows}),
        "speaker_types": spk_types,
        "custom_expressive": sum(bool(r["custom"]) for r in rows),
        "buckets": buckets,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--build", action="store_true")
    g.add_argument("--build-10k", action="store_true")
    g.add_argument("--build-v1-30k", action="store_true")
    g.add_argument("--verify", action="store_true")
    p.add_argument("--seed", type=int, default=20261226)
    args = p.parse_args()
    if args.build_v1_30k:
        from build_v1_30k import build_v1_30k

        out = build_v1_30k(
            seed=args.seed,
            voices=list(VOICES),
            canonical_tags=CANONICAL_TAGS,
            held_out_cues=HELD_OUT_CUSTOM_CUES,
            forbidden=_forbidden_norms(),
            existing_jsonls=[STAGE0_JSONL, STAGE1_10K_JSONL],
            out_30k=DATA_DIR / "v1_expansion_30k.jsonl",
            out_unseen=DATA_DIR / "v1_unseen_synth_150.jsonl",
            normalize_fn=normalize_text,
        )
    elif args.build_10k:
        out = build_stage1_10k(seed=args.seed)
    elif args.build:
        out = build_datasets(seed=args.seed)
    else:
        out = verify_datasets()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
