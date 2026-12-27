"""V1.5 extra 3,750-prompt builder: 150 brand-new Voice-Design speakers, whisper/ITN/short_ack boost.

Generates:
  - 150 completely disjoint synthetic speakers (`v15_syn_f_00..74`, `v15_syn_m_00..74`)
  - 25 prompts per speaker = 3,750 prompts (0% VoiceAI refs!)
  - Bucket mix:
      * 35% expressive (1,312): ~600 [whisper] (~45%), rest [sigh]/[laugh]/[chuckle]/[gasp]/custom
      * 25% short_ack  (938):   1-4 word crisp acks, comma-split imperatives, expressive short acks
      * 20% adversarial (750):  hard raw-LLM ITN (currency, times, ISO/written dates, SI units,
                                SKUs, tickets, percentages, URLs, emails, phones, acronyms)
      * 10% neutral    (375):   conversational studio sentences & questions
      * 10% literal_negative (375): untagged breath/sigh/laugh/chuckle/gasp/whisper/pause/sob/groan/yawn

Strictly verifies 0 text overlap against:
  - `benchmarks/data/eval_v1.jsonl`
  - `ITN_STRESS_PROMPTS` and `LONG_FORM_PROMPTS` (from `benchmarks/score_v1_suite.py`)
  - `HELD_OUT_CUSTOM_CUES` (from `distill/build_prompts.py`)
  - existing `v1_expansion_30k.jsonl` and `v1_unseen_synth_150.jsonl` speaker IDs/descriptions

Saves: `distill/data/v15_extra_3750.jsonl`

Usage:
    uv run python distill/build_v15_extra.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import random
import re
import sys
from typing import Any

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "distill"))
sys.path.insert(0, str(ROOT_DIR / "benchmarks"))

from build_prompts import HELD_OUT_CUSTOM_CUES  # noqa: E402
from build_v1_30k import (  # noqa: E402
    V1_CUSTOM_CUES,
    _V1_LITERAL_TMPLS,
    _V1_SHORT_ACK_EXPRESSIVE,
    _V1_SHORT_ACK_PLAIN,
)

_TAG_RE = re.compile(r"\[[^\]]+\]")
_WS_RE = re.compile(r"\s+")

_ACCENTS_V15 = [
    "Pacific Northwest American", "Texas American", "New England American", "Appalachian American",
    "London British", "Yorkshire British", "Edinburgh Scottish", "Dublin Irish", "Cardiff Welsh",
    "Melbourne Australian", "Auckland New Zealand", "Vancouver Canadian", "Mumbai Indian English",
    "Cape Town South African", "Singaporean English", "Caribbean English", "Mid-Atlantic American",
    "Upper Midwest American", "Coastal Southern American",
]
_AGES_F_V15 = [
    "in her early twenties", "in her mid twenties", "in her late twenties",
    "in her early thirties", "in her late thirties", "in her mid forties",
    "in her early fifties", "in her late fifties", "in her mid sixties",
]
_AGES_M_V15 = [
    "in his early twenties", "in his mid twenties", "in his late twenties",
    "in his early thirties", "in his late thirties", "in his mid forties",
    "in his early fifties", "in his late fifties", "in his mid sixties",
]
_TIMBRES_F_V15 = [
    "crystalline mezzo timbre with nimble conversational flow",
    "earthy contralto warmth and relaxed thoughtful cadence",
    "buoyant soprano clarity with natural smiling phrasing",
    "velvety close-mic alto voice suited for late-night narration",
    "crisp broadcast-ready diction with understated humor",
    "calm, gentle educator voice with unhurried articulation",
    "bright, grounded everyday tone with clean consonant endings",
]
_TIMBRES_M_V15 = [
    "warm lyric baritone with smooth unhurried pacing",
    "textured bass voice with calm documentary authority",
    "light, expressive tenor with candid everyday rhythm",
    "intimate low-key radio host warmth and steady poise",
    "crisp technical presenter clarity with clean breath control",
    "friendly, plainspoken midrange tone with natural pauses",
    "deep, reassuring conversational cadence with soft resonance",
]

_WHISPER_OPENERS = [
    "Keep your voice down,", "Don't look directly over there,", "Listen carefully for a second,",
    "Between just the two of us,", "Stay right beside the doorway,", "Before anybody turns around,",
    "Slide that folder under the desk,", "Wait until the elevator closes,", "Do not tap the microphone,",
    "Hold your breath for a moment,", "I just heard footsteps upstairs,", "Turn the desk lamp down low,",
    "Speak slowly and stay close,", "Check if the hallway looks clear,", "Nobody else knows this part yet,",
    "Leave the keys inside the drawer,", "We only have one quiet minute,", "Watch the indicator light blink,",
    "Save that note for tomorrow morning,", "Step back away from the window,", "I spotted the missing binder,",
    "Keep the notebook shut for now,", "Don't wake the folks downstairs,", "Look right behind the tall cabinet,",
    "Pass me the flashlight quietly,", "The recording is already rolling,", "That side gate is still unlocked,",
    "Count softly to five before moving,", "Wait for the hallway fan to kick on,", "Tell me what you actually saw,",
]
_WHISPER_TAILS = [
    "because the wall between these rooms is paper thin.",
    "we really shouldn't draw attention right now.",
    "I think the night guard just walked past the corner.",
    "it's safer if we sort this out after everyone leaves.",
    "and please don't repeat that outside this studio.",
    "the baby finally drifted off ten minutes ago.",
    "or they'll hear every single word from the kitchen.",
    "I'll explain the whole story once we're downstairs.",
    "just nod once if you understand the signal.",
    "the door latch clicks pretty loudly if you rush it.",
    "we only get one clean chance to grab the ledger.",
    "so move lightly across the loose floorboard.",
    "I swear that owl is still sitting on the rail.",
    "and mute your phone before it vibrates again.",
    "every tiny sound echoes straight down that corridor.",
    "I left the spare pass tucked inside the blue envelope.",
    "you can barely tell whether the lock engaged properly.",
    "nobody noticed we stayed behind after the briefing.",
    "let's wait until the rain covers the gate noise.",
    "keep the answer super brief so nobody hears us.",
]

_OTHER_CANON_TAGS = [
    ("[sigh]", "[Sigh]", "Deliver with a natural audible sigh before speaking."),
    ("[laugh]", "[Laughter]", "Deliver with warm natural laughter coloring the line."),
    ("[chuckle]", "[chuckle]", "Include a light warm chuckle with clear articulation."),
    ("[gasp]", "[gasp]", "Open with a brief realistic gasp of surprise."),
]
_EXP_SENTENCES = [
    "I completely forgot we scheduled that inspection for early Monday.",
    "Somehow the spare charger was sitting in my jacket pocket the entire time.",
    "That tiny gasket really did stop the whole basement leak in five minutes.",
    "You mean the printer actually worked on the very first click today?",
    "Let's grab a quick breath before we walk back into that crowded hall.",
    "Every single cable finally reaches the rack without straining the plug.",
    "Honestly, I thought that old suitcase zipper had given up for good.",
    "There is no way both buses showed up at the exact same corner.",
    "I spent an hour searching for the wrench while holding it in my left hand.",
    "Wait, the whole roof truss cleared the doorway with half an inch to spare?",
    "We got back under the awning literally two seconds before the downpour hit.",
    "That bakery ran out of cinnamon rolls before eight thirty again.",
    "Seeing all the lights flip green down the avenue felt unreal.",
    "My boots are still soaked from crossing that muddy trail marker.",
    "You should have seen the cat sprint out when the toaster popped up.",
    "Turns out the silent switch on the side edge was flipped the whole call.",
    "That breeze off the harbor feels incredible after sitting indoors all day.",
    "Please tell me we saved a backup copy before wiping the staging folder.",
    "I can barely keep a straight face looking at that tiny paper hat.",
    "Everything finally settled down once the afternoon freight train cleared.",
    "He fixed the wobbly tripod leg using nothing but a rubber washer.",
    "That new coffee grinder wakes up the entire apartment at dawn.",
    "I checked the wrong calendar tab and showed up an entire day early.",
    "The map promised a gentle stroll and delivered three steep switchbacks.",
    "We made it through the full checklist with ten whole minutes left.",
    "Someone tucked fresh mint leaves right next to the kettle on the tray.",
    "The porch hinge stopped squeaking the moment I dropped a dab of oil on it.",
    "Nobody expected the little battery fan to outlast the full picnic.",
    "That old pocket watch still keeps better time than my wall clock.",
    "I laughed so hard I nearly dropped the stack of clean linen napkins.",
]

_NEUTRAL_V15 = [
    "The courtyard fountain shuts off automatically every evening at ten.",
    "Please stack the extra folding chairs against the brick pillar by the exit.",
    "Our local ferry runs every half hour on clear Saturday mornings.",
    "The spare tripod plate is clipped inside the front mesh pouch.",
    "That linen curtain diffuses the midday glare without darkening the room.",
    "Check whether the thermometer probe sits level inside the cooling tray.",
    "We printed two spare agenda sheets in case anyone joins late.",
    "The hardware store around the corner carries brass washers in every size.",
    "Store the dry herbs away from the stove so they keep their aroma.",
    "Her handwritten notes were surprisingly easy to read during the recap.",
    "Park near the east curb if you want shade during the afternoon.",
    "The revised floor plan moves the coat closet closer to the front hall.",
    "A thin coat of beeswax keeps the cedar cutting board from drying out.",
    "Let the broth cool slightly before pouring it into glass storage jars.",
    "That bridge inspection wraps up once traffic clears past noon.",
    "Keep the ethernet cord labeled on both ends before routing it behind the desk.",
    "The rooftop weather vane spins freely again after clearing the twigs.",
    "Tuesday's delivery window moved forward by roughly forty minutes.",
    "We rotated the pantry tins so the older cans stay near the front edge.",
    "Make sure the side window latch drops cleanly into the metal strike.",
]
_NEUTRAL_MODS = [
    "when you have a quiet minute",
    "before the afternoon crew arrives",
    "just so everything stays organized",
    "and we can double-check it later",
    "since the forecast looks dry tomorrow",
    "without rearranging the lower shelf",
    "once the morning meeting wraps up",
    "so nobody has to hunt for it",
    "right after locking the back gate",
    "if the hallway light is still on",
    "before dropping the keys in the tray",
    "and leave a brief note on the board",
    "while the room stays nice and calm",
    "before we pack up the travel case",
    "so the evening shift sees it first",
    "after confirming the door sits flush",
    "once the kettle finishes heating",
    "and check the zipper closes cleanly",
    "while the tape label is still fresh",
    "if you pass by the supply cabinet",
]

_ITN_CURR = ["$42.80", "$189.50", "$1,475.25", "$3,290.00", "$64.15", "$912.40", "£58.90", "£340.75", "£2,115.60", "€74.30", "€460.85", "€1,090.10"]
_ITN_TIMES = ["05:30 AM", "07:15 AM", "08:40 AM", "10:25 AM", "11:55 AM", "14:10", "16:35", "18:50", "21:05", "22:45", "1:15 PM", "4:30 PM"]
_ITN_DATES = ["2025-11-09", "2026-03-14", "2026-07-22", "2026-10-31", "2027-02-08", "2027-06-19", "2028-01-25", "Apr 12, 2027", "Oct 3, 2026", "Dec 18, 2027"]
_ITN_UNITS = ["16.0 kHz", "48.0 kHz", "96.0 kHz", "3.2 GHz", "5.1 GHz", "12.4 dB", "-18.0 dBFS", "33.5 ms", "120.5 W", "19.5 V DC", "4.2 A", "68.4 km/h", "14.2 kg", "512 MiB", "2,048 MiB", "0.35x RTF", "19.8 °C", "62% humidity", "99.4% uptime", "0.85 mm"]
_ITN_SKUS = ["SKU-104A", "SKU-772C", "SKU-819M", "SKU-530K", "SKU-208F", "REQ-4410", "ORD-9921", "INV-6134", "Ticket #3108", "Ticket #7529", "Ticket #8841", "Build v2.4.7", "v1.12.3", "Node B-14", "Rack 07U", "Bay 19E", "P0 to P1", "P2 to P3", "TLS 1.2", "HTTP/3", "IPv6", "SQL", "JSON", "CUDA 12.4", "FP16", "Q8_0"]
_ITN_PHONES = ["555-0102", "555-0134", "555-0156", "555-0169", "555-0181", "555-0197", "415-555-0118", "212-555-0143"]
_ITN_URLS = [
    "https://docs.example.org/v2/setup",
    "https://status.example.net/alerts",
    "https://api.example.com/health",
    "billing@example.org",
    "support@example.net",
    "alerts@example.com",
]
_ITN_PCT = ["4.5%", "12.8%", "27.3%", "49.0%", "63.7%", "81.2%", "94.6%", "99.8%"]
_ITN_ACRONYMS = ["API", "CLI", "CPU", "GPU", "VRAM", "SSD", "DNS", "SSH", "REST", "GRPC", "PCM", "FLAC", "WAV", "TTS", "ASR", "LUFS"]


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", re.sub(r"[^a-z0-9'\s]", " ", _TAG_RE.sub(" ", text).lower())).strip()


def _strip_tags(text: str) -> str:
    return _WS_RE.sub(" ", _TAG_RE.sub(" ", text)).strip()


def _extract_tags(text: str) -> list[str]:
    return _TAG_RE.findall(text)


def _prompt_id(prefix: str, voice: str, bucket: str, text: str, idx: int) -> str:
    h = hashlib.sha1(f"{prefix}|{voice}|{bucket}|{idx}|{text}".encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{idx:04d}_{h}"


def _make_v15_speakers(existing_descs: set[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    # 75 female + 75 male = 150 brand-new speakers
    used = set(existing_descs)
    for g, n, accs, ages, tims, noun in (
        ("f", 75, _ACCENTS_V15, _AGES_F_V15, _TIMBRES_F_V15, "woman"),
        ("m", 75, _ACCENTS_V15, _AGES_M_V15, _TIMBRES_M_V15, "man"),
    ):
        for i in range(n):
            shift = 0
            while True:
                acc = accs[(i * 5 + shift + (3 if g == "m" else 0)) % len(accs)]
                age = ages[(i * 4 + shift * 2 + (1 if g == "m" else 0)) % len(ages)]
                tim = tims[(i * 3 + shift + (2 if g == "m" else 0)) % len(tims)]
                desc = f"{acc} {noun} {age} with a {tim}."
                if desc not in used:
                    used.add(desc)
                    out.append((f"v15_syn_{g}_{i:02d}", desc))
                    break
                shift += 1
    assert len(out) == 150
    return out


def _load_bans() -> tuple[set[str], set[str], set[str], set[str]]:
    ban_texts: set[str] = set()
    ban_spks: set[str] = set()
    ban_descs: set[str] = set()
    held_cues = set(HELD_OUT_CUSTOM_CUES)

    eval_p = ROOT_DIR / "benchmarks" / "data" / "eval_v1.jsonl"
    if eval_p.is_file():
        for line in eval_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                ban_texts.add(_norm(r["plain_text"]))
                ban_texts.add(_norm(r["text"]))

    from score_v1_suite import ITN_STRESS_PROMPTS, LONG_FORM_PROMPTS
    for p in list(ITN_STRESS_PROMPTS) + list(LONG_FORM_PROMPTS):
        ban_texts.add(_norm(p.get("plain_text") or p["text"]))
        ban_texts.add(_norm(p["text"]))

    for fn in ("v1_expansion_30k.jsonl", "v1_unseen_synth_150.jsonl"):
        fp = ROOT_DIR / "distill" / "data" / fn
        if fp.is_file():
            for line in fp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                ban_spks.add(r["voice"])
                if r.get("voice_description"):
                    ban_descs.add(r["voice_description"])
                if fn == "v1_unseen_synth_150.jsonl":
                    ban_texts.add(_norm(r["plain_text"]))
    return ban_texts, ban_spks, ban_descs, held_cues


def build(seed: int = 20261227) -> dict[str, Any]:
    rng = random.Random(seed)
    ban_texts, ban_spks, ban_descs, held_cues = _load_bans()
    speakers = _make_v15_speakers(ban_descs)
    for sid, _ in speakers:
        if sid in ban_spks:
            raise ValueError(f"Speaker ID collision: {sid}")

    used_plain: set[str] = set()

    def _fresh(full_text: str, plain: str, allow_dup: bool = False) -> bool:
        nf = _norm(full_text)
        np_ = _norm(plain)
        if not np_ or nf in ban_texts or np_ in ban_texts:
            return False
        if not allow_dup and np_ in used_plain:
            return False
        used_plain.add(np_)
        return True

    # Target totals across 150 speakers x 25 = 3,750:
    # expressive = 1312 (600 whisper, 412 other canon, 300 custom)
    # short_ack = 938
    # adversarial = 750
    # neutral = 375
    # literal_negative = 375
    assert 1312 + 938 + 750 + 375 + 375 == 3750

    # 1. Whisper pool (need 600 unique)
    whisper_cands = [
        f"[whisper] {op} {tl}" for op in _WHISPER_OPENERS for tl in _WHISPER_TAILS
    ] + [
        f"[whisper] {sent}" for sent in _EXP_SENTENCES
    ]
    rng.shuffle(whisper_cands)
    whisper_pool: list[dict[str, Any]] = []
    for txt in whisper_cands:
        if len(whisper_pool) >= 600:
            break
        pl = _strip_tags(txt)
        if _fresh(txt, pl):
            t_txt = txt.replace("[whisper]", "[Whispering]")
            whisper_pool.append({
                "text": txt,
                "teacher_text": t_txt,
                "instructions": "Speak in a very soft, clear, genuine unvoiced whisper close to the microphone.",
                "target_literal_words": [],
                "custom": False,
                "bucket": "expressive",
            })

    # 2. Other canonical expressive (need 412 with unique plain text)
    _o_open = [
        "I just realized", "Wait a second,", "Oh honestly,", "Believe it or not,",
        "You know what,", "I hate to admit it,", "To be completely fair,", "Right before noon,",
        "Every single morning,", "Out of pure luck,", "As soon as we landed,", "Funny enough,",
        "I could swear", "Right after dinner,", "Long story short,", "Well that explains it,",
        "No kidding,", "Before I forget,", "Honestly speaking,", "Just between us,",
    ]
    _o_mid = [
        "the spare microphone stand", "our delivery driver", "the basement dehumidifier",
        "that blue coffee thermos", "the morning weather alert", "my brother's bicycle pump",
        "the rooftop skylight latch", "that old wooden clipboard", "the kitchen timer buzzer",
        "our neighborhood postman", "the upstairs hallway lamp", "the corner bakery oven",
        "that silver travel kettle", "the garden hose nozzle", "the studio monitor switch",
    ]
    _o_end = [
        "turned up right beside the coat rack.",
        "worked seamlessly on the very first attempt.",
        "beat the entire afternoon thunderstorm home.",
        "sounded crystal clear during the playback check.",
        "saved us at least forty minutes of guesswork.",
        "started humming right as everyone sat down.",
        "missed the early ferry by thirty seconds.",
        "made the whole crew grin right away.",
        "settled down nicely once the door clicked shut.",
        "stayed completely dry under the back awning.",
    ]
    other_exp_cands: list[tuple[str, str, str]] = []
    for s_tag, t_tag, instr in _OTHER_CANON_TAGS:
        for op in _o_open:
            for mid in _o_mid:
                for end in _o_end[:4]:
                    s = f"{op} {mid} {end}"
                    other_exp_cands.append((f"{s_tag} {s}", f"{t_tag} {s}", instr))
    rng.shuffle(other_exp_cands)
    other_exp_pool: list[dict[str, Any]] = []
    for txt, t_txt, instr in other_exp_cands:
        if len(other_exp_pool) >= 412:
            break
        if _fresh(txt, _strip_tags(txt)):
            other_exp_pool.append({
                "text": txt, "teacher_text": t_txt, "instructions": instr,
                "target_literal_words": [], "custom": False, "bucket": "expressive",
            })

    # 3. Custom expressive (need 300 with unique plain text, strictly disjoint from HELD_OUT_CUSTOM_CUES)
    _c_open = [
        "Take a quick look at", "Nobody warned us about", "Wait until you hear about",
        "I finally sorted out", "Somehow we pulled off", "Please tell me you caught",
        "We almost walked past", "I still remember seeing", "Let's walk carefully through",
        "You should definitely inspect", "We quietly fixed", "I barely managed to reach",
    ]
    _c_obj = [
        "the north hallway sensor", "that revised rehearsal script", "the harbor shuttle timetable",
        "our weekend cabin checklist", "the upstairs storage closet", "that tiny soldering bridge",
        "the afternoon lighting setup", "the handwritten recipe card", "the backup power relay",
        "that dusty vinyl sleeve", "the spare garden trowel", "the quiet reading alcove",
        "the morning dispatch board", "that loose brass handle", "the coastal trail marker",
    ]
    _c_tail = [
        "before the evening shift arrived.",
        "while the wind rattled the glass.",
        "just minutes before the curtains lifted.",
        "without waking anyone upstairs.",
        "right as the rain began tapping outside.",
        "once the conference room finally cleared.",
        "after spending half the morning searching.",
        "so everything feels calm again tonight.",
    ]
    safe_cues = [(c, ins) for c, ins in V1_CUSTOM_CUES if c not in held_cues]
    custom_cands = []
    for op in _c_open:
        for obj in _c_obj:
            for tl in _c_tail:
                c_tag, c_ins = rng.choice(safe_cues)
                custom_cands.append((f"{c_tag} {op} {obj} {tl}", c_ins))
    rng.shuffle(custom_cands)
    custom_pool: list[dict[str, Any]] = []
    for txt, instr in custom_cands:
        if len(custom_pool) >= 300:
            break
        if _fresh(txt, _strip_tags(txt)):
            custom_pool.append({
                "text": txt, "teacher_text": txt, "instructions": instr,
                "target_literal_words": [], "custom": True, "bucket": "expressive",
            })

    # 4. Short ack pool (need 938, cycles over ~260+ unique safe acks across 150 distinct speakers)
    sa_base: list[dict[str, Any]] = []
    for a in _V1_SHORT_ACK_PLAIN:
        if _norm(a) not in ban_texts:
            sa_base.append({
                "text": a, "teacher_text": a,
                "instructions": "Brief, crisp, decisive acknowledgment ending cleanly with no trailing speech.",
                "target_literal_words": [], "custom": False, "bucket": "short_ack",
            })
    for st, tt, instr in _V1_SHORT_ACK_EXPRESSIVE:
        if _norm(_strip_tags(st)) not in ban_texts:
            sa_base.append({
                "text": st, "teacher_text": tt,
                "instructions": instr + " End cleanly immediately after the final word.",
                "target_literal_words": [], "custom": False, "bucket": "short_ack",
            })
    rng.shuffle(sa_base)
    short_pool = [sa_base[i % len(sa_base)] for i in range(938)]

    # 5. Adversarial raw-LLM ITN pool (need 750 unique)
    itn_tmpls = [
        lambda: f"Total invoice balance is {rng.choice(_ITN_CURR)}, scheduled for {rng.choice(_ITN_DATES)}.",
        lambda: f"Please process payment of {rng.choice(_ITN_CURR)} before {rng.choice(_ITN_TIMES)}.",
        lambda: f"Deploy {rng.choice(_ITN_SKUS)} at {rng.choice(_ITN_TIMES)} with target {rng.choice(_ITN_UNITS)}.",
        lambda: f"Alert on {rng.choice(_ITN_ACRONYMS)} metric: dropped {rng.choice(_ITN_PCT)} after {rng.choice(_ITN_SKUS)}.",
        lambda: f"Dial {rng.choice(_ITN_PHONES)} after {rng.choice(_ITN_TIMES)} regarding {rng.choice(_ITN_SKUS)}.",
        lambda: f"Send the {rng.choice(_ITN_ACRONYMS)} log from {rng.choice(_ITN_DATES)} to {rng.choice(_ITN_URLS)}.",
        lambda: f"Reference {rng.choice(_ITN_URL_SHORT)} for {rng.choice(_ITN_ACRONYMS)} specs at {rng.choice(_ITN_UNITS)}.",
        lambda: f"Measured {rng.choice(_ITN_UNITS)} peak during {rng.choice(_ITN_SKUS)} run, variance {rng.choice(_ITN_PCT)}.",
        lambda: f"Hold {rng.choice(_ITN_SKUS)} until {rng.choice(_ITN_DATE_SHORT)}; budget cap stays {rng.choice(_ITN_CURR)}.",
    ]
    _ITN_URL_SHORT = _ITN_URLS
    _ITN_DATE_SHORT = _ITN_DATES
    adv_pool: list[dict[str, Any]] = []
    attempts = 0
    while len(adv_pool) < 750 and attempts < 20000:
        attempts += 1
        sent = rng.choice(itn_tmpls)()
        if _fresh(sent, sent):
            adv_pool.append({
                "text": sent, "teacher_text": sent,
                "instructions": "Articulate every currency, number, date, time, unit, code, and acronym cleanly.",
                "target_literal_words": [], "custom": False, "bucket": "adversarial",
            })

    # 6. Neutral pool (need 375 unique)
    neu_cands = [f"{s[:-1]} {m}." for s in _NEUTRAL_V15 for m in _NEUTRAL_MODS]
    rng.shuffle(neu_cands)
    neu_pool: list[dict[str, Any]] = []
    for sent in neu_cands:
        if len(neu_pool) >= 375:
            break
        if _fresh(sent, sent):
            neu_pool.append({
                "text": sent, "teacher_text": sent,
                "instructions": "Clean, natural conversational studio voice with clear diction.",
                "target_literal_words": [], "custom": False, "bucket": "neutral",
            })

    # 7. Literal-negative pool (need 375 unique)
    _lit_subjs = [
        "the studio door", "the cedar bench", "the kitchen window", "the upstairs hall",
        "that wooden gate", "the gravel path", "the corner table", "the open porch",
        "the storage room", "the glass lobby", "the warm patio", "the front stairwell",
        "the old archway", "the dark hallway", "the bright balcony", "the garden shed",
    ]
    lit_cands = [
        (word, tmpl.format(s=s)) for word, tmpl in _V1_LITERAL_TMPLS for s in _lit_subjs
    ]
    rng.shuffle(lit_cands)
    lit_pool: list[dict[str, Any]] = []
    for word, sent in lit_cands:
        if len(lit_pool) >= 375:
            break
        if _fresh(sent, sent):
            lit_pool.append({
                "text": sent, "teacher_text": sent,
                "instructions": "Natural neutral reading; pronounce every word clearly as literal speech.",
                "target_literal_words": [word], "custom": False, "bucket": "literal_negative",
            })

    assert len(whisper_pool) == 600, len(whisper_pool)
    assert len(other_exp_pool) == 412, len(other_exp_pool)
    assert len(custom_pool) == 300, len(custom_pool)
    assert len(short_pool) == 938, len(short_pool)
    assert len(adv_pool) == 750, len(adv_pool)
    assert len(neu_pool) == 375, len(neu_pool)
    assert len(lit_pool) == 375, len(lit_pool)

    all_items = whisper_pool + other_exp_pool + custom_pool + short_pool + adv_pool + neu_pool + lit_pool
    rng.shuffle(all_items)

    spk_schedule: list[tuple[str, str]] = []
    for sid, desc in speakers:
        spk_schedule.extend([(sid, desc)] * 25)
    assert len(spk_schedule) == len(all_items) == 3750

    rows: list[dict[str, Any]] = []
    for i, ((sid, desc), item) in enumerate(zip(spk_schedule, all_items)):
        tags = _extract_tags(item["text"])
        for tag in tags:
            if tag in held_cues:
                raise ValueError(f"Held-out custom cue leaked: {tag}")
        rows.append({
            "prompt_id": _prompt_id("v15", sid, item["bucket"], item["text"], i),
            "voice": sid,
            "speaker_type": "voice_design",
            "voice_description": desc,
            "bucket": item["bucket"],
            "custom": item["custom"],
            "text": item["text"],
            "teacher_text": item["teacher_text"],
            "plain_text": _strip_tags(item["text"]),
            "tags": tags,
            "target_literal_words": item["target_literal_words"],
            "instructions": item["instructions"],
            "reference_cfg": 1.0,
            "instruction_cfg": 1.5 if "[whisper]" in tags else 1.4,
            "tag_cfg": 1.8 if "[whisper]" in tags else (1.6 if tags else 1.0),
            "seed": seed + 1_000_000 + i * 31,
        })

    # Final leak check
    pids = [r["prompt_id"] for r in rows]
    assert len(pids) == len(set(pids)), "Duplicate prompt_id"
    for r in rows:
        if _norm(r["plain_text"]) in ban_texts or _norm(r["text"]) in ban_texts:
            raise ValueError(f"Leak detected: {r['prompt_id']}")
        if r["bucket"] == "literal_negative" and (r["tags"] or not r["target_literal_words"]):
            raise ValueError(f"Invalid literal_negative: {r['prompt_id']}")

    out_path = ROOT_DIR / "distill" / "data" / "v15_extra_3750.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    buckets: dict[str, int] = {}
    for r in rows:
        buckets[r["bucket"]] = buckets.get(r["bucket"], 0) + 1
    whisper_cnt = sum("[whisper]" in r["tags"] for r in rows)
    summary = {
        "ok": True,
        "file": str(out_path),
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        "total": len(rows),
        "unique_speakers": len({r["voice"] for r in rows}),
        "buckets": buckets,
        "whisper_count": whisper_cnt,
        "custom_expressive": sum(bool(r["custom"]) for r in rows),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    build()
