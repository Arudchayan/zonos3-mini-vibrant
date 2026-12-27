"""V1 30,000-prompt expansion + 150-prompt unseen-speaker test builder (zero leakage).

Designed from the Post-Stage-1 Breakthrough Council:
- 6 VoiceAI refs (30% = 9,000 = 1,500/voice) + 120 diverse synthetic speakers (70% = 21,000 = 175/speaker)
- 10 strictly held-out unseen synthetic speakers x 15 prompts = 150 (never in training)
- 22% short_ack (260+ unique 1-4 word, comma-split imperative, and expressive acks — fixes Stage 1 EOA babble!)
- 38% expressive (canonical+compound, 64 custom [...] directions, multi-clause mood-shift arcs)
- 15% neutral (varied 4-25 words, questions, contractions)
- 13% adversarial (100% hard parametric codes/units/dates/times/negations/repeats — zero filler!)
- 12% literal_negative (untagged sentences with breath/sigh/laugh/chuckle/gasp/whisper/pause/sob/groan/yawn)
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import random
import re
from typing import Any

_TAG_RE = re.compile(r"\[[^\]]+\]")
_WS_RE = re.compile(r"\s+")

_ACCENTS = [
    "General American", "Southern American", "Midwest American", "East Coast American",
    "British RP", "Northern British", "Scottish", "Irish", "Welsh",
    "Australian", "New Zealand", "Canadian", "Indian English", "South African",
]
_AGES_F = ["in her early twenties", "in her late twenties", "in her thirties", "in her forties", "in her fifties", "in her early sixties"]
_AGES_M = ["in his early twenties", "in his late twenties", "in his thirties", "in his forties", "in his fifties", "in his early sixties"]
_TIMBRES_F = [
    "warm alto timbre and natural conversational pacing",
    "crisp, articulate studio diction and steady rhythm",
    "soft, slightly breathy close-mic presence",
    "bright, upbeat delivery with clear phrasing",
    "rich, resonant documentary narrator voice",
    "relaxed, candid everyday cadence with dry humor",
]
_TIMBRES_M = [
    "smooth baritone and relaxed conversational pace",
    "crisp, measured studio clarity and warm low end",
    "slightly gravelly bass-baritone with steady poise",
    "energetic, candid tenor with quick natural timing",
    "soft-spoken late-night radio warmth and intimate presence",
    "grounded, plainspoken narrator voice with clean pauses",
]

# 64 unique compositional custom acting directions (strictly disjoint from all 12 HELD_OUT_CUSTOM_CUES).
V1_CUSTOM_CUES: list[tuple[str, str]] = [
    ("[weary, quiet sigh]", "Softly tired and resigned with clear words."),
    ("[warm, playful chuckle]", "Light playful warmth and a smiling tone."),
    ("[hushed and conspiratorial]", "Close, lowered voice sharing a secret."),
    ("[fast, rushing slightly]", "Brisk pacing with light urgency, clear diction."),
    ("[relieved, letting go]", "Gentle exhale of relief, calm settled cadence."),
    ("[gentle, comforting tone]", "Soft, unhurried, reassuring delivery."),
    ("[bright, delighted energy]", "Genuinely pleased and upbeat without shouting."),
    ("[skeptical, eyebrow raised]", "Dry skepticism with crisp timing."),
    ("[hesitant, pausing to think]", "Searching gently for words with micro-pauses."),
    ("[low, serious warning]", "Grounded, calm, firm warning tone."),
    ("[wry, understated humor]", "Subtle dry wit with natural inflection."),
    ("[sleepy, late-night calm]", "Relaxed slower cadence winding down late."),
    ("[crisp, focused urgency]", "Direct, alert, sharply paced action cue."),
    ("[tender, softly smiling]", "Affectionate quiet warmth and relaxed breath."),
    ("[exasperated, half-laughing]", "Mild disbelief mixed with reluctant amusement."),
    ("[breathless, just arrived]", "Slightly winded opening settling naturally."),
    ("[calm, matter-of-fact]", "Even, steady, unhurried factual delivery."),
    ("[curious, leaning in]", "Inquisitive rising tone showing genuine interest."),
    ("[soft, wistful reflection]", "Gentle nostalgia with slower phrasing."),
    ("[brisk, upbeat briefing]", "Energetic, clean, efficient status update."),
    ("[quiet disbelief]", "Understated amazement kept close to the mic."),
    ("[encouraging, steady nod]", "Supportive, warm, confident reassurance."),
    ("[dry, deadpan remark]", "Flat comedic understatement with crisp pauses."),
    ("[excited, leaning forward]", "Animated eagerness with buoyant pitch movement."),
    ("[careful, delicate whisper]", "Very soft close whisper enunciating clearly."),
    ("[frustrated, holding back]", "Restrained tension with tight clipped phrasing."),
    ("[warm, grateful exhale]", "Sincere relief and gentle appreciation."),
    ("[playful, teasing tone]", "Light mischievous lilt with easy timing."),
    ("[solemn, respectful quiet]", "Low, careful, dignified phrasing."),
    ("[sudden realization]", "Bright spark of recognition mid-thought."),
    ("[thoughtful, weighing options]", "Deliberate measured cadence with light pauses."),
    ("[cheerful morning greeting]", "Fresh, smiling, inviting conversational start."),
    ("[cool, composed poise]", "Unruffled, precise, smooth articulation."),
    ("[sheepish, half-apologetic]", "Slightly embarrassed softness and light grin."),
    ("[determined, locked in]", "Firm resolve with crisp forward momentum."),
    ("[awed, hushed wonder]", "Soft amazement with lifted open vowels."),
    ("[impatient, quick beat]", "Brisk mildly annoyed tempo without shouting."),
    ("[soothing, slow exhale]", "Calming gentle pace easing tension down."),
    ("[nostalgic, warm smile]", "Fond memory told with soft melodic rise."),
    ("[blunt, no-nonsense]", "Direct, uncluttered, confident delivery."),
    ("[nervous, quick breath]", "Slight jittery tempo settling mid-line."),
    ("[proud, beaming quietly]", "Quiet earned satisfaction in the voice."),
    ("[mischievous, low grin]", "Conspiratorial playful chuckle undertone."),
    ("[empathetic, soft check-in]", "Attentive, caring, gentle upward check."),
    ("[alert, warning whisper]", "Urgent low whisper keeping crisp consonants."),
    ("[candid, offhand aside]", "Natural tossed-off remark with relaxed cadence."),
    ("[deep, weary resignation]", "Heavy slow opening settling into calm acceptance."),
    ("[bright, surprised delight]", "Quick joyful lift on the opening words."),
    ("[guarded, lowered voice]", "Cautious close delivery checking surroundings."),
    ("[patient, explaining gently]", "Clear unhurried instructional warmth."),
    ("[sarcastic, slow drawl]", "Lightly exaggerated dry pacing without mocking."),
    ("[hopeful, lifting energy]", "Optimistic warmth building toward the end."),
    ("[startled, catching breath]", "Brief surprised intake before speaking clearly."),
    ("[relaxed, armchair storyteller]", "Easygoing rich cadence with cozy rhythm."),
    ("[sharp, commanding call]", "Clear authoritative projection without clipping."),
    ("[fragile, hushed confession]", "Intimate delicate delivery kept soft and clear."),
    ("[amused, shaking head]", "Warm disbelief colored by a light smile."),
    ("[focused, quiet precision]", "Measured exacting tempo for technical detail."),
    ("[breezy, casual shrug]", "Light unbothered conversational tone."),
    ("[sincere, earnest plea]", "Warm honest urgency with clean breath support."),
    ("[tired, midnight murmur]", "Soft fatigued murmur kept fully intelligible."),
    ("[lively, animated recap]", "Vibrant engaging storytelling with crisp beats."),
    ("[composed, reassuring calm]", "Steady grounding tone in a tense moment."),
    ("[wistful, gentle fade]", "Soft reflective phrasing tapering calmly."),
]

# 260+ unique short acknowledgments (1-4 words, comma-split imperatives, expressive short acks).
_V1_SHORT_ACK_PLAIN: list[str] = [
    # 1-word (40)
    "Yes.", "Sure.", "Done.", "Wait.", "Stop.", "Now.", "Ready.", "Next.", "Clear.", "Copy.",
    "Great.", "Thanks.", "Heard.", "Saved.", "Moved.", "Sent.", "Fixed.", "Clean.", "Quiet.", "Listen.",
    "Proceed.", "Cancel.", "Pause.", "Resume.", "Start.", "Reset.", "Check.", "Switch.", "Open.", "Close.",
    "Locked.", "Verified.", "Matched.", "Booked.", "Logged.", "Queued.", "Loaded.", "Passed.", "Failed.", "Noted.",
    # 2-word (60)
    "All good.", "No problem.", "Sounds right.", "Go now.", "Hold still.", "Step back.", "Eyes up.", "Keep moving.",
    "Stay sharp.", "Call back.", "Write that.", "Drop it.", "Pick up.", "Pull over.", "Turn left.", "Turn right.",
    "Check twice.", "Run it.", "Ship it.", "Try once.", "Wait outside.", "Come in.", "Sit down.", "Stand by.",
    "Good catch.", "My bad.", "Too late.", "Too early.", "Spot on.", "Not yet.", "Right there.", "Almost here.",
    "Just wait.", "Leave now.", "Watch closely.", "Read aloud.", "Speak up.", "Slow slightly.", "Be ready.", "Carry on.",
    "Look away.", "Bring it.", "Send both.", "Keep both.", "Skip ahead.", "Back up.", "Zoom in.", "Zoom out.",
    "Mute that.", "Play next.", "Say again.", "Hold fire.", "All clear.", "Fine then.", "Works great.", "Looks solid.",
    "Sounds sharp.", "Makes sense.", "Fair call.", "Good call.",
    # Comma-split imperatives & conversational (80)
    "Alright, pause.", "Alright, stop.", "Alright, go.", "Alright, continue.", "Okay, wait.", "Okay, proceed.",
    "Okay, thanks.", "Okay, noted.", "Okay, done.", "Okay, hold.", "Okay, listen.", "Okay, ready.",
    "Done, thank you.", "Done, all set.", "Done, moving on.", "Copy that, chief.", "Copy that, thanks.", "Copy, standing by.",
    "Hold on, please.", "Hold on, wait.", "Wait, check that.", "Wait, pause there.", "Wait, listen closely.", "Wait, one sec.",
    "Sure, go ahead.", "Sure, sounds good.", "Sure, no rush.", "Sure, send it.", "Sure, I can.", "Sure, right now.",
    "Right, got it.", "Right, good catch.", "Right, next step.", "Right, carry on.", "Right, stay put.", "Right, leave it.",
    "Yes, of course.", "Yes, right away.", "Yes, that works.", "Yes, I see.", "Yes, keep going.", "Yes, stop there.",
    "No, wait up.", "No, hold off.", "No, try again.", "No, skip that.", "No, leave it.", "No, not yet.",
    "Thanks, all clear.", "Thanks, good call.", "Thanks, got that.", "Thanks, see you.", "Thanks, appreciate it.", "Thanks, looks great.",
    "Fine, let's check.", "Fine, go ahead.", "Fine, fair enough.", "Fine, sounds good.", "Good, keep rolling.", "Good, stay steady.",
    "Great, lock it.", "Great, ship it.", "Great, next one.", "Great, all done.", "Listen, stop there.", "Listen, hold on.",
    "Stop, check this.", "Stop, wait here.", "Stop, hold still.", "Sorry, go ahead.", "Sorry, say again.", "Sorry, my mistake.",
    "Roger, standing by.", "Roger, moving now.", "Heard, all clear.", "Understood, thank you.", "Understood, on it.", "Confirmed, locked in.",
    "Agreed, let's go.", "Noted, thank you.",
    # 3-4 word commands & acks (60)
    "Hear me out.", "Run it again.", "Save it now.", "Give me five.", "Wait right there.", "Tell me more.",
    "Say that again.", "Check the logs.", "Check that line.", "Keep it simple.", "Keep it brief.", "Keep it quiet.",
    "Take your time.", "Take another look.", "Read that back.", "Drop me a note.", "Call me back.", "Send it over.",
    "Pull that file.", "Switch to backup.", "Lock the door.", "Turn it down.", "Turn it up.", "Back to top.",
    "One quick check.", "One more time.", "Just a moment.", "Just hold on.", "Give it a second.", "Count me in.",
    "I'm on it.", "I'll handle that.", "I'll check now.", "I see it.", "I got you.", "I hear that.",
    "We are clear.", "We're all set.", "That's the one.", "That looks clean.", "That works fine.", "Good to go.",
    "Ready when you are.", "All systems green.", "Nothing else needed.", "Leave it with me.", "Put it on hold.", "Let it finish.",
    "Do it now.", "Don't touch that.", "Start from here.", "Pick up there.", "Show me both.", "Open the draft.",
    "Close that tab.", "Try the second.", "Skip to end.", "Pause right here.", "Play it back.", "Step aside please.",
]

_V1_SHORT_ACK_EXPRESSIVE: list[tuple[str, str, str]] = [
    ("[chuckle] Fair enough.", "[chuckle] Fair enough.", "Light chuckle before brief acknowledgment."),
    ("[sigh] Alright then.", "[Sigh] Alright then.", "Soft weary sigh before brief acknowledgment."),
    ("[breath] Ready now.", "[breath] Ready now.", "Natural inhale before brief ready cue."),
    ("[whisper] Hold still.", "[Whispering] Hold still.", "Soft urgent whisper."),
    ("[gasp] Wait, stop.", "[gasp] Wait, stop.", "Brief surprised gasp before stopping."),
    ("[laugh] Nice one.", "[Laughter] Nice one.", "Warm quick laugh before brief praise."),
    ("[chuckle] Good catch.", "[chuckle] Good catch.", "Gentle amused chuckle."),
    ("[sigh] Got it.", "[Sigh] Got it.", "Tired sigh acknowledging receipt."),
    ("[whisper] Over here.", "[Whispering] Over here.", "Low quiet whisper cue."),
    ("[breath] Go ahead.", "[breath] Go ahead.", "Calm inhale giving go-ahead."),
    ("[sigh] Fair point.", "[Sigh] Fair point.", "Conceding softly with a sigh."),
    ("[chuckle] Too true.", "[chuckle] Too true.", "Warm amused agreement."),
    ("[whisper] Listen closely.", "[Whispering] Listen closely.", "Close hushed cue."),
    ("[gasp] Oh, right.", "[gasp] Oh, right.", "Sudden realization."),
    ("[chuckle] My bad.", "[chuckle] My bad.", "Sheepish light chuckle."),
    ("[sigh] Fine, okay.", "[Sigh] Fine, okay.", "Resigned short reply."),
    ("[laugh] Sounds great.", "[Laughter] Sounds great.", "Upbeat laugh into brief ack."),
    ("[breath] One second.", "[breath] One second.", "Quick breath before short hold."),
    ("[whisper] Stay quiet.", "[Whispering] Stay quiet.", "Soft quiet warning."),
    ("[chuckle] All sorted.", "[chuckle] All sorted.", "Relieved light chuckle."),
]

# Expansive conversational body bank (for neutral & expressive variety)
_V1_CONV_OPENERS = [
    "Truthfully,", "Look,", "Actually,", "Honestly,", "Wait a second,", "Between us,",
    "Listen,", "Alright,", "You know,", "Funny thing,", "By the way,", "Seriously,",
    "Good news,", "Fair warning,", "Just so you know,", "Oh,", "Still,", "Anyway,",
    "Okay,", "Well,", "Right,", "Hold on,", "No joke,", "Quick note,",
    "Somehow,", "Believe it or not,", "Wait up,", "True story,",
]
_V1_CONV_BODIES = [
    "we pulled the whole demo together with six minutes left on the clock",
    "that spare adapter was sitting behind the monitor the entire morning",
    "nobody expected the coastal fog to roll in that quickly before dusk",
    "that might be the cleanest recording we have captured all season",
    "someone tripped the patio breaker while testing the new heater",
    "you spotted the exact missing comma before the meeting started",
    "the whole courtyard looks peaceful right after the rain clears out",
    "we definitely should have packed the warmer jackets for the ferry",
    "every single traffic light stayed green all the way down the hill",
    "the kettle always waits until I sit down before it starts whistling",
    "that harmony in the bridge still catches me off guard every time",
    "I kept refreshing the wrong dashboard tab for nearly ten minutes",
    "look how crisp the skyline turns once the breeze pushes the haze out",
    "maybe we just pause for a minute before opening the next batch",
    "I cannot believe that old battery held its charge all winter long",
    "keep an eye on the loose flagstone just left of the garden gate",
    "that back road shaved nearly fifteen minutes off the whole trip",
    "my workbench stayed completely uncluttered for three days straight",
    "the backup light blinked on smoothly before anyone even noticed",
    "we left the spare batteries right next to the spice jar by mistake",
    "the hallway acoustics gave that last chord a surprisingly warm tail",
    "she untangled the entire harness before I finished making tea",
    "the harbor cleared up just as the morning tugboat headed north",
    "my keys slid directly between the sofa cushion and the wooden rail",
    "everybody grinned the second the stubborn display snapped awake",
    "I forgot how quiet the library wing feels before eight in the morning",
    "the bakery saved the very last sourdough loaf right by the register",
    "we nailed the timing on the second rehearsal without even counting",
    "that tiny spring bounced straight into the empty coffee mug somehow",
    "the evening sky turned deep copper behind the radio tower tonight",
    "you remembered the exact passcode on the very first attempt",
    "the train pulled in quietly right as we stepped onto the platform",
    "our old compass still points true north after twenty years in a drawer",
    "the floorboards creak louder whenever the humidity drops below forty",
    "I left the raincoat folded neatly over the kitchen chair for you",
    "the neighborhood cat claimed the warmest sunbeam on the top step",
    "we finally cleared out the crowded corner shelf above the dryer",
    "that calm guitar riff fits the ending credits way better than drums",
    "the ferry horn echoed twice across the inlet before the mist parted",
    "nobody noticed the typo on the cover slide until after lunch",
    "that warm cedar smell takes me right back to the workshop at camp",
    "the clock on the stove somehow drifted four minutes fast again",
    "she wrapped the fragile lens inside two thick wool scarves",
    "we heard distant thunder roll past the valley long before any rain",
    "my bicycle bell finally stopped rattling after tightening one bolt",
    "the small desk lamp casts just enough glow without waking anyone",
    "I promised to bring the laminated checklist to Friday's walkthrough",
    "that quick stretch between calls made the whole afternoon feel lighter",
]
_V1_CONV_TAILS = [
    ".", ". Trust me.", ". Really.", ". Just saying.", ". For sure.",
    ". Believe it.", ". Honestly.", ". No kidding.", ". Right?", ". Hear me out.",
]

# Mood-shift arc pairs (Tier-3 expressive)
_MOOD_ARCS: list[tuple[str, str, str, str, str]] = [
    ("[sigh]", "[Sigh]", "[chuckle]", "[chuckle]", "Start with a weary sigh, hold the pause, then brighten with a gentle chuckle."),
    ("[whisper]", "[Whispering]", "[relieved, letting go]", "[relieved, letting go]", "Begin in a close whisper, pause, then release into relieved natural speech."),
    ("[hesitant, pausing to think]", "[hesitant, pausing to think]", "[gasp]", "[gasp]", "Start hesitant and searching, pause, then react with genuine surprise."),
    ("[breathless, just arrived]", "[breathless, just arrived]", "[calm, matter-of-fact]", "[calm, matter-of-fact]", "Open slightly winded, pause, then settle calmly."),
    ("[low, serious warning]", "[low, serious warning]", "[soft, wistful reflection]", "[soft, wistful reflection]", "Firm low warning softening after the pause into gentle reflection."),
    ("[laugh]", "[Laughter]", "[tender, softly smiling]", "[tender, softly smiling]", "Warm opening laugh settling after the pause into quiet affection."),
]
_ARC_SECOND_HALVES = [
    "at least we caught it before the doors swung open.",
    "it really did turn out far better than any of us thought.",
    "there is the missing folder hiding behind the green binder.",
    "I guess we can laugh about that whole detour tomorrow morning.",
    "nobody hurt themselves, and the gear stayed completely dry.",
    "now everything is lined up cleanly for the first run.",
    "I honestly needed that tiny reminder to slow down a bit.",
    "everything fits cleanly right where it belongs after all.",
]

# Neutral pool building blocks (questions, contractions, studio narration)
_NEUTRAL_SUBJ = [
    "the west balcony door", "our Tuesday checklist", "the archival tape", "the hallway skylight",
    "that revised itinerary", "the commuter shuttle", "the studio thermostat", "the regional radar",
    "the latest driver patch", "your violin stand", "the garage compressor", "the shared spreadsheet",
    "the espresso tamper", "the ridge trail map", "the downstairs printer", "the maple workbench",
    "the coastal forecast", "the touring pump", "the attic hatch latch", "the wooden parcel",
    "the pantry canister", "the preamp rack", "the neighborhood market", "the patio sprayer",
    "the umbrella stand", "the corner library", "the benchtop meter", "the leather binder",
    "the travel charger", "the overpass merge lane", "the ribbon microphone", "the patio table",
]
_NEUTRAL_VERBS = [
    "is queued up whenever you'd like to review it",
    "should be tidied up before the morning shift arrives",
    "looks far cleaner since we sorted the top shelf",
    "needs one quick pass before we share the final link",
    "remained completely steady across the full test window",
    "proved much easier to align than we thought on Monday",
    "could slip about eight minutes because of heavy crosswind",
    "landed right on time despite the steady coastal rain",
    "runs reliably as long as the cord stays loosely coiled",
    "moved over to the dry cabinet behind the stairs",
    "stays legible even when the hallway lights dim down",
    "tucks neatly inside the side pocket with spare room",
]
_NEUTRAL_QUESTIONS = [
    "Did you already double-check {s} before locking up?",
    "Should we leave {s} downstairs until tomorrow morning?",
    "Can you bring {s} over once the call wraps up?",
    "Where did we tuck {s} after moving the boxes?",
    "Would you prefer {s} checked today or after lunch?",
    "Is {s} still sitting beside the blue storage bin?",
]

# Hard parametric adversarial components (100% hard — zero filler!)
_ADV_ALPHANUM = [
    "Exit 42B", "Gate 19D", "ISO 9001", "ISO 27001", "USB 4.0", "Unit C-07", "Bay 14F",
    "Route 66A", "Dock 8E", "Pier 11C", "Room 304B", "Bench 21K", "Pin 17R", "Port 8084",
    "Model X-12", "Rev 3.4.1", "Node A-09", "Block 55G", "Sector 7N", "Pad 4W",
    "Line 16H", "Fuse F-20", "Vault 108M", "Rack 12U", "Channel 9B", "Deck 6D",
]
_ADV_UNITS = [
    "45 mph", "110 km/h", "6.25 kg", "18.5 ms", "120 fps", "3.8 GHz", "44.1 kHz",
    "24.0 V DC", "12.5 A", "320 MiB", "98.6% load", "$418.75", "£275.40", "€192.60",
    "14.8 dB", "2.4 mm", "760 mmHg", "480 W", "64 bits", "5.5 GHz",
]
_ADV_DATES = [
    "January 14, 2027", "March 3, 2028", "May 29, 2026", "July 18, 2027",
    "September 7, 2027", "November 22, 2026", "February 28, 2028", "August 11, 2027",
]
_ADV_TIMES = ["06:45", "09:15", "13:30", "17:05", "20:50", "23:10", "08:02", "15:40"]
_ADV_PHONES = ["555-0148", "555-0192", "555-0123", "555-0177", "555-0164", "555-0185"]
_ADV_URGE = ["Wait, wait,", "Stop, stop,", "No, no,", "Listen, listen,", "Hold on, hold on,", "Careful, careful,"]
_ADV_NEG_PAIRS = [
    ("delete the archive", "pause the sync"),
    ("rename the backup", "verify the hash"),
    ("skip stage two", "rerun stage one"),
    ("override pin four", "ground pin six"),
    ("close the primary valve", "trim the bypass line"),
    ("flatten the master bus", "lower the input gain"),
    ("cancel flight twelve", "hold seat nine"),
    ("clear the cache", "restart the worker"),
]

# 10 literal-negative cue words (untagged sentences!)
_V1_LITERAL_WORDS = ["breath", "sigh", "laugh", "chuckle", "gasp", "whisper", "pause", "sob", "groan", "yawn"]
_V1_LITERAL_TMPLS = [
    ("breath", "Catch your breath for a beat before checking {s}."),
    ("breath", "Her steady breath fogged the cool pane beside {s}."),
    ("breath", "A slow breath helped calm everyone around {s}."),
    ("sigh", "He let out a quiet sigh when inspecting {s}."),
    ("sigh", "One soft sigh broke the stillness near {s}."),
    ("sigh", "Even a faint sigh carried clearly past {s}."),
    ("laugh", "A bright laugh echoed back from {s}."),
    ("laugh", "That unexpected laugh lifted the mood around {s}."),
    ("laugh", "Their shared laugh drifted down the hall toward {s}."),
    ("chuckle", "She stifled a soft chuckle while reading {s}."),
    ("chuckle", "A dry chuckle escaped him beside {s}."),
    ("chuckle", "His easy chuckle put everyone around {s} at ease."),
    ("gasp", "A sudden gasp swept the row closest to {s}."),
    ("gasp", "Nobody missed the sharp gasp right after {s} shifted."),
    ("gasp", "We heard a hushed gasp just behind {s}."),
    ("whisper", "Every whisper sounded remarkably sharp near {s}."),
    ("whisper", "They traded a brief whisper right outside {s}."),
    ("whisper", "A low whisper brushed past the curtain by {s}."),
    ("pause", "Keep a deliberate pause after explaining {s}."),
    ("pause", "A brief pause gave everyone time to inspect {s}."),
    ("pause", "That quiet pause spoke louder than anything about {s}."),
    ("sob", "A muffled sob sounded briefly in the story about {s}."),
    ("sob", "She steadied herself after a quiet sob beside {s}."),
    ("groan", "A playful groan rolled through the team over {s}."),
    ("groan", "The heavy hinge gave a wooden groan near {s}."),
    ("yawn", "He hid a quick yawn while reviewing {s}."),
    ("yawn", "A sleepy yawn interrupted our chat beside {s}."),
]


def _make_synthetic_speakers(prefix: str, n_each: int, start_idx: int = 1) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for i in range(n_each):
        idx = start_idx + i
        acc = _ACCENTS[(i * 3) % len(_ACCENTS)]
        age = _AGES_F[(i * 5) % len(_AGES_F)]
        timbre = _TIMBRES_F[(i * 7) % len(_TIMBRES_F)]
        out.append((f"{prefix}_f_{idx:02d}", f"{acc} woman {age} with a {timbre}."))
    for i in range(n_each):
        idx = start_idx + i
        acc = _ACCENTS[(i * 3 + 1) % len(_ACCENTS)]
        age = _AGES_M[(i * 5 + 2) % len(_AGES_M)]
        timbre = _TIMBRES_M[(i * 7 + 1) % len(_TIMBRES_M)]
        out.append((f"{prefix}_m_{idx:02d}", f"{acc} man {age} with a {timbre}."))
    return out


def _strip_tags(text: str) -> str:
    return _WS_RE.sub(" ", _TAG_RE.sub(" ", text)).strip()


def _extract_tags(text: str) -> list[str]:
    return [m.group(0) for m in _TAG_RE.finditer(text)]


def _prompt_id(prefix: str, voice: str, bucket: str, text: str, idx: int) -> str:
    digest = hashlib.sha256(f"{prefix}|{voice}|{bucket}|{idx}|{text}".encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def build_v1_30k(
    *,
    seed: int,
    voices: list[str],
    canonical_tags: list[tuple[str, str, str]],
    held_out_cues: frozenset[str],
    forbidden: set[str],
    existing_jsonls: list[pathlib.Path],
    out_30k: pathlib.Path,
    out_unseen: pathlib.Path,
    normalize_fn,
) -> dict[str, Any]:
    """Generate 30,000 V1 expansion prompts + 150 strictly unseen-speaker test prompts."""
    rng = random.Random(seed + 4242)

    # Disjointness assert for all 64 custom cues
    for cue, _ in V1_CUSTOM_CUES:
        if cue in held_out_cues:
            raise ValueError(f"Custom cue leaks held-out eval cue: {cue}")

    # Collect forbidden norms from eval_v1, TTS_PROMPTS, AND prior Stage 0 / Stage 1 files
    ban = set(forbidden)
    for p in existing_jsonls:
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                ban.add(normalize_fn(r["plain_text"]))
                ban.add(normalize_fn(r["text"]))

    used_full: set[str] = set()
    used_plain_global: set[str] = set()

    def _fresh(bucket_name: str, full_text: str, plain: str) -> bool:
        nf = normalize_fn(full_text)
        np_ = normalize_fn(plain)
        if not np_ or nf in ban or np_ in ban:
            return False
        if nf in used_full or np_ in used_plain_global:
            return False
        used_full.add(nf)
        used_plain_global.add(np_)
        return True

    # --- Build pools ---
    # 1. Neutral (need >= 4530 unique)
    neutral_cands = [
        f"{s.capitalize()} {v}." for s in _NEUTRAL_SUBJ for v in _NEUTRAL_VERBS
    ] + [
        f"{s.capitalize()} {v}, {t}"
        for s in _NEUTRAL_SUBJ
        for v in _NEUTRAL_VERBS
        for t in ("so we can finish ahead of schedule.", "while the room stays quiet.", "right before the next check.", "if you still want to inspect it.", "once everyone gets back.", "before dusk settles in.", "without disturbing the other gear.", "and I tagged the folder clearly.", "after we log the final reading.", "just confirm when you are ready.", "and we can revisit it Monday.", "so nothing gets missed tonight.")
    ] + [
        q.format(s=s) for q in _NEUTRAL_QUESTIONS for s in _NEUTRAL_SUBJ
    ]
    rng.shuffle(neutral_cands)
    neutral_pool = []
    for sent in neutral_cands:
        if len(neutral_pool) >= 4800:
            break
        if _fresh("neutral", sent, sent):
            neutral_pool.append({"text": sent, "teacher_text": sent, "instructions": "Clean, natural conversational studio voice with clear diction.", "target_literal_words": [], "custom": False})

    # 2. Expressive Tier-1 Canonical + Compound (need >= 5410)
    exp_canon_cands = []
    for s_tag, t_tag, instr in canonical_tags:
        for lead in _V1_CONV_OPENERS:
            for body in _V1_CONV_BODIES:
                for tail in _V1_CONV_TAILS[:5]:
                    if s_tag.startswith("[pause:"):
                        parts = body.split(" ", 4)
                        if len(parts) < 5:
                            continue
                        st = f"{lead} {' '.join(parts[:4])}, {s_tag} {' '.join(parts[4:])}{tail}"
                        tt = f"{lead} {' '.join(parts[:4])}, {t_tag} {' '.join(parts[4:])}{tail}"
                    else:
                        st = f"{s_tag} {lead} {body}{tail}"
                        tt = f"{t_tag} {lead} {body}{tail}"
                    exp_canon_cands.append((st, tt, instr))
    # Add compound pairs (tag + mid-sentence [pause:0.5])
    non_pause = [c for c in canonical_tags if not c[0].startswith("[pause:")]
    for s_tag, t_tag, instr in non_pause:
        for lead in _V1_CONV_OPENERS[:14]:
            for body in _V1_CONV_BODIES:
                parts = body.split(" ", 5)
                if len(parts) < 6:
                    continue
                st = f"{s_tag} {lead} {' '.join(parts[:5])}, [pause:0.5] {' '.join(parts[5:])}."
                tt = f"{t_tag} {lead} {' '.join(parts[:5])}, [pause:0.5] {' '.join(parts[5:])}."
                exp_canon_cands.append((st, tt, instr + " Respect the mid-sentence pause cleanly."))
    rng.shuffle(exp_canon_cands)
    exp_canon_pool = []
    for st, tt, instr in exp_canon_cands:
        if len(exp_canon_pool) >= 5800:
            break
        if _fresh("exp_canon", st, _strip_tags(st)):
            exp_canon_pool.append({"text": st, "teacher_text": tt, "instructions": instr, "target_literal_words": [], "custom": False})

    # 3. Expressive Tier-2 Custom (64 directions, need >= 4210)
    exp_custom_cands = [
        (f"{cue} {lead} {body}{tail}", instr)
        for cue, instr in V1_CUSTOM_CUES
        for lead in _V1_CONV_OPENERS
        for body in _V1_CONV_BODIES
        for tail in _V1_CONV_TAILS
    ]
    rng.shuffle(exp_custom_cands)
    exp_custom_pool = []
    for st, instr in exp_custom_cands:
        if len(exp_custom_pool) >= 4600:
            break
        if _fresh("exp_custom", st, _strip_tags(st)):
            exp_custom_pool.append({"text": st, "teacher_text": st, "instructions": instr, "target_literal_words": [], "custom": True})

    # 4. Expressive Tier-3 Multi-Clause Mood-Shift Arcs (need >= 1810)
    arc_cands = [
        (
            f"{s1} {lead} {b1}. [pause:0.6] {s2} {b2}",
            f"{t1} {lead} {b1}. [pause:0.6] {t2} {b2}",
            instr,
        )
        for s1, t1, s2, t2, instr in _MOOD_ARCS
        for lead in _V1_CONV_OPENERS[:16]
        for b1 in _V1_CONV_BODIES[:32]
        for b2 in _ARC_SECOND_HALVES
    ]
    rng.shuffle(arc_cands)
    exp_arc_pool = []
    for st, tt, instr in arc_cands:
        if len(exp_arc_pool) >= 2100:
            break
        if _fresh("exp_arc", st, _strip_tags(st)):
            exp_arc_pool.append({"text": st, "teacher_text": tt, "instructions": instr, "target_literal_words": [], "custom": True})

    # 5. Literal negatives (need >= 3630)
    lit_cands = [
        (word, tmpl.format(s=s)[:-1] + " " + end)
        for word, tmpl in _V1_LITERAL_TMPLS
        for s in _NEUTRAL_SUBJ
        for end in ("before dusk.", "during rehearsal.", "in the quiet hall.", "earlier today.", "without rushing.", "just after noon.")
    ]
    rng.shuffle(lit_cands)
    lit_pool = []
    for word, sent in lit_cands:
        if len(lit_pool) >= 4000:
            break
        if _fresh("literal_negative", sent, sent):
            lit_pool.append({"text": sent, "teacher_text": sent, "instructions": "Natural neutral reading; pronounce every word clearly as literal speech.", "target_literal_words": [word], "custom": False})

    # 6. Adversarial — 100% hard parametric templates (need >= 3930)
    adv_cands: list[str] = []
    for urge in _ADV_URGE:
        for code in _ADV_ALPHANUM:
            for unit in _ADV_UNITS[:10]:
                adv_cands.append(f"{urge} verify {unit} before reaching {code}.")
            for d in _ADV_DATES[:6]:
                adv_cands.append(f"{urge} report on {d} at {code}.")
    for neg_a, neg_b in _ADV_NEG_PAIRS:
        for code in _ADV_ALPHANUM:
            for tm in _ADV_TIMES:
                adv_cands.append(f"Do not {neg_a}; only {neg_b} at {tm} for {code}.")
    for ph in _ADV_PHONES:
        for code in _ADV_ALPHANUM:
            for unit in _ADV_UNITS[:10]:
                adv_cands.append(f"Dial {ph} if reading hits {unit} near {code}.")
    for d in _ADV_DATES:
        for tm in _ADV_TIMES:
            for unit in _ADV_UNITS:
                adv_cands.append(f"Scheduled {d} at {tm}: target limit is {unit}.")
    rng.shuffle(adv_cands)
    adv_pool = []
    for sent in adv_cands:
        if len(adv_pool) >= 4300:
            break
        if _fresh("adversarial", sent, sent):
            adv_pool.append({"text": sent, "teacher_text": sent, "instructions": "Crisp exact articulation of every alphanumeric code, number, unit, date, and negation.", "target_literal_words": [], "custom": False})

    # 7. Short acks (260+ unique plain + 20 expressive; cycled cleanly across 126 speakers so every speaker gets crisp short acks)
    short_plain_safe = [a for a in _V1_SHORT_ACK_PLAIN if normalize_fn(a) not in ban]
    short_exp_safe = [e for e in _V1_SHORT_ACK_EXPRESSIVE if normalize_fn(_strip_tags(e[0])) not in ban]
    short_pool: list[dict[str, Any]] = [
        {"text": a, "teacher_text": a, "instructions": "Brief, crisp, decisive acknowledgment ending cleanly with no trailing speech.", "target_literal_words": [], "custom": False}
        for a in short_plain_safe
    ] + [
        {"text": st, "teacher_text": tt, "instructions": instr + " End cleanly immediately after the final word.", "target_literal_words": [], "custom": False}
        for st, tt, instr in short_exp_safe
    ]
    rng.shuffle(short_pool)

    # Check pool sufficiency
    for name, lst, need in (
        ("neutral", neutral_pool, 4530),
        ("exp_canon", exp_canon_pool, 5410),
        ("exp_custom", exp_custom_pool, 4210),
        ("exp_arc", exp_arc_pool, 1810),
        ("literal_negative", lit_pool, 3630),
        ("adversarial", adv_pool, 3930),
    ):
        if len(lst) < need:
            raise RuntimeError(f"Pool {name} too small: {len(lst)} < {need}")

    pools = {
        "neutral": neutral_pool,
        "exp_canon": exp_canon_pool,
        "exp_custom": exp_custom_pool,
        "exp_arc": exp_arc_pool,
        "literal_negative": lit_pool,
        "adversarial": adv_pool,
        "short_ack": short_pool,
    }
    cursors = {k: 0 for k in pools}

    def _take(key: str) -> dict[str, Any]:
        arr = pools[key]
        i = cursors[key]
        cursors[key] += 1
        if key == "short_ack":
            return arr[i % len(arr)]
        return arr[i]

    def _mk(prefix: str, voice: str, stype: str, desc: str | None, bucket: str, item: dict[str, Any], idx: int, row_seed: int) -> dict[str, Any]:
        tags = _extract_tags(item["text"])
        return {
            "prompt_id": _prompt_id(prefix, voice, bucket, item["text"], idx),
            "voice": voice,
            "speaker_type": stype,
            "voice_description": desc,
            "bucket": bucket,
            "custom": item["custom"],
            "text": item["text"],
            "teacher_text": item["teacher_text"],
            "plain_text": _strip_tags(item["text"]),
            "tags": tags,
            "target_literal_words": item["target_literal_words"],
            "instructions": item["instructions"],
            "reference_cfg": 1.35 if stype == "voiceai_ref" else 1.0,
            "instruction_cfg": 1.4 if item["instructions"] else 1.0,
            "tag_cfg": 1.6 if tags else 1.0,
            "seed": row_seed,
        }

    # Exact 100-item pattern: 22 short_ack, 18 exp_canon, 14 exp_custom, 6 exp_arc, 15 neutral, 13 adv, 12 literal_neg
    pattern_100 = (
        [("short_ack", "short_ack")] * 22
        + [("expressive", "exp_canon")] * 18
        + [("expressive", "exp_custom")] * 14
        + [("expressive", "exp_arc")] * 6
        + [("neutral", "neutral")] * 15
        + [("adversarial", "adversarial")] * 13
        + [("literal_negative", "literal_negative")] * 12
    )
    assert len(pattern_100) == 100

    # --- 1. Build 150 strictly unseen-speaker test prompts FIRST (10 speakers x 15, 3 per bucket) ---
    unseen_speakers = _make_synthetic_speakers("unseen", 5, start_idx=1)  # 5F + 5M = 10
    unseen_pattern = (
        [("neutral", "neutral")] * 3
        + [("expressive", "exp_canon")] * 1
        + [("expressive", "exp_custom")] * 1
        + [("expressive", "exp_arc")] * 1
        + [("adversarial", "adversarial")] * 3
        + [("literal_negative", "literal_negative")] * 3
        + [("short_ack", "short_ack")] * 3
    )
    unseen_rows: list[dict[str, Any]] = []
    u_idx = 0
    for spk_id, desc in unseen_speakers:
        for bucket, pkey in unseen_pattern:
            item = _take(pkey)
            unseen_rows.append(_mk("u150", spk_id, "voice_design_unseen", desc, bucket, item, u_idx, seed + 8_000_000 + u_idx * 23))
            u_idx += 1

    # --- 2. Build 30,000 V1 training prompts (6 VoiceAI = 9,000 + 120 synth = 21,000) ---
    v1_synth_speakers = _make_synthetic_speakers("v1_syn", 60, start_idx=1)  # 60F + 60M = 120
    # Guarantee exact global bucket totals (6600/5400/4200/1800/4500/3900/3600) by shuffling 300x pattern_100
    global_slots = list(pattern_100) * 300
    rng.shuffle(global_slots)
    speaker_schedule: list[tuple[str, str, str | None]] = []
    for v in voices:
        speaker_schedule.extend([(v, "voiceai_ref", None)] * 1500)
    for sid, desc in v1_synth_speakers:
        speaker_schedule.extend([(sid, "voice_design", desc)] * 175)
    assert len(speaker_schedule) == 30000 and len(global_slots) == 30000

    rows_30k: list[dict[str, Any]] = []
    for i, ((spk_id, stype, desc), (bucket, pkey)) in enumerate(zip(speaker_schedule, global_slots)):
        item = _take(pkey)
        rows_30k.append(_mk("v1", spk_id, stype, desc, bucket, item, i, seed + 5_000_000 + i * 29))

    # --- 3. Strict zero-leakage verification across both files ---
    unseen_plains = {normalize_fn(r["plain_text"]) for r in unseen_rows if r["bucket"] != "short_ack"}
    unseen_spks = {r["voice"] for r in unseen_rows}
    ids_30k = [r["prompt_id"] for r in rows_30k]
    if len(ids_30k) != len(set(ids_30k)):
        raise ValueError("Duplicate prompt_id in v1_expansion_30k")
    for r in rows_30k:
        if r["voice"] in unseen_spks:
            raise ValueError(f"Unseen speaker leaked into train: {r['voice']}")
        np_ = normalize_fn(r["plain_text"])
        if np_ in ban:
            raise ValueError(f"Forbidden text leaked into v1_30k: {r['prompt_id']} ({r['plain_text']!r})")
        if r["bucket"] != "short_ack" and np_ in unseen_plains:
            raise ValueError(f"Unseen test text leaked into v1_30k: {r['prompt_id']}")
        for tag in r["tags"]:
            if tag in held_out_cues:
                raise ValueError(f"Held-out custom cue leaked into v1_30k: {tag}")
        if r["bucket"] == "literal_negative" and (r["tags"] or not r["target_literal_words"]):
            raise ValueError(f"Invalid literal_negative row: {r['prompt_id']}")

    out_30k.parent.mkdir(parents=True, exist_ok=True)
    out_30k.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows_30k) + "\n", encoding="utf-8")
    out_unseen.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in unseen_rows) + "\n", encoding="utf-8")

    def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        b: dict[str, int] = {}
        st: dict[str, int] = {}
        for r in rows:
            b[r["bucket"]] = b.get(r["bucket"], 0) + 1
            st[r["speaker_type"]] = st.get(r["speaker_type"], 0) + 1
        return {
            "total": len(rows),
            "unique_speakers": len({r["voice"] for r in rows}),
            "speaker_types": st,
            "custom_expressive": sum(bool(r["custom"]) for r in rows),
            "buckets": b,
        }

    return {
        "ok": True,
        "unique_short_acks": len(short_pool),
        "unique_custom_cues": len(V1_CUSTOM_CUES),
        "v1_30k": {
            "file": str(out_30k),
            "sha256": hashlib.sha256(out_30k.read_bytes()).hexdigest(),
            **_stats(rows_30k),
        },
        "v1_unseen_150": {
            "file": str(out_unseen),
            "sha256": hashlib.sha256(out_unseen.read_bytes()).hexdigest(),
            **_stats(unseen_rows),
        },
    }
