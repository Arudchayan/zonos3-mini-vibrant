"""Build a revealed Side-by-Side Audio Showcase `deck.json` mapped to existing `audio/gNNN_X.wav` files.

Reads `blind_room.html` (prompt text, voice, bucket) + `blind_key.json` (exact mapping of A/B/C to
Stock ZONOS3-Mini / ZONOS3-Mini-Vibrant / 61B Teacher) and enforces the exact same privacy/default-voice
guardrails as `build_space_deck.py`. Outputs zero audio binaries so it layers cleanly onto the already-
uploaded `audio/*.wav` files on `ArudchayanMAN/zonos3-vibrant-podium`.
"""
from __future__ import annotations

import json
import pathlib
import re
from typing import Any

from build_space_deck import BLOCKED_PREFIXES, ZYPHRA_DEFAULT_VOICES

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
BLIND_DIR = REPO_ROOT / "data" / "voice_lab" / "eval_v1_runs" / "v15_wave3_podium_blind"
BLIND_HTML = BLIND_DIR / "blind_room.html"
BLIND_KEY = BLIND_DIR / "blind_key.json"
OUT_JSON = pathlib.Path(__file__).resolve().parent / "staged_showcase_deck.json"

_TAG_RE = re.compile(r"\[([^\]]+)\]")

ENGINE_META = {
    "v1_base_stock_p3": {
        "key": "stock",
        "label": "Stock ZONOS3-Mini",
        "subtitle": "Baseline · 632 MiB",
    },
    "v15_steer_s1": {
        "key": "vibrant",
        "label": "ZONOS3-Mini-Vibrant",
        "subtitle": "Ours · 633 MiB + 25 KB steer",
    },
    "v1_teacher_61b_ceiling": {
        "key": "teacher_61b",
        "label": "61B Teacher",
        "subtitle": "ZONOS3-Small · Reference",
    },
}

# Featured highlights: mix of clear whispers, expressive acting, and short_ack reliability demos.
FEATURED_IDS = {
    "savannah_07",
    "imogen_07",
    "cillian_08",
    "wyatt_07",
    "rupert_07",
    "savannah_08",
    "jett_08",
    "imogen_15",
}


def _extract_bank(html_path: pathlib.Path) -> dict[str, Any]:
    html = html_path.read_text(encoding="utf-8")
    marker = '<script id="bank" type="application/json">'
    raw = html.split(marker, 1)[1].split("</script>", 1)[0]
    return json.loads(raw)


def main() -> None:
    bank = _extract_bank(BLIND_HTML)
    key_doc = json.loads(BLIND_KEY.read_text(encoding="utf-8"))
    key_by_group = {int(g["group"]): g for g in key_doc["groups"]}

    cards: list[dict[str, Any]] = []
    counts: dict[str, int] = {}

    for grp in bank["groups"]:
        gnum = int(grp["number"])
        voice_short = str(grp["voice"]).split("_", 1)[0]
        pid = str(grp.get("id") or key_by_group[gnum]["prompt_id"])
        bucket = str(grp["bucket"])
        if any(pid.lower().startswith(p) or voice_short.lower().startswith(p) for p in BLOCKED_PREFIXES):
            raise RuntimeError(f"Blocked private/eval prefix on {pid} ({voice_short})")
        if voice_short not in ZYPHRA_DEFAULT_VOICES:
            raise RuntimeError(f"Non-default voice blocked: {voice_short} ({pid})")

        kgrp = key_by_group[gnum]
        clips: dict[str, dict[str, Any]] = {}
        for letter, info in kgrp["mapping"].items():
            rid = str(info["run_id"])
            meta = ENGINE_META[rid]
            clips[meta["key"]] = {
                "label": meta["label"],
                "subtitle": meta["subtitle"],
                "src": f"audio/{info['clip_id']}.wav",
                "duration_s": round(float(info["duration_s"]), 2),
                "sample_rate": int(info["sample_rate"]),
            }

        if set(clips.keys()) != {"stock", "vibrant", "teacher_61b"}:
            raise RuntimeError(f"Group {gnum} missing one of the 3 engines: {clips.keys()}")

        text = str(grp["text"])
        tags = _TAG_RE.findall(text)
        is_feat = pid in FEATURED_IDS
        counts[bucket] = counts.get(bucket, 0) + 1
        cards.append(
            {
                "id": gnum,
                "prompt_id": pid,
                "voice": voice_short,
                "bucket": bucket,
                "featured": is_feat,
                "text": text,
                "tags": tags,
                "clips": clips,
            }
        )

    # Ensure we always have a balanced set of 8 featured cards even if IDs differ slightly.
    feat_count = sum(1 for c in cards if c["featured"])
    if feat_count < 6:
        for c in cards:
            if c["bucket"] == "expressive" and not c["featured"]:
                c["featured"] = True
                feat_count += 1
            if feat_count >= 8:
                break

    payload = {
        "schema": "zonos3_vibrant.showcase/1",
        "title": "ZONOS3-Mini-Vibrant — Audio Showcase",
        "n_cards": len(cards),
        "n_featured": sum(1 for c in cards if c["featured"]),
        "bucket_counts": counts,
        "cards": cards,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"WROTE {OUT_JSON} ({payload['n_cards']} cards, {payload['n_featured']} featured, buckets={counts})")
    for c in cards:
        mark = "★" if c["featured"] else " "
        print(f"  {mark} #{c['id']:02d} {c['prompt_id']:14s} {c['voice']:9s} {c['bucket']:16s} {c['text'][:62]}")


if __name__ == "__main__":
    main()
