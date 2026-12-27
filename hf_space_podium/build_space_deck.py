"""Safely stage a static HF Space podium deck (`deck.json` + `audio/*.wav`).

Extracts randomized blind clips from an existing `benchmarks/build_blind_room.py`
HTML deck (WITHOUT copying the 29 MB base64 HTML or any `blind_key.json` into the
Space folder), enforces privacy/anti-leak checks, and flags any voice clip whose
license should be verified before public upload.

Examples:
    # Dry-run audit (writes nothing)
    uv run python release/hf_space_podium/build_space_deck.py \
        --blind-html data/voice_lab/eval_v1_runs/v15_wave3_podium_blind/blind_room.html \
        --key data/voice_lab/eval_v1_runs/v15_wave3_podium_blind/blind_key.json \
        --out-dir release/hf_space_podium/staged_deck \
        --dry-run

    # Stage approved Zyphra-default-voice synthetic clips to audio/ + deck.json
    uv run python release/hf_space_podium/build_space_deck.py \
        --blind-html data/voice_lab/eval_v1_runs/v15_wave3_podium_blind/blind_room.html \
        --key data/voice_lab/eval_v1_runs/v15_wave3_podium_blind/blind_key.json \
        --out-dir release/hf_space_podium/staged_deck
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import pathlib
import sys
from typing import Any

# Voices shipped with Zyphra/ZONOS3-Mini (`assets/default_voices/README.md`).
# NOTE: Always confirm Zyphra repo terms before redistributing original reference audio;
# synthetic TTS outputs derived from these voices still require license review prior to upload.
ZYPHRA_DEFAULT_VOICES = frozenset(
    {
        "Cillian",
        "Imogen",
        "Jett",
        "Morgana",
        "Rupert",
        "Sakura",
        "Savannah",
        "Thaddeus",
        "Willow",
        "Wyatt",
        "AmericanFemale",
        "AmericanMale",
        "BritishFemale",
        "Gaspard",
        "Liesel",
        "Wolfgang",
        "Ananya",
        "Arjun",
        "Ginevra",
        "Lorenzo",
        "Minjun",
        "Seoyeon",
        "Haoran",
        "Meilin",
        "Leonor",
        "Thiago",
        "Rodrigo",
        "Ximena",
        "Chaitanya",
        "Sravya",
    }
)

# Unconditionally blocked prefixes to prevent accidental upload of private/user/room audio.
BLOCKED_PREFIXES = (
    "private_",
    "user_",
    "session_",
    "room_",
    "mic_",
    "recording_",
    "call_",
    "customer_",
    "round_a",
    "rh_",
    "ls_",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _extract_bank_from_html(html_path: pathlib.Path) -> dict[str, Any]:
    html = html_path.read_text(encoding="utf-8")
    marker = '<script id="bank" type="application/json">'
    if marker not in html:
        raise ValueError(f"Could not find embedded bank JSON marker in {html_path}")
    raw_json = html.split(marker, 1)[1].split("</script>", 1)[0]
    return json.loads(raw_json)


def _check_privacy_and_license(bank: dict[str, Any]) -> tuple[list[str], list[str]]:
    blocked: list[str] = []
    license_warnings: list[str] = []
    for grp in bank.get("groups", []):
        gid = str(grp.get("id", ""))
        voice = str(grp.get("voice", "")).split("_", 1)[0]
        low_id = gid.lower()
        low_voice = voice.lower()
        if any(low_id.startswith(p) or low_voice.startswith(p) for p in BLOCKED_PREFIXES):
            blocked.append(f"{gid} (voice={voice})")
        elif voice not in ZYPHRA_DEFAULT_VOICES:
            license_warnings.append(
                f"{gid}: voice '{voice}' is NOT in Zyphra default_voices list — verify license & consent!"
            )
    return blocked, license_warnings


def _verify_no_key_leak(deck_json_text: str, run_ids: list[str]) -> None:
    for rid in run_ids:
        if rid and rid in deck_json_text:
            raise ValueError(f"Blindness leak detected: run_id '{rid}' appears inside staged deck.json")


def stage_space_deck(
    blind_html: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    key_path: pathlib.Path | None = None,
    dry_run: bool = False,
    allow_unlisted_voices: bool = False,
) -> dict[str, Any]:
    bank = _extract_bank_from_html(blind_html)
    blocked, license_warnings = _check_privacy_and_license(bank)
    if blocked:
        raise RuntimeError(
            "Refusing to stage blocked private/user/real-human clip IDs: " + ", ".join(blocked)
        )
    if license_warnings and not allow_unlisted_voices and not dry_run:
        raise RuntimeError(
            "Unlisted voices require explicit license review (--allow-unlisted-voices): "
            + "; ".join(license_warnings)
        )

    run_ids: list[str] = []
    expected_hashes: dict[str, str] = {}
    if key_path is not None:
        key = json.loads(key_path.read_text(encoding="utf-8"))
        run_ids = [str(r) for r in key.get("runs", [])]
        for entry in key.get("groups", []):
            for meta in entry.get("mapping", {}).values():
                expected_hashes[str(meta["clip_id"])] = str(meta["sha256"])

    audio_dir = out_dir / "audio"
    staged_groups: list[dict[str, Any]] = []
    total_bytes = 0
    clip_count = 0

    for grp in bank.get("groups", []):
        staged_clips: list[dict[str, Any]] = []
        for clip in grp.get("clips", []):
            cid = str(clip["id"])
            label = str(clip["label"])
            raw_b64 = str(clip["wav"]).removeprefix("data:audio/wav;base64,")
            wav_bytes = base64.b64decode(raw_b64, validate=True)
            digest = _sha256_bytes(wav_bytes)
            if expected_hashes and expected_hashes.get(cid) != digest:
                raise ValueError(f"Clip SHA-256 mismatch for {cid} against answer key")
            rel_path = f"audio/{cid}.wav"
            total_bytes += len(wav_bytes)
            clip_count += 1
            if not dry_run:
                audio_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / rel_path).write_bytes(wav_bytes)
            staged_clips.append(
                {
                    "id": cid,
                    "label": label,
                    "audio_url": rel_path,
                    "sha256": digest,
                }
            )
        staged_groups.append(
            {
                "id": grp["id"],
                "number": grp.get("number"),
                "voice": grp.get("voice"),
                "bucket": grp.get("bucket"),
                "custom": bool(grp.get("custom", False)),
                "text": grp["text"],
                "clips": staged_clips,
            }
        )

    deck_payload: dict[str, Any] = {
        "schema": "voiceai.hf_space_podium_deck/1",
        "title": bank.get("title", "ZONOS3-Mini-Vibrant Podium Arena Deck"),
        "version": bank["version"],
        "seed": bank.get("seed"),
        "studio": True,
        "podium": True,
        "staging_required": False,
        "license_notice": "Verify Zyphra/ZONOS3-Mini terms before public redistribution. No answer key included.",
        "axes": bank.get("axes", []),
        "defects": bank.get("defects", []),
        "groups": staged_groups,
    }
    deck_text = json.dumps(deck_payload, indent=2, ensure_ascii=False) + "\n"
    _verify_no_key_leak(deck_text, run_ids)

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "deck.json").write_text(deck_text, encoding="utf-8")

    return {
        "ok": True,
        "dry_run": dry_run,
        "out_dir": str(out_dir),
        "groups": len(staged_groups),
        "clips": clip_count,
        "total_audio_mb": round(total_bytes / (1024 * 1024), 2),
        "license_warnings": license_warnings,
        "key_leak_checked": bool(run_ids),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--blind-html", type=pathlib.Path, required=True, help="Source blind_room.html.")
    p.add_argument("--key", type=pathlib.Path, default=None, help="Optional blind_key.json for anti-leak & hash check (NEVER copied).")
    p.add_argument("--out-dir", type=pathlib.Path, required=True, help="Destination directory for deck.json + audio/.")
    p.add_argument("--dry-run", action="store_true", help="Verify privacy/hashes without writing audio files.")
    p.add_argument(
        "--allow-unlisted-voices",
        action="store_true",
        help="Allow voices outside Zyphra default_voices AFTER manual license verification.",
    )
    args = p.parse_args()
    summary = stage_space_deck(
        args.blind_html,
        args.out_dir,
        key_path=args.key,
        dry_run=args.dry_run,
        allow_unlisted_voices=args.allow_unlisted_voices,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
