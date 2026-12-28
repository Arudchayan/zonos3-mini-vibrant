"""Standalone `[tag]` -> V1.5 5-direction steering adapter (`steer_v15.gguf`).

Zero external or repository-internal dependencies (Python standard library only).

Maps inline `[tags]` (`[whisper]`, `[sigh]`, `[laugh]`, `[chuckle]`, `[gasp]`,
`[measured dry irony]`, custom cues; `[firm urgent shout]` and bare `!` only when
explicitly opted in via `enable_urgent_shout=True` / `steer_exclamations=True`) to
`/v2/generate` fields (`controls`, optional `control_spans`, `steer_release`, and
client-side `by_speaker` calibration per `zonos3-steer.h:4-6`), enforcing
`generate.cpp:431,439`: `controls_cfg_scale` ONLY when `speaker_mode == "embedding"`
with non-empty `controls`, and NEVER combined with `speaker_cfg_scale != 1.0`.
"""
from __future__ import annotations

import re
from typing import Any, Collection, Mapping

_URL_RE = re.compile(r"https?://\S+", re.I)
_TAG_RE = re.compile(r"(?<![@:/\w])\[([A-Za-z][A-Za-z0-9 ,'\-/]{0,63})\](?!\s*[:/])")
_PAUSE_RE = re.compile(r"^\s*pause\s*:", re.I)


def _iter_tag_matches(text: str):
    """Yield inline cue-tag matches while ignoring URLs, IPv6 literals, and `[pause:...]`."""
    masked = _URL_RE.sub(lambda m: " " * len(m.group(0)), text)
    for m in _TAG_RE.finditer(masked):
        if not _PAUSE_RE.match(m.group(1)):
            yield m
_WHISPER_KW = ("whisper", "whispering", "hushed", "murmur")
_PARALING_KW = ("sigh", "laugh", "laughter", "chuckle", "gasp", "exhale", "breathless")
_URGENT_KW = ("urgent", "urgency", "shout", "commanding", "warning", "rushing", "angry", "sharp", "firm")
_IRONY_WARM_KW = (
    "irony", "ironic", "dry", "wry", "deadpan", "amused", "sarcastic", "skeptical", "warm", "warmth",
    "calm", "gentle", "reassuring", "comforting", "soothing", "gravelly", "relieved", "tender", "hesitant",
    "tired", "weary", "exhausted", "fatigued", "drained",
)
DEFAULT_DOSES: dict[str, float] = {
    "delivery.whisper": 1.0,
    "delivery.urgent_shout": 1.0,
    "delivery.irony_warm": 0.9,
    "delivery.paralinguistic": 0.9,
    "expressive.61b_acting": 0.85,
}
RELEASE_PRESETS: dict[str, dict[str, float]] = {
    "delivery.whisper": {"steer_hold": 1.0},
    "delivery.paralinguistic": {"steer_onset_seconds": 0.8, "steer_ramp_seconds": 0.4, "steer_hold": 0.25},
    "delivery.urgent_shout": {"steer_onset_seconds": 2.5, "steer_ramp_seconds": 0.8, "steer_hold": 0.45},
    "delivery.irony_warm": {"steer_onset_seconds": 3.0, "steer_ramp_seconds": 1.0, "steer_hold": 0.45},
    "expressive.61b_acting": {"steer_onset_seconds": 3.0, "steer_ramp_seconds": 1.0, "steer_hold": 0.45},
}


def _classify_tag(inner: str) -> str:
    low = inner.strip().lower()
    if any(k in low for k in _WHISPER_KW):
        return "delivery.whisper"
    if any(k in low for k in _URGENT_KW) and not any(k in low for k in ("quiet", "soft", "calm")):
        return "delivery.urgent_shout"
    if any(k in low for k in _IRONY_WARM_KW):
        return "delivery.irony_warm"
    if any(k in low for k in _PARALING_KW):
        return "delivery.paralinguistic"
    return "expressive.61b_acting"


def _calibrated_dose(direction_id: str, speaker: str | None, calibration: Mapping[str, Any] | None) -> float:
    """Resolve client-side raw dose from `calibrations`, `/v2/controls` `sets`, or direct mapping.

    Raises `ValueError` on malformed calibration objects instead of silently falling back to
    `DEFAULT_DOSES`.
    """
    base = DEFAULT_DOSES[direction_id]
    if calibration is None:
        return base
    if not isinstance(calibration, Mapping):
        raise ValueError(f"Invalid calibration object (expected mapping, got {type(calibration).__name__})")
    if not calibration:
        return base
    set_name, _, short = direction_id.partition(".")
    if "calibrations" in calibration:
        root = calibration["calibrations"]
        if not isinstance(root, Mapping):
            raise ValueError("Invalid calibration['calibrations'] (expected mapping)")
    elif "sets" in calibration:
        root = calibration["sets"]
        if not isinstance(root, Mapping):
            raise ValueError("Invalid calibration['sets'] (expected mapping)")
    elif any(k in calibration for k in (set_name, "by_speaker", "default", "global_default", "expressive", "delivery")):
        root = calibration
    else:
        raise ValueError(
            "Malformed calibration mapping: expected 'calibrations', 'sets', "
            f"direction set '{set_name}', or 'by_speaker'/'default'/'global_default' "
            f"(got keys: {sorted(calibration.keys())})"
        )
    cal = root.get(set_name, root) if isinstance(root.get(set_name), Mapping) else root
    if isinstance(cal, Mapping) and isinstance(cal.get("calibration"), Mapping):
        cal = cal["calibration"]
    if not isinstance(cal, Mapping):
        raise ValueError(f"Invalid calibration entry for '{direction_id}' (expected mapping)")
    if not any(k in cal for k in ("by_speaker", "default", "global_default")):
        raise ValueError(
            f"Malformed calibration entry for '{direction_id}': missing 'by_speaker', 'default', or 'global_default'"
        )
    if speaker and isinstance(cal.get("by_speaker"), Mapping):
        spk = cal["by_speaker"].get(speaker)
        if isinstance(spk, Mapping) and short in spk:
            return float(spk[short])
    if isinstance(cal.get("default"), Mapping) and short in cal["default"]:
        return float(cal["default"][short])
    return float(cal.get("global_default", base))


def build_tag_steering(
    text: str,
    *,
    speaker: str | None = None,
    speaker_mode: str = "embedding",
    calibration: Mapping[str, Any] | None = None,
    available_controls: Collection[str] | None = None,
    controls_cfg_scale: float = 1.0,
    speaker_cfg_scale: float = 1.0,
    use_spans: bool = False,
    dose_scale: float = 1.0,
    steer_exclamations: bool = False,
    enable_urgent_shout: bool = False,
) -> dict[str, Any]:
    """Return `/v2/generate` steering fields for `text`, enforcing `generate.cpp:431,439`."""
    if float(speaker_cfg_scale) != 1.0 and float(controls_cfg_scale) != 1.0:
        raise ValueError("generate.cpp:431 forbids combining speaker_cfg_scale and controls_cfg_scale")
    avail = set(available_controls) if available_controls is not None else None
    dirs = []
    for m in _iter_tag_matches(text):
        did = _classify_tag(m.group(1))
        if did == "delivery.urgent_shout" and not enable_urgent_shout:
            continue
        if avail is None or did in avail:
            dirs.append((m.start(), m.end(), did))
    if (
        not dirs
        and steer_exclamations
        and enable_urgent_shout
        and "!" in text
        and (avail is None or "delivery.urgent_shout" in avail)
    ):
        dirs = [(0, len(text), "delivery.urgent_shout")]
    if not dirs:
        return {}

    def _dose(did: str) -> float:
        return round(_calibrated_dose(did, speaker, calibration) * float(dose_scale), 4)

    out: dict[str, Any] = {}
    if use_spans and len(dirs) > 1:
        spans = [
            {"start": end, "end": (dirs[i + 1][0] if i + 1 < len(dirs) else len(text)), "controls": {did: _dose(did)}}
            for i, (_s, end, did) in enumerate(dirs)
            if 0 <= end < (dirs[i + 1][0] if i + 1 < len(dirs) else len(text)) <= len(text) and _dose(did) != 0.0
        ]
        if spans:
            out["control_spans"] = spans
    else:
        primary = dirs[0][2]
        d = _dose(primary)
        if d != 0.0:
            out["controls"] = {primary: d}
            out.update(RELEASE_PRESETS.get(primary, {}))

    if float(controls_cfg_scale) != 1.0 and speaker_mode == "embedding" and bool(out.get("controls")):
        out["controls_cfg_scale"] = float(controls_cfg_scale)
    return out


def apply_tag_steering(payload: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """Return a `/v2/generate` payload copy augmented with tag-steering fields."""
    req = dict(payload)
    payload_cfg = req.pop("controls_cfg_scale", None)
    if payload_cfg is not None:
        kwargs.setdefault("controls_cfg_scale", float(payload_cfg))
    kwargs.setdefault("speaker_mode", str(req.get("speaker_mode", "embedding")))
    kwargs.setdefault("speaker_cfg_scale", float(req.get("speaker_cfg_scale", 1.0)))
    req.update(build_tag_steering(str(req.get("text", "")), **kwargs))
    return req


if __name__ == "__main__":
    cal = {"sets": {"delivery": {"calibration": {"by_speaker": {"Wyatt_en-American_M_1": {"whisper": 1.25}}, "global_default": 1.0}}}}
    w = build_tag_steering("[whisper] Easy now.", speaker="Wyatt_en-American_M_1", calibration=cal, controls_cfg_scale=1.5)
    assert w == {"controls": {"delivery.whisper": 1.25}, "steer_hold": 1.0, "controls_cfg_scale": 1.5}, w
    assert "controls_cfg_scale" not in build_tag_steering("[whisper] Hi.", speaker_mode="reference", controls_cfg_scale=1.5)
    sp = build_tag_steering("[sigh] First. [chuckle] Second.", use_spans=True, controls_cfg_scale=1.5)
    assert len(sp.get("control_spans", [])) == 2 and "controls_cfg_scale" not in sp, sp
    try:
        build_tag_steering("[whisper] Hi.", speaker_cfg_scale=1.5, controls_cfg_scale=1.5)
        raise AssertionError("Expected ValueError on combined CFG")
    except ValueError:
        pass
    p_ok = apply_tag_steering({"text": "[whisper] Hi.", "speaker_mode": "embedding", "controls_cfg_scale": 1.5})
    assert p_ok["controls_cfg_scale"] == 1.5 and "delivery.whisper" in p_ok["controls"], p_ok
    p_ref = apply_tag_steering({"text": "[whisper] Hi.", "speaker_mode": "reference", "controls_cfg_scale": 1.5})
    assert "controls_cfg_scale" not in p_ref, p_ref
    p_neu = apply_tag_steering({"text": "Plain neutral sentence.", "controls_cfg_scale": 1.5})
    assert "controls_cfg_scale" not in p_neu and "controls" not in p_neu, p_neu
    p_sp = apply_tag_steering({"text": "[sigh] First. [chuckle] Second.", "controls_cfg_scale": 1.5}, use_spans=True)
    assert "control_spans" in p_sp and "controls_cfg_scale" not in p_sp, p_sp
    try:
        apply_tag_steering({"text": "[whisper] Hi.", "speaker_cfg_scale": 1.5, "controls_cfg_scale": 1.5})
        raise AssertionError("Expected ValueError on payload combined CFG")
    except ValueError:
        pass
    assert build_tag_steering("Back away!") == {}
    assert build_tag_steering("Back away!", steer_exclamations=True) == {}
    assert build_tag_steering("Back away!", steer_exclamations=True, enable_urgent_shout=True)["controls"] == {
        "delivery.urgent_shout": 1.0
    }
    assert build_tag_steering("[firm urgent shout] Back away!") == {}
    assert build_tag_steering("[firm urgent shout] Back away!", enable_urgent_shout=True)["controls"] == {
        "delivery.urgent_shout": 1.0
    }
    assert build_tag_steering("[tired exhale] Long shift today.")["controls"] == {"delivery.irony_warm": 0.9}
    assert build_tag_steering("[weary exhale] Almost done.")["controls"] == {"delivery.irony_warm": 0.9}
    assert build_tag_steering("[exhausted sigh] Finally home.")["controls"] == {"delivery.irony_warm": 0.9}
    assert build_tag_steering("[measured dry irony] Naturally.")["controls"] == {"delivery.irony_warm": 0.9}
    sigh_res = build_tag_steering("[sigh] Dear me.")
    assert sigh_res["controls"] == {"delivery.paralinguistic": 0.9} and sigh_res["steer_hold"] == 0.25
    assert "expressive.61b_acting" not in sigh_res["controls"]
    assert build_tag_steering("Plain neutral sentence.") == {}
    # IPv6 URL & non-tag bracket literals must not trigger steering
    assert build_tag_steering("Check https://user:pass@[2001:0db8:85a3::8a2e:0370:7334]:8443/reports now.") == {}
    assert build_tag_steering("Open http://[::1]:8080/health please.") == {}
    assert build_tag_steering("Set items[0] and config[env] on [2026-12-27].") == {}
    assert build_tag_steering("[pause:0.6] Next clause.") == {}
    assert build_tag_steering("[whisper] Check https://example.com/[bad] quietly.")["controls"] == {
        "delivery.whisper": 1.0
    }
    # Shipped `calibrations` wrapper support + malformed calibration validation
    wrapped = {"schema": "voiceai.steer_v15_cal/1", "calibrations": {"delivery": {"by_speaker": {"Wyatt_en-American_M_1": {"whisper": 1.25}}, "global_default": 1.0}}}
    assert build_tag_steering("[whisper] Easy now.", speaker="Wyatt_en-American_M_1", calibration=wrapped)["controls"] == {"delivery.whisper": 1.25}
    assert build_tag_steering("[whisper] Easy now.", speaker="Wyatt_en-American_M_1", calibration=wrapped["calibrations"])["controls"] == {"delivery.whisper": 1.25}
    for bad_cal in ({"wrong_key": 1}, {"calibrations": "not_a_dict"}, ["bad"], {"delivery": {"foo": 1}}):
        try:
            build_tag_steering("[whisper] Hi.", speaker="Wyatt_en-American_M_1", calibration=bad_cal)  # type: ignore[arg-type]
            raise AssertionError(f"Expected ValueError for malformed calibration {bad_cal!r}")
        except ValueError:
            pass
    print("tag_steer_adapter self-test OK")
