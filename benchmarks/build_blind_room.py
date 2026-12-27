"""Build a self-contained, CSP-hardened offline blind listening HTML room (24-44.1 kHz).

Supports two modes:
  - Classic full grid (default when `--quick-n` is omitted, 100% backward-compatible).
  - Upgraded 5-minute Studio Player (`--quick-n 24` or `--studio-mode`):
      * Stratified balanced sampling (e.g., 10 expressive, 6 short_ack, 4 adversarial, 4 neutral)
      * Single-card view + progress bar + localStorage autosave + jump-to-unanswered
      * Keyboard shortcuts: 1/2/3/4 exclusive play (auto-pauses others), Space play/pause,
        A/B/C/D/T winner vote + auto-advance, Left/Right card navigation
      * Highlighted [inline tags], 1-click defect pills, collapsible optional 5-axis ratings
      * 1-click Copy JSON + Download JSON Answers
      * Strict SHA-256 CSP & verify_blind_html anti-leak guarantees preserved

Writes:
- Blind HTML file (no engine labels, deterministic randomized A/B/C... assignment)
- Separate answer_key.json (never embedded in the HTML)
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import pathlib
import random
import string
import wave
from typing import Any

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
EVAL_V1_JSONL = ROOT_DIR / "benchmarks" / "data" / "eval_v1.jsonl"

AXES = [
    ("intelligibility", "Intelligibility (1–5)"),
    ("breathing_emotion", "Breathing & Emotion (1–5)"),
    ("timing_phrasing", "Timing & Phrasing (1–5)"),
    ("voice_match", "Voice Match (1–5)"),
    ("artifacts", "Cleanliness / No Artifacts (1–5)"),
]
DEFECTS = ["dropped_word", "repeated_word", "tag_read_aloud", "voice_drift", "clipped_breath", "robotic"]


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _csp_hash(text: str) -> str:
    return "'sha256-" + _b64(hashlib.sha256(text.encode("utf-8")).digest()) + "'"


def _json_safe(value: object) -> str:
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        .replace("&", r"\u0026")
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
    )


def _read_wav_checked(path: pathlib.Path) -> tuple[bytes, int, float]:
    raw = path.read_bytes()
    with wave.open(io.BytesIO(raw), "rb") as w:
        ch, sr, sw, comp = w.getnchannels(), w.getframerate(), w.getsampwidth(), w.getcomptype()
        frames = w.getnframes()
        if ch != 1 or sw != 2 or comp != "NONE" or not (8000 <= sr <= 48000) or frames <= 0:
            raise ValueError(f"Unsupported WAV format in {path}: ch={ch} sr={sr} sw={sw}")
        pcm = w.readframes(frames)
        if len(pcm) != frames * 2:
            raise ValueError(f"Truncated WAV frames in {path}")
    return raw, sr, round(frames / sr, 3)


def select_stratified_quick_ids(
    common_ids: list[str],
    meta_by_id: dict[str, dict[str, Any]],
    quick_n: int,
    seed: int = 20261227,
) -> list[str]:
    """Select a stratified quick deck (when quick_n=24: 10 expressive, 6 short_ack, 4 adv, 4 neu)."""
    if quick_n >= len(common_ids):
        return list(common_ids)
    rng = random.Random(seed)
    by_bk: dict[str, list[str]] = {}
    for pid in common_ids:
        bk = str(meta_by_id[pid].get("bucket", "neutral"))
        by_bk.setdefault(bk, []).append(pid)
    for lst in by_bk.values():
        rng.shuffle(lst)

    if quick_n == 24:
        quotas = {"expressive": 9, "short_ack": 5, "adversarial": 4, "neutral": 4, "literal_negative": 2}
    else:
        fracs = {"expressive": 0.38, "short_ack": 0.21, "adversarial": 0.17, "neutral": 0.16, "literal_negative": 0.08}
        quotas = {k: max(1, round(quick_n * v)) for k, v in fracs.items()}

    picked: list[str] = []
    # Prioritize diverse voices + whispers/custom cues inside expressive
    exp_pool = by_bk.get("expressive", [])
    wh = [pid for pid in exp_pool if "[whisper]" in str(meta_by_id[pid].get("text", ""))]
    cu = [pid for pid in exp_pool if meta_by_id[pid].get("custom") and pid not in wh]
    oth = [pid for pid in exp_pool if pid not in wh and pid not in cu]
    exp_ordered = wh[:3] + cu[:3] + oth + wh[3:] + cu[3:]
    seen_exp: set[str] = set()
    for pid in exp_ordered:
        if len(picked) >= quotas.get("expressive", 0):
            break
        if pid not in seen_exp:
            picked.append(pid)
            seen_exp.add(pid)

    for bk in ("short_ack", "adversarial", "neutral", "literal_negative"):
        q = quotas.get(bk, 0)
        if q <= 0:
            continue
        used_voices: set[str] = set()
        pool = by_bk.get(bk, [])
        # First pass: unique voices
        first = []
        rest = []
        for pid in pool:
            v = str(meta_by_id[pid].get("voice", "")).split("_", 1)[0]
            if v not in used_voices:
                used_voices.add(v)
                first.append(pid)
            else:
                rest.append(pid)
        for pid in (first + rest)[:q]:
            if pid not in picked:
                picked.append(pid)

    # Top up or trim deterministically
    if len(picked) < quick_n:
        rem = [pid for pid in common_ids if pid not in picked]
        rng.shuffle(rem)
        picked.extend(rem[: quick_n - len(picked)])
    picked = picked[:quick_n]
    rng.shuffle(picked)
    return picked


def build_blind_room(
    run_dirs: list[pathlib.Path],
    out_html: pathlib.Path,
    out_key: pathlib.Path,
    *,
    seed: int = 20261225,
    title: str = "VoiceAI eval-v1 Blind Listening Room",
    include_ids: list[str] | None = None,
    quick_n: int | None = None,
    studio_mode: bool | None = None,
    podium_mode: bool = False,
) -> dict[str, Any]:
    if len(run_dirs) < 2:
        raise ValueError("Provide at least 2 run directories to compare blindly.")
    if len(run_dirs) > 10:
        raise ValueError("At most 10 runs supported in one blind room.")

    runs_data: list[tuple[str, dict[str, dict[str, Any]]]] = []
    all_seen_ids: set[str] = set()
    for rd in run_dirs:
        res_file = rd / "results.json"
        if not res_file.is_file():
            raise FileNotFoundError(f"Missing results.json in {rd}")
        payload = json.loads(res_file.read_text(encoding="utf-8"))
        run_id = payload["meta"]["run_id"]
        for r in payload["results"]:
            all_seen_ids.add(r["id"])
        by_id = {r["id"]: r for r in payload["results"] if not r.get("empty_or_silent")}
        runs_data.append((run_id, by_id))

    common_set = set.intersection(*(set(m.keys()) for _, m in runs_data))
    excluded_empty_ids = sorted(all_seen_ids - common_set)
    if include_ids is not None:
        wanted = set(include_ids)
        common_ids = [pid for pid in include_ids if pid in common_set]
        if not common_ids:
            raise ValueError(f"None of requested --ids ({len(wanted)}) exist as non-empty in all runs.")
    else:
        common_ids = sorted(common_set)
    if not common_ids:
        raise ValueError("No non-empty prompt IDs in common across the selected runs.")

    if quick_n is not None and quick_n > 0:
        common_ids = select_stratified_quick_ids(common_ids, runs_data[0][1], quick_n, seed=seed)
    use_podium = bool(podium_mode)
    use_studio = True if use_podium else (bool(studio_mode) if studio_mode is not None else bool(quick_n))

    rng = random.Random(seed)
    letters = list(string.ascii_uppercase[: len(runs_data)])
    groups: list[dict[str, Any]] = []
    key_entries: list[dict[str, Any]] = []
    clip_hashes: dict[str, str] = {}

    for g_idx, pid in enumerate(common_ids, 1):
        order = list(range(len(runs_data)))
        rng.shuffle(order)
        sample_row = runs_data[0][1][pid]
        all_have_norm = all(bool(runs_data[ri][1][pid].get("norm_wav")) for ri in order)
        clips: list[dict[str, Any]] = []
        mapping: dict[str, dict[str, Any]] = {}
        for label, r_idx in zip(letters, order):
            run_id, by_id = runs_data[r_idx]
            row = by_id[pid]
            wav_rel = row["norm_wav"] if all_have_norm else row["raw_wav"]
            wav_path = ROOT_DIR / wav_rel
            if not wav_path.is_file():
                wav_path = pathlib.Path(wav_rel)
            raw, sr, dur = _read_wav_checked(wav_path)
            cid = f"g{g_idx:03d}_{label}"
            digest = _sha256(raw)
            clip_hashes[cid] = digest
            clips.append({"id": cid, "label": label, "wav": "data:audio/wav;base64," + _b64(raw)})
            mapping[label] = {
                "clip_id": cid,
                "run_id": run_id,
                "sha256": digest,
                "sample_rate": sr,
                "duration_s": dur,
            }
        groups.append(
            {
                "id": pid,
                "number": g_idx,
                "voice": sample_row["voice"].split("_", 1)[0],
                "bucket": sample_row["bucket"],
                "custom": bool(sample_row.get("custom", False)),
                "text": sample_row["text"],
                "clips": clips,
            }
        )
        key_entries.append(
            {
                "group": g_idx,
                "prompt_id": pid,
                "voice": sample_row["voice"].split("_", 1)[0],
                "bucket": sample_row["bucket"],
                "custom": bool(sample_row.get("custom", False)),
                "mapping": mapping,
            }
        )

    bank = {
        "title": title,
        "seed": seed,
        "studio": use_studio,
        "podium": use_podium,
        "axes": AXES,
        "defects": DEFECTS,
        "groups": groups,
    }
    bank["version"] = _sha256(_json_safe(bank).encode("utf-8"))
    script = _STUDIO_SCRIPT if use_studio else _SCRIPT
    style = _STUDIO_STYLE if use_studio else _STYLE
    page = _STUDIO_PAGE if use_studio else _PAGE
    subtitle = (
        "Studio Podium Deck · -23 LUFS matched · Keys: <b>1–4</b> play · <b>Space</b> pause · <b>1st/2nd/3rd</b> rank (ties ok) · <b>T</b> all-tied · <b>Y/P/N</b> cue hit · <b>←/→</b> nav"
        if use_podium
        else "Studio Blind Deck · -23 LUFS matched · Keys: <b>1–4</b> play · <b>Space</b> pause · <b>A–C</b> toggle winner(s) · <b>T</b> all-tie · <b>←/→</b> nav"
    )
    policy = (
        "default-src 'none'; base-uri 'none'; form-action 'none'; connect-src 'none'; "
        f"media-src data:; img-src data:; script-src {_csp_hash(script)}; style-src {_csp_hash(style)}"
    )
    html = (
        page.replace("@@TITLE@@", title)
        .replace("@@SUBTITLE@@", subtitle)
        .replace("@@POLICY@@", policy)
        .replace("@@STYLE@@", style)
        .replace("@@SCRIPT@@", script)
        .replace("@@BANK@@", _json_safe(bank))
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_key.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    key_payload = {
        "schema": "voiceai.blind_room_key/1",
        "title": title,
        "seed": seed,
        "studio": use_studio,
        "podium": use_podium,
        "bank_version": bank["version"],
        "runs": [rid for rid, _ in runs_data],
        "excluded_empty_ids": excluded_empty_ids,
        "html_sha256": _sha256(html.encode("utf-8")),
        "clip_count": len(clip_hashes),
        "groups": key_entries,
    }
    out_key.write_text(json.dumps(key_payload, indent=2) + "\n", encoding="utf-8")
    return key_payload


def _exact_binom_two_sided_p(wins_a: int, wins_b: int) -> float | None:
    """Exact two-sided binomial sign-test p-value (H0: p = 0.5) on decisive pairs."""
    n = wins_a + wins_b
    if n <= 0:
        return None
    k = min(wins_a, wins_b)
    if k * 2 == n:
        return 1.0
    try:
        from scipy.stats import binomtest

        val = float(binomtest(wins_a, n, 0.5, alternative="two-sided").pvalue)
        return round(val, 6) if math.isfinite(val) else None
    except Exception:
        tail = sum(math.comb(n, i) for i in range(0, k + 1))
        return round(min(1.0, (2.0 * tail) / float(1 << n)), 6)


def _load_eval_v1_buckets() -> dict[str, str]:
    if not EVAL_V1_JSONL.is_file():
        return {}
    out: dict[str, str] = {}
    for line in EVAL_V1_JSONL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if "id" in row and "bucket" in row:
                out[str(row["id"])] = str(row["bucket"])
    return out


def _extract_label_ranks(ans: dict[str, Any] | None, valid_labels: list[str]) -> dict[str, float]:
    """Resolve numeric podium ranks for each clip label from `ans.ranks` (or legacy `ans.best`)."""
    if not isinstance(ans, dict):
        return {}
    raw_ranks = ans.get("ranks")
    if isinstance(raw_ranks, dict) and raw_ranks:
        ranks: dict[str, float] = {}
        for lbl in valid_labels:
            v = raw_ranks.get(lbl)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                ranks[lbl] = float(v)
        if ranks:
            return ranks
    # Backwards-compat fallback for legacy Studio co-winner answers without `ranks`
    best = str(ans.get("best") or "").strip()
    if not best:
        return {}
    if best == "Tie":
        return {lbl: 1.0 for lbl in valid_labels}
    winners = [s.strip() for s in best.split("+") if s.strip() in valid_labels]
    if not winners:
        return {}
    lose_rank = float(len(winners) + 1)
    return {lbl: (1.0 if lbl in winners else lose_rank) for lbl in valid_labels}


def _aggregate_podium_slice(
    runs: list[str],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute pairwise win/loss/tie + binomial p-values and mean podium ranks over a slice."""
    rank_lists: dict[str, list[float]] = {r: [] for r in runs}
    rank_counts: dict[str, dict[str, int]] = {r: {} for r in runs}
    solo_wins: dict[str, int] = {r: 0 for r in runs}
    co_wins: dict[str, int] = {r: 0 for r in runs}
    all_ties: dict[str, int] = {r: 0 for r in runs}

    pairs: dict[str, dict[str, Any]] = {}
    for i, ea in enumerate(runs):
        for eb in runs[i + 1 :]:
            pairs[f"{ea}_vs_{eb}"] = {
                "engine_a": ea,
                "engine_b": eb,
                "wins_a": 0,
                "wins_b": 0,
                "ties": 0,
                "n_total": 0,
            }

    n_answered = 0
    for rec in records:
        r_by_e: dict[str, float] = rec["ranks_by_engine"]
        if not r_by_e:
            continue
        n_answered += 1
        for eng, rv in r_by_e.items():
            if eng in rank_lists:
                rank_lists[eng].append(rv)
                rk = str(int(rv)) if float(rv).is_integer() else str(rv)
                rank_counts[eng][rk] = rank_counts[eng].get(rk, 0) + 1
        top_e = rec["top_engines"]
        if rec["all_tied"]:
            for eng in top_e:
                if eng in all_ties:
                    all_ties[eng] += 1
        elif len(top_e) == 1:
            if top_e[0] in solo_wins:
                solo_wins[top_e[0]] += 1
        else:
            for eng in top_e:
                if eng in co_wins:
                    co_wins[eng] += 1

        for pinfo in pairs.values():
            ea, eb = pinfo["engine_a"], pinfo["engine_b"]
            if ea in r_by_e and eb in r_by_e:
                ra, rb = r_by_e[ea], r_by_e[eb]
                pinfo["n_total"] += 1
                if ra < rb:
                    pinfo["wins_a"] += 1
                elif rb < ra:
                    pinfo["wins_b"] += 1
                else:
                    pinfo["ties"] += 1

    pairwise_out: dict[str, dict[str, Any]] = {}
    for pkey, pinfo in pairs.items():
        n_dec = pinfo["wins_a"] + pinfo["wins_b"]
        pairwise_out[pkey] = {
            **pinfo,
            "n_decisive": n_dec,
            "win_rate_a_decisive": round(pinfo["wins_a"] / n_dec, 4) if n_dec > 0 else None,
            "binom_p": _exact_binom_two_sided_p(pinfo["wins_a"], pinfo["wins_b"]),
        }

    mean_rank: dict[str, float | None] = {}
    engine_summary: dict[str, dict[str, Any]] = {}
    for eng in runs:
        vals = rank_lists[eng]
        mr = round(sum(vals) / len(vals), 4) if vals else None
        mean_rank[eng] = mr
        engine_summary[eng] = {
            "mean_rank": mr,
            "n_ranked": len(vals),
            "rank_counts": dict(sorted(rank_counts[eng].items())),
            "solo_wins": solo_wins[eng],
            "co_wins": co_wins[eng],
            "all_ties": all_ties[eng],
        }

    return {
        "n_groups": len(records),
        "n_answered": n_answered,
        "mean_rank": mean_rank,
        "engines": engine_summary,
        "pairwise": pairwise_out,
    }


def unblind_podium_answers(
    key_path: pathlib.Path | str,
    answers_path: pathlib.Path | str,
) -> dict[str, Any]:
    """Unmask podium blind answers and compute pairwise stats, mean ranks, buckets, and cue_hit."""
    key = json.loads(pathlib.Path(key_path).read_text(encoding="utf-8"))
    answers_payload = json.loads(pathlib.Path(answers_path).read_text(encoding="utf-8"))

    key_ver = key.get("bank_version")
    ans_ver = answers_payload.get("version")
    if key_ver and ans_ver and key_ver != ans_ver:
        raise ValueError(f"Answer bank_version mismatch: {ans_ver} != {key_ver}")

    runs: list[str] = list(key.get("runs") or [])
    answers_map: dict[str, Any] = dict(answers_payload.get("answers") or {})
    fallback_buckets = _load_eval_v1_buckets()

    records: list[dict[str, Any]] = []
    by_prompt_id: dict[str, dict[str, Any]] = {}
    by_bucket_recs: dict[str, list[dict[str, Any]]] = {}

    cue_counts = {"yes": 0, "partial": 0, "no": 0, "unrated": 0}
    cue_by_top_engine: dict[str, dict[str, int]] = {
        eng: {"yes": 0, "partial": 0, "no": 0, "unrated": 0} for eng in runs
    }
    cue_by_prompt_id: dict[str, dict[str, Any]] = {}
    n_expressive_total = 0
    n_expressive_rated = 0

    for entry in key.get("groups") or []:
        pid = str(entry["prompt_id"])
        mapping: dict[str, dict[str, Any]] = entry["mapping"]
        valid_labels = sorted(mapping.keys())
        bucket = str(entry.get("bucket") or fallback_buckets.get(pid) or "unknown")
        ans = answers_map.get(pid)
        label_ranks = _extract_label_ranks(ans, valid_labels)

        ranks_by_engine: dict[str, float] = {}
        for lbl, rv in label_ranks.items():
            rid = str(mapping[lbl]["run_id"])
            ranks_by_engine[rid] = rv

        if ranks_by_engine:
            min_r = min(ranks_by_engine.values())
            top_engines = [rid for rid in runs if ranks_by_engine.get(rid) == min_r]
            all_tied = len(top_engines) == len(ranks_by_engine) and len(ranks_by_engine) == len(mapping)
        else:
            top_engines = []
            all_tied = False

        raw_cue = ans.get("cue_hit") if isinstance(ans, dict) else None
        cue_val = str(raw_cue).lower() if isinstance(raw_cue, str) and raw_cue.lower() in ("yes", "partial", "no") else None

        defects_by_engine: dict[str, list[str]] = {}
        if isinstance(ans, dict) and isinstance(ans.get("clips"), dict):
            for lbl, meta in mapping.items():
                cinfo = ans["clips"].get(lbl)
                if isinstance(cinfo, dict) and isinstance(cinfo.get("defects"), list):
                    defects_by_engine[str(meta["run_id"])] = list(cinfo["defects"])

        rec = {
            "group": entry.get("group"),
            "prompt_id": pid,
            "bucket": bucket,
            "answered": bool(ranks_by_engine),
            "ranks_by_engine": ranks_by_engine,
            "top_engines": top_engines,
            "all_tied": all_tied,
            "cue_hit": cue_val,
            "defects_by_engine": defects_by_engine,
        }
        records.append(rec)
        by_prompt_id[pid] = rec
        by_bucket_recs.setdefault(bucket, []).append(rec)

        if bucket == "expressive" or cue_val is not None:
            if bucket == "expressive":
                n_expressive_total += 1
            ck = cue_val if cue_val is not None else "unrated"
            cue_counts[ck] += 1
            if cue_val is not None and bucket == "expressive":
                n_expressive_rated += 1
            for eng in top_engines:
                if eng in cue_by_top_engine:
                    cue_by_top_engine[eng][ck] += 1
            cue_by_prompt_id[pid] = {
                "bucket": bucket,
                "cue_hit": cue_val,
                "top_engines": top_engines,
                "all_tied": all_tied,
                "ranks_by_engine": ranks_by_engine,
            }

    overall = _aggregate_podium_slice(runs, records)
    by_bucket = {
        bk: _aggregate_podium_slice(runs, bk_recs)
        for bk, bk_recs in sorted(by_bucket_recs.items())
    }
    rated_total = cue_counts["yes"] + cue_counts["partial"] + cue_counts["no"]
    cue_breakdown = {
        "n_expressive_total": n_expressive_total,
        "n_expressive_rated": n_expressive_rated,
        "counts": cue_counts,
        "hit_rate_yes": round(cue_counts["yes"] / rated_total, 4) if rated_total > 0 else None,
        "hit_rate_yes_or_partial": (
            round((cue_counts["yes"] + cue_counts["partial"]) / rated_total, 4)
            if rated_total > 0
            else None
        ),
        "by_top_engine": cue_by_top_engine,
        "by_prompt_id": cue_by_prompt_id,
    }

    return {
        "schema": "voiceai.blind_podium_unblind/1",
        "title": key.get("title"),
        "seed": key.get("seed"),
        "bank_version": key_ver,
        "runs": runs,
        "n_groups": overall["n_groups"],
        "n_answered": overall["n_answered"],
        "n_unanswered": overall["n_groups"] - overall["n_answered"],
        "mean_rank": overall["mean_rank"],
        "engines": overall["engines"],
        "pairwise": overall["pairwise"],
        "by_bucket": by_bucket,
        "cue_hit": cue_breakdown,
        "by_prompt_id": by_prompt_id,
    }


def verify_blind_html(html_path: pathlib.Path, key_path: pathlib.Path) -> dict[str, Any]:
    html = html_path.read_text(encoding="utf-8")
    key = json.loads(key_path.read_text(encoding="utf-8"))
    if _sha256(html.encode("utf-8")) != key["html_sha256"]:
        raise ValueError("HTML file SHA-256 does not match answer key")
    raw_json = html.split('<script id="bank" type="application/json">', 1)[1].split("</script>", 1)[0]
    bank = json.loads(raw_json)
    for run_id in key["runs"]:
        if run_id in raw_json:
            raise ValueError(f"Blindness leak: run_id '{run_id}' appears inside embedded HTML bank")
    expected: dict[str, str] = {}
    for entry in key["groups"]:
        for meta in entry["mapping"].values():
            expected[meta["clip_id"]] = meta["sha256"]
    actual: dict[str, str] = {}
    for grp in bank["groups"]:
        for clip in grp["clips"]:
            blob = base64.b64decode(clip["wav"].removeprefix("data:audio/wav;base64,"), validate=True)
            actual[clip["id"]] = _sha256(blob)
    if actual != expected:
        raise ValueError("Embedded clip SHA-256 mismatch against answer key")
    return {"ok": True, "groups": len(bank["groups"]), "clips": len(actual)}


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="@@POLICY@@">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@@TITLE@@</title>
<style>@@STYLE@@</style>
</head>
<body>
<header class="wrap">
  <div><h1>@@TITLE@@</h1><p class="sub">Offline masked A/B listening room · -23 LUFS matched · native sample rate preserved</p></div>
  <button type="button" id="exportBtn" class="primary">Export JSON Answers</button>
</header>
<main class="wrap" id="app"></main>
<script id="bank" type="application/json">@@BANK@@</script>
<script>@@SCRIPT@@</script>
</body>
</html>
"""

_STYLE = """
:root{--bg:#f7f5ef;--fg:#182b27;--muted:#586863;--card:#fff;--border:#d4d8cf;--accent:#9b3e22;}
*{box-sizing:border-box}
body{margin:0;padding:1.5rem;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;}
.wrap{max-width:58rem;margin:0 auto 1.5rem;}
header.wrap{display:flex;justify-content:space-between;align-items:center;gap:1rem;border-bottom:1px solid var(--border);padding-bottom:1rem;}
h1{margin:0;font-size:1.35rem;}
.sub{margin:.25rem 0 0;color:var(--muted);font-size:.9rem;}
.card{background:var(--card);border:1px solid var(--border);border-radius:8px;padding:1.1rem;margin-bottom:1.1rem;}
.meta{display:flex;gap:.6rem;font-size:.82rem;color:var(--muted);margin-bottom:.4rem;}
.badge{background:#e8ede6;color:#183a32;padding:.1rem .45rem;border-radius:4px;font-weight:600;}
.prompt{font-size:1.05rem;font-weight:600;margin:.25rem 0 .9rem;}
.clips{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:.8rem;margin-bottom:.9rem;}
.clip{border:1px solid var(--border);border-radius:6px;padding:.75rem;background:#fbfaf6;}
.clip h3{margin:0 0 .45rem;font-size:.95rem;}
audio{width:100%;height:34px;margin-bottom:.5rem;}
.axis{display:flex;justify-content:space-between;align-items:center;font-size:.83rem;margin:.25rem 0;}
select,button{font:inherit;}
.defects{display:flex;flex-wrap:wrap;gap:.35rem .6rem;margin-top:.45rem;font-size:.78rem;color:var(--muted);}
.winner{border-top:1px solid var(--border);padding-top:.7rem;display:flex;gap:.6rem;align-items:center;flex-wrap:wrap;font-size:.9rem;}
button.primary{background:var(--accent);color:#fff;border:none;border-radius:6px;padding:.55rem .95rem;font-weight:600;cursor:pointer;}
"""

_SCRIPT = """
(function(){
  const bank = JSON.parse(document.getElementById("bank").textContent);
  const app = document.getElementById("app");
  const state = { version: bank.version, seed: bank.seed, answers: {} };
  for (const grp of bank.groups) {
    state.answers[grp.id] = { best: "", clips: {} };
    const card = document.createElement("section");
    card.className = "card";
    const meta = document.createElement("div");
    meta.className = "meta";
    meta.innerHTML = `<span class="badge">#${grp.number}</span><span class="badge">${grp.voice}</span><span class="badge">${grp.bucket}${grp.custom ? " · custom" : ""}</span>`;
    card.appendChild(meta);
    const p = document.createElement("p");
    p.className = "prompt";
    p.textContent = grp.text;
    card.appendChild(p);
    const grid = document.createElement("div");
    grid.className = "clips";
    for (const clip of grp.clips) {
      state.answers[grp.id].clips[clip.label] = { ratings: {}, defects: [] };
      const box = document.createElement("div");
      box.className = "clip";
      const h = document.createElement("h3");
      h.textContent = `Clip ${clip.label}`;
      box.appendChild(h);
      const audio = document.createElement("audio");
      audio.controls = true;
      audio.preload = "none";
      audio.src = clip.wav;
      box.appendChild(audio);
      for (const [key, label] of bank.axes) {
        const row = document.createElement("label");
        row.className = "axis";
        row.innerHTML = `<span>${label}</span>`;
        const sel = document.createElement("select");
        sel.innerHTML = `<option value="">-</option><option>1</option><option>2</option><option>3</option><option>4</option><option>5</option>`;
        sel.addEventListener("change", () => {
          state.answers[grp.id].clips[clip.label].ratings[key] = sel.value ? Number(sel.value) : null;
        });
        row.appendChild(sel);
        box.appendChild(row);
      }
      const defs = document.createElement("div");
      defs.className = "defects";
      for (const d of bank.defects) {
        const lbl = document.createElement("label");
        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.addEventListener("change", () => {
          const arr = state.answers[grp.id].clips[clip.label].defects;
          const idx = arr.indexOf(d);
          if (cb.checked && idx < 0) arr.push(d);
          if (!cb.checked && idx >= 0) arr.splice(idx, 1);
        });
        lbl.appendChild(cb);
        lbl.appendChild(document.createTextNode(" " + d.replaceAll("_", " ")));
        defs.appendChild(lbl);
      }
      box.appendChild(defs);
      grid.appendChild(box);
    }
    card.appendChild(grid);
    const win = document.createElement("div");
    win.className = "winner";
    win.textContent = "Best overall: ";
    for (const opt of [...grp.clips.map(c => c.label), "Tie"]) {
      const lbl = document.createElement("label");
      const r = document.createElement("input");
      r.type = "radio"; r.name = `best_${grp.id}`; r.value = opt;
      r.addEventListener("change", () => { state.answers[grp.id].best = opt; });
      lbl.appendChild(r); lbl.appendChild(document.createTextNode(" " + opt));
      win.appendChild(lbl);
    }
    card.appendChild(win);
    app.appendChild(card);
  }
  document.getElementById("exportBtn").addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(state, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = `eval_v1_blind_answers_${bank.seed}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });
})();
"""

_STUDIO_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="@@POLICY@@">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@@TITLE@@</title>
<style>@@STYLE@@</style>
</head>
<body>
<header class="wrap">
  <div>
    <h1>@@TITLE@@</h1>
    <p class="sub">@@SUBTITLE@@</p>
  </div>
  <div class="hdr-btns">
    <button type="button" id="copyBtn" class="ghost">Copy JSON</button>
    <button type="button" id="exportBtn" class="primary">Download JSON</button>
  </div>
</header>
<div class="wrap prog-wrap">
  <div class="prog-bar"><div id="progFill"></div></div>
  <div class="prog-meta">
    <span id="progText">0 / 0 voted</span>
    <button type="button" id="jumpBtn" class="link-btn">Jump to unanswered</button>
  </div>
</div>
<main class="wrap" id="app"></main>
<footer class="wrap nav-bar">
  <button type="button" id="prevBtn" class="ghost">← Previous</button>
  <span id="cardCounter" class="counter"></span>
  <button type="button" id="nextBtn" class="ghost">Next →</button>
</footer>
<script id="bank" type="application/json">@@BANK@@</script>
<script>@@SCRIPT@@</script>
</body>
</html>
"""

_STUDIO_STYLE = """
:root{--bg:#0f1419;--surface:#182028;--surface2:#202a34;--fg:#edf2f7;--muted:#8fa1b3;--border:#2d3b48;--accent:#ff7849;--ok:#34d399;--tag:#fbbf24;}
*{box-sizing:border-box}
body{margin:0;padding:1.25rem;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;}
.wrap{max-width:58rem;margin:0 auto 1rem;}
header.wrap{display:flex;justify-content:space-between;align-items:center;gap:1rem;border-bottom:1px solid var(--border);padding-bottom:.9rem;}
h1{margin:0;font-size:1.25rem;}
.sub{margin:.2rem 0 0;color:var(--muted);font-size:.82rem;}
.hdr-btns{display:flex;gap:.5rem;}
button{font:inherit;cursor:pointer;border-radius:7px;padding:.5rem .9rem;font-weight:600;border:1px solid var(--border);background:var(--surface2);color:var(--fg);}
button.primary{background:var(--accent);color:#111;border-color:var(--accent);}
button.ghost:hover{border-color:var(--accent);}
.link-btn{background:none;border:none;color:var(--accent);padding:0;font-size:.82rem;text-decoration:underline;}
.prog-wrap{margin-bottom:1rem;}
.prog-bar{height:6px;background:var(--surface2);border-radius:99px;overflow:hidden;}
#progFill{height:100%;width:0%;background:linear-gradient(90deg,var(--accent),var(--ok));transition:width .2s;}
.prog-meta{display:flex;justify-content:space-between;align-items:center;font-size:.82rem;color:var(--muted);margin-top:.35rem;}
.card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:1.35rem;}
.meta{display:flex;gap:.5rem;margin-bottom:.6rem;flex-wrap:wrap;}
.badge{background:var(--surface2);color:#cbd5e1;padding:.18rem .55rem;border-radius:5px;font-size:.78rem;font-weight:600;}
.prompt{font-size:1.22rem;line-height:1.45;font-weight:600;margin:.3rem 0 1.2rem;}
.cue{color:var(--tag);background:rgba(251,191,36,.14);padding:.05rem .35rem;border-radius:4px;font-family:ui-monospace,monospace;font-size:.95em;}
.clips{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:.9rem;margin-bottom:1.1rem;}
.clip{border:1px solid var(--border);border-radius:10px;padding:.9rem;background:var(--surface2);transition:border-color .15s;}
.clip.playing{border-color:var(--accent);box-shadow:0 0 0 2px rgba(255,120,73,.25);}
.clip.picked{border-color:var(--ok);box-shadow:0 0 0 2px rgba(52,211,153,.28);}
.clip-hdr{display:flex;justify-content:space-between;align-items:center;margin-bottom:.5rem;}
.clip h3{margin:0;font-size:1rem;}
.play-btn{padding:.28rem .65rem;font-size:.8rem;background:#0f1419;border:1px solid var(--border);}
audio{width:100%;height:32px;margin-bottom:.55rem;}
.pills{display:flex;flex-wrap:wrap;gap:.32rem;margin-bottom:.4rem;}
.pill{font-size:.72rem;padding:.18rem .5rem;border-radius:99px;background:var(--surface);border:1px solid var(--border);color:var(--muted);cursor:pointer;user-select:none;}
.pill.on{background:#7f1d1d;color:#fecaca;border-color:#dc2626;}
.vote-row{display:flex;gap:.55rem;flex-wrap:wrap;align-items:center;border-top:1px solid var(--border);padding-top:1rem;}
.vote-label{color:var(--muted);font-size:.88rem;margin-right:.3rem;}
.auto-adv{margin-left:auto;color:var(--muted);font-size:.8rem;display:flex;align-items:center;gap:.35rem;cursor:pointer;}
.vote-btn{min-width:5.4rem;padding:.6rem 1rem;background:var(--surface2);border:1px solid var(--border);font-size:.95rem;}
.vote-btn.selected{background:var(--ok);color:#062318;border-color:var(--ok);}
.rank-row{display:flex;gap:.35rem;margin-bottom:.55rem;}
.rank-btn{flex:1;padding:.35rem .45rem;font-size:.82rem;background:var(--surface);border:1px solid var(--border);color:var(--muted);}
.rank-btn:hover{border-color:var(--accent);color:var(--fg);}
.rank-btn.selected{background:var(--ok);color:#062318;border-color:var(--ok);}
.rank-btn.rank-2.selected{background:#38bdf8;color:#082032;border-color:#38bdf8;}
.rank-btn.rank-3.selected{background:var(--tag);color:#271a03;border-color:var(--tag);}
.cue-row{display:flex;gap:.55rem;flex-wrap:wrap;align-items:center;border-top:1px solid var(--border);padding-top:.85rem;margin-top:.85rem;}
.cue-btn{min-width:5rem;padding:.45rem .85rem;font-size:.86rem;background:var(--surface2);border:1px solid var(--border);}
.cue-btn.selected{background:var(--tag);color:#231804;border-color:var(--tag);}
.podium-status{color:var(--muted);font-size:.82rem;}
.details-toggle{margin-top:.85rem;font-size:.8rem;color:var(--muted);}
.axis{display:flex;justify-content:space-between;align-items:center;font-size:.8rem;margin:.2rem 0;}
select{background:#0f1419;color:var(--fg);border:1px solid var(--border);border-radius:4px;padding:.1rem .3rem;}
.nav-bar{display:flex;justify-content:space-between;align-items:center;}
.counter{color:var(--muted);font-size:.9rem;font-weight:600;}
"""

_STUDIO_SCRIPT = """
(function(){
  const bank = JSON.parse(document.getElementById("bank").textContent);
  const isPodium = Boolean(bank.podium);
  const storeKey = "voiceai_blind_" + bank.version.slice(0, 16);
  let state = { version: bank.version, seed: bank.seed, answers: {} };
  try {
    const saved = localStorage.getItem(storeKey);
    if (saved) {
      const parsed = JSON.parse(saved);
      if (parsed && parsed.version === bank.version) state = parsed;
    }
  } catch (e) {}
  for (const grp of bank.groups) {
    if (!state.answers[grp.id]) {
      state.answers[grp.id] = isPodium
        ? { best: "", ranks: {}, cue_hit: null, clips: {} }
        : { best: "", cue_hit: null, clips: {} };
    }
    if (isPodium && (!state.answers[grp.id].ranks || typeof state.answers[grp.id].ranks !== "object")) {
      state.answers[grp.id].ranks = {};
    }
    for (const c of grp.clips) {
      if (!state.answers[grp.id].clips[c.label]) state.answers[grp.id].clips[c.label] = { ratings: {}, defects: [] };
    }
  }
  const save = () => { try { localStorage.setItem(storeKey, JSON.stringify(state)); } catch (e) {} };
  const app = document.getElementById("app");
  let idx = 0;
  let activeAudios = [];
  let lastAudio = null;
  let autoAdvance = false;
  let advanceTimer = null;

  const cancelAdvance = () => { if (advanceTimer !== null) { clearTimeout(advanceTimer); advanceTimer = null; } };

  const esc = (s) => s.replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
  const hiTags = (s) => esc(s).replace(/\\[[^\\]]+\\]/g, m => `<span class="cue">${m}</span>`);
  const ord = (n) => n === 1 ? "1st" : n === 2 ? "2nd" : n === 3 ? "3rd" : `${n}th`;

  const isCardDone = (g) => {
    const a = state.answers[g.id];
    if (!isPodium) return Boolean(a.best);
    return Boolean(a.ranks) && g.clips.every(c => typeof a.ranks[c.label] === "number");
  };

  const updateProgress = () => {
    const voted = bank.groups.filter(isCardDone).length;
    document.getElementById("progFill").style.width = `${(voted / bank.groups.length) * 100}%`;
    document.getElementById("progText").textContent = `${voted} / ${bank.groups.length} voted`;
    document.getElementById("cardCounter").textContent = `Card ${idx + 1} of ${bank.groups.length}`;
  };

  const stopAll = (except) => {
    for (const a of activeAudios) {
      if (a !== except) { a.pause(); a.parentElement.classList.remove("playing"); }
    }
  };

  const getSelected = (ans) => {
    if (Array.isArray(ans.best_multi)) return ans.best_multi.slice();
    if (!ans.best || ans.best === "Tie") return [];
    return ans.best.split("+").map(s => s.trim()).filter(Boolean);
  };

  const syncBestFromRanks = (grp, ans) => {
    const valid = grp.clips.map(c => c.label);
    const ranks = ans.ranks || {};
    const ranked = valid.filter(l => typeof ranks[l] === "number" && Number.isFinite(ranks[l]));
    if (ranked.length === 0) {
      ans.best = "";
      ans.best_multi = [];
      return;
    }
    const minRank = Math.min(...ranked.map(l => ranks[l]));
    const top = valid.filter(l => ranks[l] === minRank);
    if (top.length === valid.length) {
      ans.best = "Tie";
      ans.best_multi = [];
    } else {
      ans.best = top.join("+");
      ans.best_multi = top;
    }
  };

  const maybeAutoAdvancePodium = (grp, ans) => {
    const allRanked = grp.clips.every(c => ans.ranks && typeof ans.ranks[c.label] === "number");
    const cueDone = grp.bucket !== "expressive" || ans.cue_hit !== null;
    if (autoAdvance && allRanked && cueDone && idx < bank.groups.length - 1) {
      advanceTimer = setTimeout(() => { advanceTimer = null; if (idx < bank.groups.length - 1) { idx++; render(); } }, 220);
    }
  };

  const setRank = (label, rankNum, advance = true) => {
    cancelAdvance();
    const grp = bank.groups[idx];
    const ans = state.answers[grp.id];
    if (!ans.ranks) ans.ranks = {};
    if (ans.ranks[label] === rankNum) delete ans.ranks[label];
    else ans.ranks[label] = rankNum;
    syncBestFromRanks(grp, ans);
    save();
    render();
    if (advance) maybeAutoAdvancePodium(grp, ans);
  };

  const setAllTied = (advance = true) => {
    cancelAdvance();
    const grp = bank.groups[idx];
    const ans = state.answers[grp.id];
    ans.ranks = {};
    for (const c of grp.clips) ans.ranks[c.label] = 1;
    syncBestFromRanks(grp, ans);
    save();
    render();
    if (advance) maybeAutoAdvancePodium(grp, ans);
  };

  const clearRanks = () => {
    cancelAdvance();
    const grp = bank.groups[idx];
    const ans = state.answers[grp.id];
    ans.ranks = {};
    syncBestFromRanks(grp, ans);
    save();
    render();
  };

  const setCueHit = (val) => {
    cancelAdvance();
    const grp = bank.groups[idx];
    const ans = state.answers[grp.id];
    ans.cue_hit = (ans.cue_hit === val) ? null : val;
    save();
    render();
    maybeAutoAdvancePodium(grp, ans);
  };

  const vote = (label, advance = true) => {
    cancelAdvance();
    const grp = bank.groups[idx];
    const ans = state.answers[grp.id];
    const valid = grp.clips.map(c => c.label);
    if (label === "Tie") {
      ans.best = "Tie";
      ans.best_multi = [];
    } else {
      const sel = new Set(getSelected(ans).filter(x => valid.includes(x)));
      if (sel.has(label)) sel.delete(label);
      else sel.add(label);
      const sorted = valid.filter(x => sel.has(x));
      ans.best_multi = sorted;
      if (sorted.length === 0) ans.best = "";
      else if (sorted.length === valid.length) { ans.best = "Tie"; ans.best_multi = []; }
      else ans.best = sorted.join("+");
    }
    save();
    render();
    if (advance && autoAdvance && idx < bank.groups.length - 1 && (label === "Tie" || (ans.best_multi && ans.best_multi.length === 1))) {
      advanceTimer = setTimeout(() => { advanceTimer = null; if (idx < bank.groups.length - 1) { idx++; render(); } }, 220);
    }
  };

  const render = () => {
    stopAll(null);
    activeAudios = [];
    lastAudio = null;
    app.innerHTML = "";
    const grp = bank.groups[idx];
    const ans = state.answers[grp.id];
    const selSet = new Set(getSelected(ans));
    const ranks = ans.ranks || {};
    const rankedVals = grp.clips.map(c => ranks[c.label]).filter(v => typeof v === "number");
    const minRank = rankedVals.length ? Math.min(...rankedVals) : null;

    const card = document.createElement("section");
    card.className = "card";
    card.innerHTML = `<div class="meta"><span class="badge">#${grp.number}</span><span class="badge">${esc(grp.voice)}</span><span class="badge">${esc(grp.bucket)}${grp.custom ? " · custom" : ""}</span></div><p class="prompt">${hiTags(grp.text)}</p>`;

    const grid = document.createElement("div");
    grid.className = "clips";
    grp.clips.forEach((clip, ci) => {
      const box = document.createElement("div");
      const isPicked = isPodium
        ? (minRank !== null && ranks[clip.label] === minRank)
        : selSet.has(clip.label);
      box.className = "clip" + (isPicked ? " picked" : "");
      const hdr = document.createElement("div");
      hdr.className = "clip-hdr";
      hdr.innerHTML = `<h3>Clip ${clip.label}</h3>`;
      const pbtn = document.createElement("button");
      pbtn.type = "button"; pbtn.className = "play-btn"; pbtn.textContent = `Play [${ci + 1}]`;
      hdr.appendChild(pbtn);
      box.appendChild(hdr);

      const audio = document.createElement("audio");
      audio.controls = true; audio.preload = "auto"; audio.src = clip.wav;
      audio.addEventListener("play", () => { stopAll(audio); lastAudio = audio; box.classList.add("playing"); });
      audio.addEventListener("pause", () => box.classList.remove("playing"));
      audio.addEventListener("ended", () => box.classList.remove("playing"));
      pbtn.addEventListener("click", () => { stopAll(audio); audio.currentTime = 0; audio.play(); });
      box.appendChild(audio);
      activeAudios.push(audio);

      if (isPodium) {
        const rrow = document.createElement("div");
        rrow.className = "rank-row";
        for (let r = 1; r <= grp.clips.length; r++) {
          const rb = document.createElement("button");
          rb.type = "button";
          rb.className = `rank-btn rank-${r}` + (ranks[clip.label] === r ? " selected" : "");
          rb.textContent = ord(r);
          rb.addEventListener("click", () => setRank(clip.label, r, true));
          rrow.appendChild(rb);
        }
        box.appendChild(rrow);
      }

      const pills = document.createElement("div");
      pills.className = "pills";
      const darr = ans.clips[clip.label].defects;
      for (const d of bank.defects) {
        const sp = document.createElement("span");
        sp.className = "pill" + (darr.includes(d) ? " on" : "");
        sp.textContent = d.replaceAll("_", " ");
        sp.addEventListener("click", () => {
          const i = darr.indexOf(d);
          if (i >= 0) darr.splice(i, 1); else darr.push(d);
          sp.classList.toggle("on");
          save();
        });
        pills.appendChild(sp);
      }
      box.appendChild(pills);

      const det = document.createElement("details");
      det.className = "details-toggle";
      det.innerHTML = "<summary>Detailed 5-axis</summary>";
      for (const [k, lbl] of bank.axes) {
        const row = document.createElement("label");
        row.className = "axis";
        row.innerHTML = `<span>${lbl}</span>`;
        const sel = document.createElement("select");
        sel.innerHTML = `<option value="">-</option><option>1</option><option>2</option><option>3</option><option>4</option><option>5</option>`;
        if (ans.clips[clip.label].ratings[k]) sel.value = String(ans.clips[clip.label].ratings[k]);
        sel.addEventListener("change", () => { ans.clips[clip.label].ratings[k] = sel.value ? Number(sel.value) : null; save(); });
        row.appendChild(sel);
        det.appendChild(row);
      }
      box.appendChild(det);
      grid.appendChild(box);
    });
    card.appendChild(grid);

    const vr = document.createElement("div");
    vr.className = "vote-row";
    if (isPodium) {
      const vl = document.createElement("span");
      vl.className = "vote-label";
      vl.textContent = "Podium:";
      vr.appendChild(vl);
      const allTiedNow = grp.clips.every(c => ranks[c.label] === 1);
      const tieBtn = document.createElement("button");
      tieBtn.type = "button";
      tieBtn.className = "vote-btn" + (allTiedNow ? " selected" : "");
      tieBtn.textContent = "All Tied [T]";
      tieBtn.addEventListener("click", () => setAllTied(true));
      vr.appendChild(tieBtn);
      const clrBtn = document.createElement("button");
      clrBtn.type = "button";
      clrBtn.className = "ghost";
      clrBtn.textContent = "Clear";
      clrBtn.addEventListener("click", clearRanks);
      vr.appendChild(clrBtn);
      const st = document.createElement("span");
      st.className = "podium-status";
      const summaryParts = grp.clips.filter(c => typeof ranks[c.label] === "number").map(c => `${c.label}=${ranks[c.label]}`);
      st.textContent = summaryParts.length ? summaryParts.join(", ") : "Select 1st / 2nd / 3rd (ties allowed)";
      vr.appendChild(st);
    } else {
      const vl = document.createElement("span");
      vl.className = "vote-label";
      vl.textContent = "Best overall:";
      vr.appendChild(vl);
      for (const opt of [...grp.clips.map(c => c.label), "Tie"]) {
        const b = document.createElement("button");
        b.type = "button";
        const isSel = opt === "Tie" ? ans.best === "Tie" : selSet.has(opt);
        b.className = "vote-btn" + (isSel ? " selected" : "");
        b.textContent = opt === "Tie" ? "Tie [T]" : `${opt} [${opt}]`;
        b.addEventListener("click", () => vote(opt, true));
        vr.appendChild(b);
      }
    }
    const aaLbl = document.createElement("label");
    aaLbl.className = "auto-adv";
    const aaChk = document.createElement("input");
    aaChk.type = "checkbox"; aaChk.checked = autoAdvance;
    aaChk.addEventListener("change", () => { autoAdvance = aaChk.checked; if (!autoAdvance) cancelAdvance(); });
    aaLbl.appendChild(aaChk);
    aaLbl.appendChild(document.createTextNode("Auto-advance"));
    vr.appendChild(aaLbl);
    card.appendChild(vr);

    if (isPodium && grp.bucket === "expressive") {
      const cr = document.createElement("div");
      cr.className = "cue-row";
      const cl = document.createElement("span");
      cl.className = "vote-label";
      cl.textContent = "Cue Hit?:";
      cr.appendChild(cl);
      for (const [val, lbl] of [["yes", "Yes [Y]"], ["partial", "Partial [P]"], ["no", "No [N]"]]) {
        const cb = document.createElement("button");
        cb.type = "button";
        cb.className = "cue-btn" + (ans.cue_hit === val ? " selected" : "");
        cb.textContent = lbl;
        cb.addEventListener("click", () => setCueHit(val));
        cr.appendChild(cb);
      }
      card.appendChild(cr);
    }

    app.appendChild(card);
    updateProgress();
  };

  document.getElementById("prevBtn").addEventListener("click", () => { cancelAdvance(); if (idx > 0) { idx--; render(); } });
  document.getElementById("nextBtn").addEventListener("click", () => { cancelAdvance(); if (idx < bank.groups.length - 1) { idx++; render(); } });
  document.getElementById("jumpBtn").addEventListener("click", () => {
    cancelAdvance();
    const u = bank.groups.findIndex(g => !isCardDone(g));
    if (u >= 0) { idx = u; render(); }
  });
  document.getElementById("exportBtn").addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(state, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = `blind_answers_${bank.seed}.json`;
    a.click(); URL.revokeObjectURL(url);
  });
  document.getElementById("copyBtn").addEventListener("click", async () => {
    const txt = JSON.stringify(state, null, 2);
    try { await navigator.clipboard.writeText(txt); document.getElementById("copyBtn").textContent = "Copied!"; setTimeout(() => { document.getElementById("copyBtn").textContent = "Copy JSON"; }, 1400); } catch (e) {}
  });
  document.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target && (e.target.tagName === "SELECT" || e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
    const k = e.key.toLowerCase();
    const grp = bank.groups[idx];
    if (k >= "1" && k <= "9") {
      const ci = Number(k) - 1;
      if (activeAudios[ci]) { stopAll(activeAudios[ci]); activeAudios[ci].currentTime = 0; activeAudios[ci].play(); }
    } else if (k === " ") {
      e.preventDefault();
      if (lastAudio) { if (lastAudio.paused) lastAudio.play(); else lastAudio.pause(); }
    } else if (k === "arrowright") {
      cancelAdvance();
      if (idx < bank.groups.length - 1) { idx++; render(); }
    } else if (k === "arrowleft") {
      cancelAdvance();
      if (idx > 0) { idx--; render(); }
    } else if (k === "t") {
      if (isPodium) setAllTied(true); else vote("Tie", true);
    } else if (isPodium && grp.bucket === "expressive" && (k === "y" || k === "p" || k === "n") && !grp.clips.some(c => c.label === k.toUpperCase())) {
      setCueHit(k === "y" ? "yes" : k === "p" ? "partial" : "no");
    } else {
      const lbl = k.toUpperCase();
      if (grp.clips.some(c => c.label === lbl)) {
        if (isPodium) {
          const cur = (state.answers[grp.id].ranks || {})[lbl];
          const next = typeof cur === "number" ? (cur < grp.clips.length ? cur + 1 : cur) : 1;
          setRank(lbl, next, true);
        } else {
          vote(lbl, true);
        }
      }
    }
  });
  render();
})();
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--key", type=pathlib.Path, required=True)
    p.add_argument("--seed", type=int, default=20261225)
    p.add_argument("--title", default="VoiceAI eval-v1 Blind Listening Room")
    p.add_argument("--ids", nargs="+", default=None, help="Optional subset of prompt IDs (e.g. sweep36).")
    p.add_argument("--quick-n", type=int, default=None, help="Optional stratified quick deck size (e.g. 24).")
    p.add_argument("--studio-mode", action="store_true", help="Enable single-card keyboard-first Studio Player.")
    p.add_argument(
        "--podium-mode",
        action="store_true",
        help="Enable Studio Podium Player (1st/2nd/3rd rank toggles allowing ties + expressive Cue Hit toggle).",
    )
    args = p.parse_args()
    key = build_blind_room(
        args.runs, args.out, args.key, seed=args.seed, title=args.title,
        include_ids=args.ids, quick_n=args.quick_n,
        studio_mode=True if (args.studio_mode or args.quick_n or args.podium_mode) else False,
        podium_mode=args.podium_mode,
    )
    ver = verify_blind_html(args.out, args.key)
    print(json.dumps({"built": str(args.out), "key": str(args.key), "bank_version": key["bank_version"], **ver}, indent=2))


if __name__ == "__main__":
    main()
