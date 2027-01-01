"""Stdlib-only offline replay of published ZONOS3-Mini-Vibrant v1.5.0 JSON results.

Runs cleanly from any fresh clone of the public repository with zero third-party
or private workspace imports:
    python repro/replay_results.py
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def check_adapter() -> None:
    sys.path.insert(0, str(ROOT))
    import tag_steer_adapter as tsa

    cal_path = ROOT / "steer_v15_wave3_cal.json"
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    inner = cal["calibrations"]
    dirs = [
        ("delivery.whisper", "[whisper] test"),
        ("delivery.irony_warm", "[irony] test"),
        ("delivery.paralinguistic", "[sigh] test"),
        ("delivery.urgent_shout", "[urgent shout] test"),
        ("expressive.61b_acting", "[dramatic pause] test"),
    ]
    spks = sorted(inner["delivery"]["by_speaker"].keys())
    pairs = 0
    bad_full = bad_inner = 0
    for spk in spks:
        for did, txt in dirs:
            s_set, short = did.split(".")
            exp = inner[s_set]["by_speaker"][spk][short]
            got_f = tsa.build_tag_steering(txt, speaker=spk, calibration=cal, enable_urgent_shout=True)["controls"][did]
            got_i = tsa.build_tag_steering(txt, speaker=spk, calibration=inner, enable_urgent_shout=True)["controls"][did]
            pairs += 1
            if abs(got_f - exp) > 1e-6:
                bad_full += 1
            if abs(got_i - exp) > 1e-6:
                bad_inner += 1
    assert pairs == 30, f"Expected 30 adapter calibration pairs, ran {pairs}"
    assert bad_full == 0 and bad_inner == 0, f"Adapter mismatches: full={bad_full}/{pairs} inner={bad_inner}/{pairs}"
    wyatt_whisper = inner["delivery"]["by_speaker"]["Wyatt_en-American_M_1"]["whisper"]
    print(
        f"Adapter {pairs}-pair check: PASS (full={bad_full}/{pairs} mismatches, "
        f"inner={bad_inner}/{pairs} mismatches, Wyatt whisper={wyatt_whisper})"
    )


def replay_public_subsets() -> None:
    sota = load("v15_wave35_sota_61b_eval.json")
    print("\n## Single-Batch Public Subsets vs 61B Teacher (teacher reference_cfg=1.35)")
    print("| Suite | Metric | Stock | V1.5-mix | 61B Teacher | V1.5 - Stock (p) |")
    print("|---|---|---:|---:|---:|---|")
    for suite, label in [("emergent_tts", "EmergentTTS (n=180, 4 voices)"), ("seed_tts_en", "Seed-TTS EN (n=200)")]:
        st = sota["sota_public"][suite]["stock"]
        vm = sota["sota_public"][suite]["v15_mix"]
        tc = sota["sota_public"][suite]["teacher_61b"]
        paired = sota["sota_public_paired"][suite]["v15_mix_minus_stock"]
        for mkey, mlabel, pkey in [
            ("wer_whisper_turbo", "WER", None),
            ("wespk_mean", "WeSpeaker", "wespk"),
            ("utmosv2_mean", "UTMOSv2", "utmosv2"),
            ("utmos22_mean", "UTMOS22", "utmos22"),
            ("audiobox_ce_mean", "Audiobox CE", "audiobox_ce"),
            ("audiobox_pq_mean", "Audiobox PQ", "audiobox_pq"),
        ]:
            if pkey and pkey in paired:
                d = paired[pkey]["mean_diff"]
                psci = paired[pkey].get("wilcoxon_p_sci")
                pstr = psci if psci else f"{paired[pkey]['wilcoxon_p']:.3g}"
                dstr = f"{d:+.4f} (p={pstr})"
            else:
                dstr = f"{vm[mkey] - st[mkey]:+.4f} (untested)"
            print(f"| {label} | {mlabel} | {st[mkey]:.4f} | {vm[mkey]:.4f} | {tc[mkey]:.4f} | {dstr} |")


def replay_whisper_paired() -> None:
    w3 = load("v15_wave3_eval.json")
    m_wh = {c["id"]: c for c in w3["real_human_20"]["v15_mix"]["clips"] if c["slot"] == "expressive_whisper"}
    s_wh = {c["id"]: c for c in w3["real_human_20"]["v15_steer"]["clips"] if c["slot"] == "expressive_whisper"}
    ids = sorted(set(m_wh) & set(s_wh))
    print(f"\n## Controlled Paired Whisper Contrast (V1.5+steer minus V1.5-mix, n={len(ids)}, 1 sentence x20)")
    print("| Metric | V1.5-mix [tag] | V1.5+steer [tag] | Paired Delta | Lower k/20 |")
    print("|---|---:|---:|---:|---:|")
    for k, lbl in [
        ("spectral_tilt_db", "Band ratio <1/1-4 kHz (dB)"),
        ("wespk", "WeSpeaker ResNet34"),
        ("utmos22", "UTMOS22"),
        ("lufs", "Integrated LUFS (dB)"),
    ]:
        ms = sum(m_wh[i][k] for i in ids) / len(ids)
        ss = sum(s_wh[i][k] for i in ids) / len(ids)
        ds = [s_wh[i][k] - m_wh[i][k] for i in ids]
        down = sum(1 for d in ds if d < 0)
        print(f"| {lbl} | {ms:+.4f} | {ss:+.4f} | {sum(ds)/len(ds):+.4f} | {down}/{len(ids)} |")


def replay_bootstrap_and_loo() -> None:
    import random

    sota = load("v15_wave35_sota_61b_eval.json")
    vmap = json.loads((ROOT / "repro" / "emergent_prompt_voices.json").read_text(encoding="utf-8"))
    voice_by_id = {row["id"]: row["voice"] for row in vmap["prompts"]}
    em = {e: sota["sota_public"]["emergent_tts"][e]["clips_by_id"] for e in ("stock", "v15_mix", "teacher_61b")}
    ids = sorted(em["stock"].keys(), key=lambda x: int(x.split("_")[1]))

    def rec_pct(sub_ids: list[str], key: str) -> float:
        ms = sum(em["stock"][i][key] for i in sub_ids) / len(sub_ids)
        mv = sum(em["v15_mix"][i][key] for i in sub_ids) / len(sub_ids)
        mt = sum(em["teacher_61b"][i][key] for i in sub_ids) / len(sub_ids)
        return 100.0 * (mv - ms) / (mt - ms)

    print("\n## Clip-Level Bootstrap (B=10,000, seed=20261227, percentile 95% CI) & Leave-One-Voice-Out")
    print("Note: each of the 4 reference-voice groups has distinct sentences; LOO cannot isolate voice from text.")
    voices = sorted(set(voice_by_id.values()))
    for key, label in [("audiobox_ce", "Audiobox CE"), ("wespk", "WeSpeaker")]:
        point = rec_pct(ids, key)
        rng = random.Random(20261227)
        reps = []
        for _ in range(10000):
            b = [rng.choice(ids) for _ in ids]
            ms = sum(em["stock"][i][key] for i in b) / len(b)
            mv = sum(em["v15_mix"][i][key] for i in b) / len(b)
            mt = sum(em["teacher_61b"][i][key] for i in b) / len(b)
            if abs(mt - ms) > 1e-9:
                reps.append(100.0 * (mv - ms) / (mt - ms))
        reps.sort()
        lo, hi = reps[250], reps[9750]
        print(f"  {label:12s} all={point:.1f}%  95% CI [{lo:.1f}%, {hi:.1f}%]")
        for dv in voices:
            sub = [i for i in ids if voice_by_id[i] != dv]
            print(f"    LOO excl {dv:24s} (n={len(sub)}): {rec_pct(sub, key):.1f}%")

    w3 = load("v15_wave3_eval.json")
    m_wh = {c["id"]: c for c in w3["real_human_20"]["v15_mix"]["clips"] if c["slot"] == "expressive_whisper"}
    s_wh = {c["id"]: c for c in w3["real_human_20"]["v15_steer"]["clips"] if c["slot"] == "expressive_whisper"}
    wids = sorted(set(m_wh) & set(s_wh))
    print("\n## Paired Whisper Bootstrap 95% CIs (B=10,000, seed=20261227, percentile)")
    for k, lbl in [
        ("spectral_tilt_db", "Band ratio (dB)"),
        ("wespk", "WeSpeaker"),
        ("utmos22", "UTMOS22"),
        ("lufs", "LUFS (dB)"),
    ]:
        ds = [s_wh[i][k] - m_wh[i][k] for i in wids]
        rng = random.Random(20261227)
        reps = sorted(sum(rng.choice(ds) for _ in ds) / len(ds) for _ in range(10000))
        print(f"  {lbl:16s} mean={sum(ds)/len(ds):+.4f}  95% CI [{reps[250]:+.4f}, {reps[9750]:+.4f}]")


def replay_podium_midranks() -> None:
    pod = load("v15_wave3_podium_unblind.json")
    engs = ["v1_teacher_61b_ceiling", "v15_steer_s1", "v1_base_stock_p3"]
    sums = {e: 0.0 for e in engs}
    oc = {e: [0, 0, 0, 0] for e in engs}  # solo, shared, tie3, below
    for _pid, row in pod["by_prompt_id"].items():
        rks = row["ranks_by_engine"]
        vals = sorted(rks[e] for e in engs)
        pmap = {
            v: sum(i + 1 for i, x in enumerate(vals) if x == v) / sum(1 for x in vals if x == v)
            for v in set(vals)
        }
        min_r = min(rks[e] for e in engs)
        winners = [e for e in engs if rks[e] == min_r]
        for e in engs:
            sums[e] += pmap[rks[e]]
            if len(winners) == 3:
                oc[e][2] += 1
            elif e in winners:
                oc[e][0 if len(winners) == 1 else 1] += 1
            else:
                oc[e][3] += 1
    print("\n## 24-Card Blind Listening Pilot (n=1 listener, cue_hit=0/10 unrated)")
    for e in engs:
        s, sh, t3, bl = oc[e]
        print(
            f"  {e:26s} solo={s} shared={sh} tie3={t3} below={bl} (top={s+sh+t3}/24)  "
            f"mean_midrank={sums[e]/len(pod['by_prompt_id']):.4f}"
        )
    p_sv = pod["pairwise"]["v1_base_stock_p3_vs_v15_steer_s1"]
    p_tv = pod["pairwise"]["v15_steer_s1_vs_v1_teacher_61b_ceiling"]
    print(f"  v15_steer_s1 vs stock:   {p_sv['wins_b']}-{p_sv['wins_a']} ({p_sv['ties']} ties, binom_p={p_sv['binom_p']:.6f})")
    print(f"  v15_steer_s1 vs teacher: {p_tv['wins_a']}-{p_tv['wins_b']} ({p_tv['ties']} ties, binom_p={p_tv['binom_p']:.6f})")


def replay_gates() -> None:
    g = load("v15_wave3_gate.json")
    print("\n## 3-Seed eval-v1 Reliability Suite (120 prompts total across 6 voices per seed)")
    passed = 0
    for rid, rd in g["eval_v1_runs"].items():
        gt = rd["gates"]
        ok = bool(rd.get("overall_passed", False))
        if ok:
            passed += 1
        vram = gt["edge_vram"]["value"]
        print(
            f"  {rid:14s} overall_passed={ok}  rtf_p50={gt['edge_rtf_p50']['value']:.2f}x  "
            f"ttfa_p50={gt['edge_ttfa_raw_p50_ms']['value']:.2f}ms  "
            f"vram_mib={vram['peak_dedicated_mib']:.1f}  spill={vram['shared_vram_spill']}"
        )
    print(f"  Combined strict gate passes: {passed}/{len(g['eval_v1_runs'])}")


def main() -> None:
    check_adapter()
    replay_public_subsets()
    replay_bootstrap_and_loo()
    replay_whisper_paired()
    if "--historical-podium" in sys.argv:
        replay_podium_midranks()
    replay_gates()


if __name__ == "__main__":
    main()
