#!/usr/bin/env python3
"""Generate release SVG figures directly from raw benchmark JSONs.

Uses only the Python standard library (zero matplotlib/third-party deps) so the
figures regenerate deterministically in <1s offline on any machine.

Outputs (under ``release/hf_v1/assets/figures/``):
  - fig1_train_val_curve.svg
  - fig2_sota_61b_recovery.svg
  - fig3_whisper_steering.svg
  - fig4_podium_blind.svg
  - fig5_edge_pareto.svg
  - fig6_raw_vs_reencoded.svg
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
OUT_DIR = (ROOT / "release" / "hf_v1" / "assets" / "figures") if (ROOT / "release" / "hf_v1").is_dir() else (ROOT / "assets" / "figures")

# Colorblind-safe Okabe-Ito + Slate palette on crisp white paper
C = {
    "bg": "#FFFFFF",
    "panel": "#F8FAFC",
    "grid": "#E2E8F0",
    "axis": "#94A3B8",
    "ink": "#0F172A",
    "ink2": "#334155",
    "muted": "#64748B",
    "slate": "#64748B",      # stock / baseline
    "blue": "#0072B2",       # v15_mix / raw
    "teal": "#009E73",       # v15_steer / pass
    "vermilion": "#D55E00",  # 61B teacher
    "amber": "#E69F00",      # highlight / export
    "purple": "#CC79A7",     # re-encoded control
    "sky": "#56B4E9",        # secondary / train raw
    "red": "#B91C1C",        # warning / fail accent
    "green_bg": "#ECFDF5",
    "amber_bg": "#FFFBEB",
    "slate_bg": "#F1F5F9",
}

FONT = "Inter, 'Segoe UI', -apple-system, BlinkMacSystemFont, Helvetica, Arial, sans-serif"
MONO = "'Cascadia Code', 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace"


def load_json(name: str) -> dict[str, Any]:
    with (RESULTS / name).open("r", encoding="utf-8") as f:
        return json.load(f)


def esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial CI using pure stdlib math."""
    if n <= 0:
        return (0.0, 1.0)

    def binom_tail_upper(p: float, k_min: int) -> float:
        return sum(math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i)) for i in range(k_min, n + 1))

    def binom_tail_lower(p: float, k_max: int) -> float:
        return sum(math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i)) for i in range(0, k_max + 1))

    if k <= 0:
        lo = 0.0
    else:
        a, b = 0.0, 1.0
        for _ in range(80):
            m = 0.5 * (a + b)
            if binom_tail_upper(m, k) < alpha / 2.0:
                a = m
            else:
                b = m
        lo = 0.5 * (a + b)

    if k >= n:
        hi = 1.0
    else:
        a, b = 0.0, 1.0
        for _ in range(80):
            m = 0.5 * (a + b)
            if binom_tail_lower(m, k) < alpha / 2.0:
                b = m
            else:
                a = m
        hi = 0.5 * (a + b)
    return (lo, hi)


class SVG:
    def __init__(self, width: int, height: int, title: str, desc: str) -> None:
        self.w = width
        self.h = height
        self.title = title
        self.desc = desc
        self.parts: list[str] = []

    def add(self, elem: str) -> None:
        self.parts.append(elem)

    def rect(
        self, x: float, y: float, w: float, h: float,
        fill: str = "none", stroke: str = "none", stroke_width: float = 1.0,
        rx: float = 0.0, opacity: float = 1.0, dash: str | None = None,
    ) -> None:
        attrs = f'x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}"'
        if stroke != "none":
            attrs += f' stroke="{stroke}" stroke-width="{stroke_width:.2f}"'
        if rx > 0:
            attrs += f' rx="{rx:.2f}"'
        if opacity < 1.0:
            attrs += f' opacity="{opacity:.3f}"'
        if dash:
            attrs += f' stroke-dasharray="{dash}"'
        self.parts.append(f"<rect {attrs}/>")

    def line(
        self, x1: float, y1: float, x2: float, y2: float,
        stroke: str = C["axis"], stroke_width: float = 1.0,
        dash: str | None = None, opacity: float = 1.0,
    ) -> None:
        attrs = (
            f'x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{stroke}" stroke-width="{stroke_width:.2f}"'
        )
        if dash:
            attrs += f' stroke-dasharray="{dash}"'
        if opacity < 1.0:
            attrs += f' opacity="{opacity:.3f}"'
        self.parts.append(f"<line {attrs}/>")

    def polyline(
        self, pts: Sequence[tuple[float, float]], stroke: str,
        stroke_width: float = 2.0, fill: str = "none",
        dash: str | None = None, opacity: float = 1.0,
    ) -> None:
        pstr = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        attrs = (
            f'points="{pstr}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{stroke_width:.2f}" stroke-linejoin="round" stroke-linecap="round"'
        )
        if dash:
            attrs += f' stroke-dasharray="{dash}"'
        if opacity < 1.0:
            attrs += f' opacity="{opacity:.3f}"'
        self.parts.append(f"<polyline {attrs}/>")

    def circle(
        self, cx: float, cy: float, r: float, fill: str,
        stroke: str = "none", stroke_width: float = 1.0, opacity: float = 1.0,
    ) -> None:
        attrs = f'cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}"'
        if stroke != "none":
            attrs += f' stroke="{stroke}" stroke-width="{stroke_width:.2f}"'
        if opacity < 1.0:
            attrs += f' opacity="{opacity:.3f}"'
        self.parts.append(f"<circle {attrs}/>")

    def text(
        self, x: float, y: float, content: str,
        size: float = 11.5, fill: str = C["ink"], weight: str = "400",
        anchor: str = "start", family: str = FONT, rotate: float | None = None,
        style: str | None = None, opacity: float = 1.0,
    ) -> None:
        attrs = (
            f'x="{x:.2f}" y="{y:.2f}" font-family="{family}" font-size="{size:.1f}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"'
        )
        if rotate is not None:
            attrs += f' transform="rotate({rotate:.1f} {x:.2f} {y:.2f})"'
        if style:
            attrs += f' font-style="{style}"'
        if opacity < 1.0:
            attrs += f' opacity="{opacity:.3f}"'
        self.parts.append(f"<text {attrs}>{esc(content)}</text>")

    def header_footer(self, title: str, subtitle: str, source: str) -> None:
        self.rect(0, 0, self.w, self.h, fill=C["bg"], stroke="#E2E8F0", stroke_width=1.0)
        self.rect(0, 0, self.w, 4, fill=C["blue"])
        self.text(32, 34, title, size=17.5, weight="700", fill=C["ink"])
        self.text(32, 54, subtitle, size=11.5, fill=C["muted"])
        self.line(32, self.h - 32, self.w - 32, self.h - 32, stroke=C["grid"], stroke_width=1.0)
        self.text(32, self.h - 14, source, size=9.8, fill=C["muted"])

    def render(self) -> str:
        body = "\n  ".join(self.parts)
        return (
            f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}" role="img" aria-labelledby="title desc">\n'
            f"  <title id=\"title\">{esc(self.title)}</title>\n"
            f"  <desc id=\"desc\">{esc(self.desc)}</desc>\n"
            f"  {body}\n"
            f"</svg>\n"
        )


def lin(val: float, d0: float, d1: float, r0: float, r1: float) -> float:
    return r0 + (val - d0) / (d1 - d0) * (r1 - r0)


def log_scale(val: float, d0: float, d1: float, r0: float, r1: float) -> float:
    return r0 + (math.log10(val) - math.log10(d0)) / (math.log10(d1) - math.log10(d0)) * (r1 - r0)


# ---------------------------------------------------------------------------
# Figure 1: Training & Validation Loss Curves + Causal Raw-vs-Reencoded Floor
# ---------------------------------------------------------------------------
def build_fig1() -> str:
    v15 = load_json("v15_train_summary.json")
    raw_ctrl = load_json("stage1_pilot_v1_train_pilot_full_muon_v1.json")
    reenc_ctrl = load_json("stage1_reencoded_control.json")["train"]

    svg = SVG(
        980, 500,
        "V1.5 Full-Muon Distillation & Causal Validation Curves",
        "Monotonic validation loss drop for V1.5-mix over 2400 steps on A100-80GB alongside 500-step causal control comparing raw direct ZAC-1 codes vs FLAC-to-ZAC-1 re-encoded codes.",
    )
    svg.header_footer(
        "Figure 1 · Full-Muon Distillation Curves & Matched Target-Space Control",
        "Raw direct ZAC-1 codes converge to 4.1066 val loss; 500-step gap is +0.360 (+0.087 at step 0).",
        (
            f"Sources: v15_train_summary.json (A100-80GB, {v15['steps']} steps, ${v15['est_a100_usd']:.2f}, "
            f"{v15['synth_examples']:,} synth + {v15['real_examples']:,} real), "
            f"stage1_pilot_v1_train_pilot_full_muon_v1.json, stage1_reencoded_control.json."
        ),
    )

    # Panel A: V1.5 (x: 68..598, y: 108..405)
    ax0, ax1, ay0, ay1 = 68.0, 598.0, 108.0, 402.0
    svg.text(ax0, 88, "A. V1.5-mix Full-Muon Training (2,400 steps, 12.0% real human)", size=12.5, weight="600", fill=C["ink"])
    svg.rect(ax0, ay0, ax1 - ax0, ay1 - ay0, fill=C["panel"], stroke=C["grid"])

    y_min, y_max = 3.4, 5.3
    for yv in (3.5, 3.8, 4.1, 4.4, 4.7, 5.0, 5.3):
        py = lin(yv, y_min, y_max, ay1, ay0)
        svg.line(ax0, py, ax1, py, stroke=C["grid"])
        svg.text(ax0 - 8, py + 4, f"{yv:.1f}", size=10.5, fill=C["muted"], anchor="end")
    for xv in (0, 600, 1200, 1800, 2400):
        px = lin(xv, 0, 2400, ax0, ax1)
        svg.line(px, ay0, px, ay1, stroke=C["grid"])
        svg.text(px, ay1 + 18, str(xv), size=10.5, fill=C["muted"], anchor="middle")
    svg.text((ax0 + ax1) / 2, ay1 + 38, "Training Step", size=11.0, fill=C["ink2"], anchor="middle")
    svg.text(22, (ay0 + ay1) / 2, "Cross-Entropy Loss", size=11.0, fill=C["ink2"], anchor="middle", rotate=-90)

    # Export markers
    for step, lbl in ((1200, "exp 1200"), (1800, "exp 1800"), (2400, "final 2400")):
        px = lin(step, 0, 2400, ax0, ax1)
        svg.line(px, ay0, px, ay1, stroke=C["amber"], stroke_width=1.2, dash="4,3", opacity=0.85)
        svg.text(px - 4, ay0 + 14, lbl, size=9.2, fill="#92400E", anchor="end", weight="600")

    v15_train_pts = [
        (lin(r["step"], 0, 2400, ax0, ax1), lin(r["train"], y_min, y_max, ay1, ay0))
        for r in v15["val_curve"] if r["train"] is not None
    ]
    v15_val_pts = [
        (lin(r["step"], 0, 2400, ax0, ax1), lin(r["val"], y_min, y_max, ay1, ay0))
        for r in v15["val_curve"]
    ]
    svg.polyline(v15_train_pts, stroke=C["sky"], stroke_width=1.6, dash="3,2", opacity=0.9)
    for px, py in v15_train_pts:
        svg.circle(px, py, 2.3, fill=C["sky"], opacity=0.85)
    svg.polyline(v15_val_pts, stroke=C["blue"], stroke_width=2.6)
    for px, py in v15_val_pts:
        svg.circle(px, py, 3.0, fill=C["blue"], stroke="#FFFFFF", stroke_width=0.9)

    # Start & end callouts
    s0 = v15["val_curve"][0]["val"]
    sf = v15["best_val"]["val"]
    svg.text(ax0 + 8, lin(s0, y_min, y_max, ay1, ay0) - 6, f"step 0: {s0:.4f}", size=10.0, fill=C["blue"], weight="600")
    svg.text(ax1 - 10, lin(sf, y_min, y_max, ay1, ay0) + 21, f"best: {sf:.4f} (−{s0 - sf:.4f})", size=10.0, fill=C["blue"], weight="700", anchor="end")

    # Legend Panel A
    svg.rect(ax0 + 188, ay0 + 26, 178, 44, fill="#FFFFFF", stroke=C["grid"], rx=4, opacity=0.94)
    svg.line(ax0 + 198, ay0 + 40, ax0 + 220, ay0 + 40, stroke=C["blue"], stroke_width=2.6)
    svg.circle(ax0 + 209, ay0 + 40, 2.8, fill=C["blue"])
    svg.text(ax0 + 227, ay0 + 44, "Validation (grouped, deduped)", size=9.8, fill=C["ink2"])
    svg.line(ax0 + 198, ay0 + 57, ax0 + 220, ay0 + 57, stroke=C["sky"], stroke_width=1.6, dash="3,2")
    svg.text(ax0 + 227, ay0 + 61, "Mini-batch Train Loss", size=9.8, fill=C["ink2"])

    # Panel B: 500-step causal control (x: 654..948, y: 108..402)
    bx0, bx1, by0, by1 = 654.0, 948.0, 108.0, 402.0
    svg.text(bx0, 88, "B. Matched Control: 500-Step Loss Floor", size=12.5, weight="600", fill=C["ink"])
    svg.rect(bx0, by0, bx1 - bx0, by1 - by0, fill=C["panel"], stroke=C["grid"])

    for yv in (3.5, 3.8, 4.1, 4.4, 4.7, 5.0, 5.3):
        py = lin(yv, y_min, y_max, by1, by0)
        svg.line(bx0, py, bx1, py, stroke=C["grid"])
        svg.text(bx0 - 6, py + 4, f"{yv:.1f}", size=9.8, fill=C["muted"], anchor="end")
    for xv in (0, 100, 200, 300, 400, 500):
        px = lin(xv, 0, 500, bx0, bx1)
        svg.line(px, by0, px, by1, stroke=C["grid"])
        svg.text(px, by1 + 18, str(xv), size=10.2, fill=C["muted"], anchor="middle")
    svg.text((bx0 + bx1) / 2, by1 + 38, "Training Step (A100-40GB matched)", size=11.0, fill=C["ink2"], anchor="middle")

    raw_pts = [
        (lin(r["step"], 0, 500, bx0, bx1), lin(r["val"], y_min, y_max, by1, by0))
        for r in raw_ctrl["val_curve"]
    ]
    ree_pts = [
        (lin(r["step"], 0, 500, bx0, bx1), lin(r["val"], y_min, y_max, by1, by0))
        for r in reenc_ctrl["val_curve"]
    ]
    svg.polyline(ree_pts, stroke=C["purple"], stroke_width=2.5, dash="6,3")
    for px, py in ree_pts:
        svg.circle(px, py, 2.8, fill=C["purple"], stroke="#FFFFFF", stroke_width=0.8)
    svg.polyline(raw_pts, stroke=C["blue"], stroke_width=2.5)
    for px, py in raw_pts:
        svg.circle(px, py, 2.8, fill=C["blue"], stroke="#FFFFFF", stroke_width=0.8)

    r_end = raw_ctrl["best_val"]["val"]
    e_end = reenc_ctrl["best_val"]["val"]
    gap = e_end - r_end
    py_r = lin(r_end, y_min, y_max, by1, by0)
    py_e = lin(e_end, y_min, y_max, by1, by0)
    svg.line(bx1 - 6, py_e, bx1 - 6, py_r, stroke=C["vermilion"], stroke_width=1.8)
    svg.text(bx1 - 12, (py_e + py_r) / 2 + 4, f"Δ +{gap:.3f}", size=10.2, fill=C["vermilion"], weight="700", anchor="end")
    svg.text(bx1 - 8, py_e - 8, f"Re-enc: {e_end:.4f}", size=9.8, fill="#9D174D", weight="600", anchor="end")
    svg.text(bx1 - 8, py_r + 16, f"Raw: {r_end:.4f}", size=9.8, fill=C["blue"], weight="600", anchor="end")
    s0_r = raw_ctrl["val_curve"][0]["val"]
    s0_e = reenc_ctrl["val_curve"][0]["val"]
    svg.text(bx0 + 8, by0 + 18, f"step 0: +{s0_e - s0_r:.4f}", size=8.9, fill=C["muted"], weight="600")

    # Legend Panel B
    svg.rect(bx0 + 106, by0 + 12, 182, 44, fill="#FFFFFF", stroke=C["grid"], rx=4, opacity=0.95)
    svg.line(bx0 + 116, by0 + 26, bx0 + 138, by0 + 26, stroke=C["purple"], stroke_width=2.4, dash="6,3")
    svg.text(bx0 + 145, by0 + 30, "FLAC → ZAC-1 re-encoded", size=9.8, fill=C["ink2"])
    svg.line(bx0 + 116, by0 + 43, bx0 + 138, by0 + 43, stroke=C["blue"], stroke_width=2.4)
    svg.text(bx0 + 145, by0 + 47, "Raw direct ZAC-1 codes", size=9.8, fill=C["ink2"])

    return svg.render()


# ---------------------------------------------------------------------------
# Figure 2: Single-Batch SOTA 61B Teacher Head-to-Head & Gap Recovery
# ---------------------------------------------------------------------------
def build_fig2() -> str:
    data = load_json("v15_wave35_sota_61b_eval.json")
    gr = data["gap_recovery_summary"]

    svg = SVG(
        1040, 580,
        "Single-Batch Head-to-Head vs 61B Teacher on Public Benchmarks",
        "EmergentTTS-Eval (n=180/engine) and Seed-TTS-eval EN (n=200/engine) scored in a single Modal L4 batch across Stock Mini, V1.5-mix, and 61B Teacher.",
    )
    svg.header_footer(
        "Figure 2 · Single-Batch Head-to-Head vs ZONOS3 61B Teacher on Public Prompt Subsets",
        "1,140 clips scored together on Modal L4 (0 nulls). Zoomed dot tracks (scale shown per panel; not zero-based).",
        (
            f"Source: v15_wave35_sota_61b_eval.json (Modal L4, {data['elapsed_s']:.1f} s, ${data['est_l4_usd']:.4f}). "
            "†61B ran reference_cfg=1.35 across all 380 prompts. "
            "PQ ratio omitted (teacher−stock Δ=+0.0236, p=0.212 n.s.)."
        ),
    )

    metrics = [
        ("wer_whisper_turbo", "WER ↓", ".4f", True),
        ("wespk", "WeSpk ↑", ".4f", False),
        ("utmosv2", "UTMOSv2 ↑", ".4f", False),
        ("utmos22", "UTMOS22 ↑", ".4f", False),
        ("audiobox_ce", "Audiobox CE ↑", ".4f", False),
        ("audiobox_pq", "Audiobox PQ ↑", ".4f", False),
    ]
    engines = [
        ("stock", "Stock Mini (886M/100M)", C["slate"]),
        ("v15_mix", "V1.5-mix (633 MiB)", C["blue"]),
        ("teacher_61b", "61B/3.9B Teacher†", C["vermilion"]),
    ]

    # Top legend strip
    lx = 32.0
    for _, label, col in engines:
        svg.circle(lx + 6, 76, 5.2, fill=col)
        svg.text(lx + 16, 80, label, size=10.8, fill=C["ink2"], weight="600")
        lx += 168.0
    svg.rect(558, 65, 450, 22, fill=C["slate_bg"], stroke=C["grid"], rx=4)
    svg.text(
        783, 80,
        "Badge: % of 61B gap recovered (omitted if no 61B gain or Δ n.s./tiny)",
        size=9.5, fill=C["ink2"], anchor="middle",
    )

    suites = [
        ("emergent_tts", "EmergentTTS-Eval (n=180 / engine, 4 studio ref voices)†", 108.0),
        ("seed_tts_en", "Seed-TTS-eval EN sample (n=200 / engine, Common Voice refs)†", 332.0),
    ]

    pw = 152.0
    ph = 154.0
    pgap = 12.0
    x_start = 36.0

    for s_key, s_title, y_top in suites:
        svg.text(x_start, y_top, s_title, size=12.2, weight="700", fill=C["ink"])
        py0 = y_top + 12.0
        py1 = py0 + ph
        for idx, (m_key, m_label, fmt, lower_better) in enumerate(metrics):
            px0 = x_start + idx * (pw + pgap)
            px1 = px0 + pw
            row = gr[s_key][m_key]
            vals = [row["stock"], row["v15_mix"], row["teacher_61b"]]
            vmin, vmax = min(vals), max(vals)
            span = max(vmax - vmin, 0.015 if m_key == "wer_whisper_turbo" else 0.05)
            pad_lo = vmin - 0.15 * span
            pad_hi = vmax + 0.15 * span
            if lower_better:
                pad_lo = max(0.0, pad_lo)

            svg.rect(px0, py0, pw, ph, fill=C["panel"], stroke=C["grid"], rx=4)
            svg.text(px0 + 8, py0 + 17, m_label, size=10.6, weight="700", fill=C["ink"])

            # Gap recovery badge (omit untested WER ratio to match Table 6)
            pct = row["gap_recovery_pct"]
            unstable_pq = (s_key == "emergent_tts" and m_key == "audiobox_pq")
            untested_wer = (m_key == "wer_whisper_turbo" and s_key == "emergent_tts")
            if pct is not None and not unstable_pq and not untested_wer:
                b_text = f"{pct:.1f}% rec."
                b_fill = C["green_bg"] if pct >= 35.0 else C["amber_bg"]
                b_ink = "#065F46" if pct >= 35.0 else "#92400E"
                b_stroke = "#A7F3D0" if pct >= 35.0 else "#FDE68A"
                svg.rect(px1 - 68, py0 + 5, 62, 17, fill=b_fill, stroke=b_stroke, rx=3)
                svg.text(px1 - 37, py0 + 17, b_text, size=8.6, weight="700", fill=b_ink, anchor="middle")
            else:
                svg.rect(px1 - 72, py0 + 5, 66, 17, fill=C["slate_bg"], stroke=C["grid"], rx=3)
                if untested_wer:
                    txt = "untested"
                elif unstable_pq:
                    txt = "n/a (Δ n.s.)"
                elif row["status"] == "omitted_teacher_not_improving":
                    txt = "no 61B gain"
                else:
                    txt = "Δ<0.02"
                svg.text(px1 - 39, py0 + 17, txt, size=8.1, fill=C["muted"], anchor="middle")

            # Zero-free dot/lollipop markers on explicit range track
            trk_x0 = px0 + 12.0
            trk_x1 = px1 - 56.0
            bar_top = py0 + 40.0
            bar_step = 32.0
            for e_i, (e_key, _, e_col) in enumerate(engines):
                val = row[e_key]
                yc = bar_top + e_i * bar_step
                # Range track across zoomed panel domain
                svg.line(trk_x0, yc, trk_x1, yc, stroke=C["grid"], stroke_width=2.0)
                x_pt = lin(val, pad_lo, pad_hi, trk_x0, trk_x1)
                svg.circle(x_pt, yc, 4.8, fill=e_col, stroke="#FFFFFF", stroke_width=1.1)
                vstr = f"{val:{fmt}}"
                svg.text(px1 - 6, yc + 3.5, vstr, size=9.1, fill=e_col if e_key != "stock" else C["ink2"],
                         weight="700" if e_key == "v15_mix" else "600", anchor="end", family=MONO)

            # Explicit zoomed axis ticks + labels
            svg.line(trk_x0, py1 - 24, trk_x1, py1 - 24, stroke=C["axis"], stroke_width=0.9)
            svg.line(trk_x0, py1 - 27, trk_x0, py1 - 21, stroke=C["axis"], stroke_width=0.9)
            svg.line(trk_x1, py1 - 27, trk_x1, py1 - 21, stroke=C["axis"], stroke_width=0.9)
            svg.text(trk_x0, py1 - 12, f"{pad_lo:.3f}" if m_key == "wer_whisper_turbo" else f"{pad_lo:.2f}",
                     size=7.6, fill=C["muted"], anchor="start", family=MONO)
            svg.text(trk_x1, py1 - 12, f"{pad_hi:.3f}" if m_key == "wer_whisper_turbo" else f"{pad_hi:.2f}",
                     size=7.6, fill=C["muted"], anchor="end", family=MONO)
            svg.text(px0 + pw / 2, py1 - 2, "stock · v15 · 61B (zoomed)", size=7.8, fill=C["muted"], anchor="middle")

    return svg.render()


# ---------------------------------------------------------------------------
# Figure 3: Whisper Spectral-Tilt Collapse & 3-Seed LUFS-Paradox Diagnostics
# ---------------------------------------------------------------------------
def build_fig3() -> str:
    w3 = load_json("v15_wave3_eval.json")
    gate = load_json("v15_wave3_gate.json")
    steer = load_json("steer_v15_report.json")

    svg = SVG(
        980, 520,
        "Zero-Shot Whisper Steering & K-Weighted LUFS Diagnostics",
        "Band-ratio (<1 vs 1-4 kHz) shift on 20 unseen real human LibriSpeech speakers (1 tagged whisper sentence; Stock received plain text) and per-voice 3-seed whisper scatter.",
    )
    svg.header_footer(
        "Figure 3 · steer_v15.gguf (L9.attn) Whisper Band-Ratio Shift & Per-Voice Diagnostics",
        "Paired steered vs unsteered whisper band-ratio shift: −8.74 dB (WeSpk −0.225 in 19/20); Stock received plain text (1 sentence).",
        (
            f"Sources: v15_wave3_eval.json (real_human_20, n=20 unseen spk/slot), v15_wave3_gate.json (3 seeds × 5 voices), "
            f"steer_v15_report.json (whisper L2={steer['directions']['delivery.whisper']['l2_norm']:.4f}, "
            f"split-half cos={steer['directions']['delivery.whisper']['split_half_speaker_cos']:.4f})."
        ),
    )

    # Panel A: real_human_20 Neutral vs Whisper Spectral Tilt (x: 68..470, y: 108..400)
    ax0, ax1, ay0, ay1 = 68.0, 470.0, 108.0, 400.0
    svg.text(ax0, 88, "A. Zero-Shot real_human_20 Spectral Tilt (n=20 unseen spk)", size=12.2, weight="600", fill=C["ink"])
    svg.rect(ax0, ay0, ax1 - ax0, ay1 - ay0, fill=C["panel"], stroke=C["grid"])

    t_min, t_max = -8.0, 18.0
    for tv in (-5, 0, 5, 10, 15):
        py = lin(tv, t_min, t_max, ay1, ay0)
        svg.line(ax0, py, ax1, py, stroke=C["axis"] if tv == 0 else C["grid"],
                 stroke_width=1.2 if tv == 0 else 1.0, dash="3,2" if tv == 0 else None)
        svg.text(ax0 - 8, py + 4, f"{tv:+d}", size=10.2, fill=C["muted"], anchor="end")
    svg.text(22, (ay0 + ay1) / 2, "Band ratio <1 / 1–4 kHz (dB, lower = brighter)", size=10.2, fill=C["ink2"], anchor="middle", rotate=-90)

    rh_engines = [
        ("stock", "Stock (plain text)", C["slate"]),
        ("v15_mix", "V1.5-mix [tag]", C["blue"]),
        ("v15_steer", "V1.5 + steer [tag]", C["teal"]),
    ]
    grp_w = (ax1 - ax0) / 3.0
    for i, (ek, elabel, ecol) in enumerate(rh_engines):
        cx = ax0 + grp_w * (i + 0.5)
        neu = w3["real_human_20"][ek]["by_slot"]["neutral"]["spectral_tilt_db"]
        wh = w3["real_human_20"][ek]["by_slot"]["expressive_whisper"]["spectral_tilt_db"]
        wh_wesp = w3["real_human_20"][ek]["by_slot"]["expressive_whisper"]["wespk"]
        dt = wh - neu
        py_n = lin(neu, t_min, t_max, ay1, ay0)
        py_w = lin(wh, t_min, t_max, ay1, ay0)

        # Connecting drop arrow
        svg.line(cx, py_n, cx, py_w, stroke=ecol, stroke_width=3.5, opacity=0.75)
        svg.circle(cx, py_n, 6.5, fill="#FFFFFF", stroke=ecol, stroke_width=2.6)
        svg.circle(cx, py_w, 7.0, fill=ecol, stroke="#FFFFFF", stroke_width=1.4)

        svg.text(cx + 12, py_n + 4, f"{neu:.1f}", size=9.6, fill=C["ink2"], weight="600")
        svg.text(cx + 12, py_w + 4, f"{wh:.1f}", size=9.8, fill=ecol, weight="700")
        svg.text(cx - 12, (py_n + py_w) / 2 + 3, f"Δ{dt:.1f}", size=9.6, fill=ecol, weight="700", anchor="end")
        svg.text(cx, ay1 + 18, elabel, size=10.6, fill=C["ink"], weight="600", anchor="middle")
        svg.text(cx, ay1 + 33, f"wh. WeSpk {wh_wesp:.3f}", size=9.1, fill=C["muted"], anchor="middle")

    # Panel A legend
    svg.rect(ax0 + 12, ay1 - 54, 152, 42, fill="#FFFFFF", stroke=C["grid"], rx=4, opacity=0.95)
    svg.circle(ax0 + 26, ay1 - 39, 5.0, fill="#FFFFFF", stroke=C["ink2"], stroke_width=2.0)
    svg.text(ax0 + 38, ay1 - 35, "Neutral slot mean", size=9.5, fill=C["ink2"])
    svg.circle(ax0 + 26, ay1 - 22, 5.2, fill=C["ink2"])
    svg.text(ax0 + 38, ay1 - 18, "Whisper slot mean", size=9.5, fill=C["ink2"])

    # Panel B: 3-seed eval-v1 per-voice whisper scatter (Δtilt vs ΔLUFS)
    bx0, bx1, by0, by1 = 548.0, 946.0, 108.0, 400.0
    svg.text(bx0, 88, "B. Whisper Scatter (3 seeds × 5 voices)", size=12.2, weight="600", fill=C["ink"])
    svg.rect(bx0, by0, bx1 - bx0, by1 - by0, fill=C["panel"], stroke=C["grid"])

    dx0, dx1 = -27.0, 2.0     # Δtilt dB (x)
    dy0, dy1 = -21.0, 4.0     # ΔLUFS dB (y)

    # Shaded locked LUFS <= -8 dB pass region
    y_lufs8 = lin(-8.0, dy0, dy1, by1, by0)
    svg.rect(bx0, y_lufs8, bx1 - bx0, by1 - y_lufs8, fill=C["teal"], opacity=0.10)
    svg.line(bx0, y_lufs8, bx1, y_lufs8, stroke=C["teal"], stroke_width=1.4, dash="5,3")
    svg.text(bx1 - 6, y_lufs8 - 5, "locked ΔLUFS ≤ −8 dB", size=9.1, fill="#065F46", anchor="end", weight="600")

    # Shaded acoustic Δtilt <= -12 dB region
    x_tilt12 = lin(-12.0, dx0, dx1, bx0, bx1)
    svg.rect(bx0, by0, x_tilt12 - bx0, by1 - by0, fill=C["blue"], opacity=0.06)
    svg.line(x_tilt12, by0, x_tilt12, by1, stroke=C["blue"], stroke_width=1.2, dash="5,3")
    svg.text(x_tilt12 + 4, by0 + 14, "Δtilt ≤ −12 dB", size=9.0, fill=C["blue"], weight="600")

    for xv in (-25, -20, -15, -10, -5, 0):
        px = lin(xv, dx0, dx1, bx0, bx1)
        svg.line(px, by0, px, by1, stroke=C["grid"], opacity=0.8)
        svg.text(px, by1 + 17, f"{xv:+d}" if xv != 0 else "0", size=9.8, fill=C["muted"], anchor="middle")
    for yv in (-20, -15, -10, -5, 0):
        py = lin(yv, dy0, dy1, by1, by0)
        svg.line(bx0, py, bx1, py, stroke=C["grid"], opacity=0.8)
        svg.text(bx0 - 6, py + 4, f"{yv:+d}" if yv != 0 else "0", size=9.8, fill=C["muted"], anchor="end")
    svg.text((bx0 + bx1) / 2, by1 + 36, "Δ Spectral Tilt vs Voice Neutral (dB)", size=10.8, fill=C["ink2"], anchor="middle")
    svg.text(bx0 - 40, (by0 + by1) / 2, "Δ K-weighted LUFS (dB)", size=10.6, fill=C["ink2"], anchor="middle", rotate=-90)

    voice_colors = {
        "Savannah": C["vermilion"],
        "Imogen": C["purple"],
        "Cillian": C["blue"],
        "Wyatt": C["amber"],
        "Rupert": C["teal"],
    }
    seed_label = {"v15_steer_s1": "s1", "v15_steer_s2": "s2", "v15_steer_s3": "s3"}
    for run_id, rd in gate["eval_v1_runs"].items():
        st = seed_label.get(run_id, run_id)
        for pid, rec in rd["whisper_by_id"].items():
            v = rec["voice"]
            dt = rec["delta_tilt_vs_voice_neutral"]
            dl = rec["delta_lufs_vs_voice_neutral"]
            px = lin(dt, dx0, dx1, bx0, bx1)
            py = lin(dl, dy0, dy1, by1, by0)
            col = voice_colors[v]
            wer_fail = rec["wer_whisper"] > 0.12
            svg.circle(px, py, 6.2, fill="#FFFFFF" if wer_fail else col, stroke=col, stroke_width=2.0)
            if wer_fail:
                if v == "Savannah":
                    svg.text(px - 9, py - 4, f"{st} (WER {rec['wer_whisper']:.2f})", size=8.0, fill=C["red"], weight="600", anchor="end")
                else:
                    svg.text(px - 9, py + 4, f"{st} (WER {rec['wer_whisper']:.2f})", size=8.0, fill=C["red"], weight="600", anchor="end")
            else:
                svg.text(px + 7, py + 3, st, size=8.0, fill=C["ink2"])

    # Panel B voice legend
    ly = by0 + 16
    svg.rect(bx1 - 102, by0 + 6, 95, 98, fill="#FFFFFF", stroke=C["grid"], rx=4, opacity=0.94)
    for v, col in voice_colors.items():
        svg.circle(bx1 - 90, ly + 4, 4.5, fill=col)
        svg.text(bx1 - 80, ly + 8, v, size=9.2, fill=C["ink2"], weight="600")
        ly += 15.5
    svg.text(bx1 - 94, ly + 10, "○ = WER > 0.12", size=8.2, fill=C["red"])

    # Small bottom takeaway banner
    svg.rect(68, 444, 878, 34, fill=C["amber_bg"], stroke="#FDE68A", rx=4)
    svg.text(
        507, 465,
        "Confound: Stock got plain text (no [whisper] tag); 1 sentence repeated ×20. Paired steered vs unsteered: band ratio −8.74 dB, WeSpk −0.225 (19/20), UTMOS22 −1.259, LUFS +0.20 dB.",
        size=8.9, fill="#78350F", anchor="middle", weight="500",
    )

    return svg.render()


# ---------------------------------------------------------------------------
# Figure 4: 24-Card Blind Listening Pilot (n=24 cards, n=1 author-rater)
# ---------------------------------------------------------------------------
def build_fig4() -> str:
    p = load_json("v15_wave3_podium_unblind.json")

    svg = SVG(
        980, 520,
        "24-Card Blind Listening Pilot (n=1 listener)",
        "Rank distributions, pairwise decisive win-rates with Clopper-Pearson 95% CIs, and per-bucket mean ranks comparing Stock Mini, V1.5+steer (s1), and 61B Teacher.",
    )
    svg.header_footer(
        "Figure 4 · 24-Card Blind Listening Pilot (v15_steer_s1 vs Stock & 61B Teacher)",
        "V1.5+steer beats Stock 13–2 (p=0.0074); vs 61B Teacher inconclusive (6–7, 11 ties, p=1.00; n=1, CI [0.19, 0.75]).",
        (
            f"Source: v15_wave3_podium_unblind.json (seed={p['seed']}, n={p['n_answered']}/{p['n_groups']} answered, "
            "single author-rater, exact two-sided Clopper-Pearson 95% CIs on decisive pairs)."
        ),
    )

    # Single-rater caveat banner
    svg.rect(32, 68, 916, 26, fill=C["amber_bg"], stroke="#FDE68A", rx=4)
    svg.text(
        490, 85,
        f"⚠ Limitation: single author-rater (n=1 listener, n=24 cards) · Expressive Cue Hit? unrated ({p['cue_hit']['counts']['unrated']}/{p['cue_hit']['n_expressive_total']} expressive cards) · Multi-rater HF Space included in release.",
        size=9.7, fill="#92400E", anchor="middle", weight="600",
    )

    # Panel A: Mutually exclusive outcome breakdown (24 cards; ties resolved from by_prompt_id)
    svg.text(32, 122, "A. Podium Outcome Breakdown (24 cards; mutually exclusive)", size=12.0, weight="600", fill=C["ink"])
    order = [
        ("v1_teacher_61b_ceiling", "61B Teacher", C["vermilion"]),
        ("v15_steer_s1", "V1.5 + steer (s1)", C["teal"]),
        ("v1_base_stock_p3", "Stock Mini", C["slate"]),
    ]
    # Compute conventional midranks + mutually exclusive 4-category breakdown directly from by_prompt_id
    mid_by_engine: dict[str, list[float]] = {ek: [] for ek, _, _ in order}
    mid_by_bucket: dict[str, dict[str, list[float]]] = {}
    outcome_counts: dict[str, dict[str, int]] = {
        ek: {"solo": 0, "shared": 0, "tie3": 0, "below": 0} for ek, _, _ in order
    }
    for _pid, _row in p["by_prompt_id"].items():
        _rks = _row["ranks_by_engine"]
        _bkt = _row["bucket"]
        mid_by_bucket.setdefault(_bkt, {ek: [] for ek, _, _ in order})
        _vals = sorted(_rks[ek] for ek, _, _ in order)
        _pmap = {
            v: sum(pos + 1 for pos, x in enumerate(_vals) if x == v) / sum(1 for x in _vals if x == v)
            for v in set(_vals)
        }
        _min_r = min(_rks[ek] for ek, _, _ in order)
        _winners = [ek for ek, _, _ in order if _rks[ek] == _min_r]
        for ek, _, _ in order:
            _mr = _pmap[_rks[ek]]
            mid_by_engine[ek].append(_mr)
            mid_by_bucket[_bkt][ek].append(_mr)
            if len(_winners) == 3:
                outcome_counts[ek]["tie3"] += 1
            elif ek in _winners:
                outcome_counts[ek]["solo" if len(_winners) == 1 else "shared"] += 1
            else:
                outcome_counts[ek]["below"] += 1

    seg_specs = [
        ("solo", "Solo 1st", "#009E73"),
        ("shared", "Shared 1st", "#56B4E9"),
        ("tie3", "3-way tie", "#E69F00"),
        ("below", "Below top", "#94A3B8"),
    ]
    bx0, bw = 152.0, 212.0
    for i, (ek, elabel, ecol) in enumerate(order):
        y = 142.0 + i * 44.0
        oc = outcome_counts[ek]
        mid_mean = sum(mid_by_engine[ek]) / len(mid_by_engine[ek])
        top_n = oc["solo"] + oc["shared"] + oc["tie3"]
        svg.text(142, y + 19, elabel, size=10.8, weight="700", fill=ecol, anchor="end")
        cur = bx0
        for sk, _slbl, scol in seg_specs:
            cnt = oc[sk]
            if cnt <= 0:
                continue
            seg_w = cnt / 24.0 * bw
            svg.rect(cur, y + 2, seg_w, 24, fill=scol, stroke="#FFFFFF", stroke_width=1.2)
            if seg_w >= 16:
                svg.text(cur + seg_w / 2, y + 18, f"{cnt}", size=9.8, fill="#FFFFFF", weight="700", anchor="middle")
            cur += seg_w
        svg.text(bx0 + bw + 7, y + 12, f"top {top_n}/24", size=8.9, fill=C["ink"], weight="700")
        svg.text(bx0 + bw + 7, y + 24, f"midrank {mid_mean:.2f}", size=8.9, fill=C["muted"], weight="600")

    # Legend for Panel A (4 swatches)
    lx = 118.0
    for _sk, slbl, scol in seg_specs:
        svg.rect(lx, 276, 11, 11, fill=scol, rx=2)
        svg.text(lx + 15, 285.5, slbl, size=9.0, fill=C["ink2"])
        lx += 78.0 if _sk != "shared" else 88.0

    # Panel B: Pairwise Decisive Win-Rate with Clopper-Pearson 95% CIs
    px0, px1, py0, py1 = 626.0, 944.0, 140.0, 274.0
    svg.text(508, 122, "B. Pairwise Win Rate (decisive pairs, 95% CP CI)", size=12.0, weight="600", fill=C["ink"])
    svg.rect(px0, py0, px1 - px0, py1 - py0, fill=C["panel"], stroke=C["grid"])

    for xv in (0.0, 0.25, 0.5, 0.75, 1.0):
        px = lin(xv, 0.0, 1.0, px0, px1)
        svg.line(px, py0, px, py1, stroke=C["vermilion"] if xv == 0.5 else C["grid"],
                 stroke_width=1.3 if xv == 0.5 else 1.0, dash="4,3" if xv == 0.5 else None)
        svg.text(px, py1 + 16, f"{int(xv * 100)}%", size=9.5, fill=C["muted"], anchor="middle")

    comparisons = [
        ("v15_steer_s1 vs Stock", p["pairwise"]["v1_base_stock_p3_vs_v15_steer_s1"], True, C["teal"]),
        ("61B vs Stock", p["pairwise"]["v1_base_stock_p3_vs_v1_teacher_61b_ceiling"], True, C["vermilion"]),
        ("V1.5+steer vs 61B", p["pairwise"]["v15_steer_s1_vs_v1_teacher_61b_ceiling"], False, C["blue"]),
    ]
    for i, (label, pw, flip, col) in enumerate(comparisons):
        yc = py0 + 28.0 + i * 39.0
        w = pw["wins_b"] if flip else pw["wins_a"]
        l = pw["wins_a"] if flip else pw["wins_b"]
        t = pw["ties"]
        n_dec = pw["n_decisive"]
        rate = w / n_dec
        lo, hi = clopper_pearson_ci(w, n_dec)
        x_lo, x_hi, x_pt = lin(lo, 0, 1, px0, px1), lin(hi, 0, 1, px0, px1), lin(rate, 0, 1, px0, px1)
        svg.line(x_lo, yc, x_hi, yc, stroke=col, stroke_width=2.6)
        svg.line(x_lo, yc - 5, x_lo, yc + 5, stroke=col, stroke_width=2.0)
        svg.line(x_hi, yc - 5, x_hi, yc + 5, stroke=col, stroke_width=2.0)
        svg.circle(x_pt, yc, 5.5, fill=col, stroke="#FFFFFF", stroke_width=1.2)
        svg.text(px0 - 6, yc - 1, label, size=9.4, fill=C["ink"], weight="600", anchor="end")
        svg.text(px0 - 6, yc + 11, f"{w}–{l} ({t}t), p={pw['binom_p']:.4f}", size=8.4, fill=C["muted"], anchor="end")
        ci_lbl = f"{rate:.0%} [{lo:.2f}, {hi:.2f}]"
        tx = x_pt if 0.25 < rate < 0.72 else (px1 - 4 if rate >= 0.72 else px0 + 4)
        anc = "middle" if 0.25 < rate < 0.72 else ("end" if rate >= 0.72 else "start")
        svg.text(tx, yc - 10, ci_lbl, size=8.5, fill=col, weight="700", anchor=anc)

    # Panel C: Per-bucket mean midrank matrix strip (y: 318..466)
    svg.text(32, 318, "C. Mean Midrank by Prompt Bucket (1.0 = unanimous 1st, 3.0 = unanimous 3rd; ties split)", size=12.0, weight="600", fill=C["ink"])
    buckets = ["expressive", "short_ack", "neutral", "literal_negative", "adversarial"]
    tx0, ty0 = 175.0, 336.0
    col_w = 152.0
    row_h = 34.0
    for j, b in enumerate(buckets):
        nb = p["by_bucket"][b]["n_answered"]
        svg.text(tx0 + j * col_w + col_w / 2, ty0 + 12, f"{b} (n={nb})", size=10.0, weight="700", fill=C["ink2"], anchor="middle")
    for i, (ek, elabel, ecol) in enumerate(order):
        ry = ty0 + 22.0 + i * row_h
        svg.text(165, ry + 20, elabel, size=10.6, weight="700", fill=ecol, anchor="end")
        for j, b in enumerate(buckets):
            mr = sum(mid_by_bucket[b][ek]) / len(mid_by_bucket[b][ek])
            # Heatmap tint: 1.0 green -> 3.0 muted slate
            t = max(0.0, min(1.0, (mr - 1.0) / 2.0))
            bg = "#D1FAE5" if t < 0.2 else ("#ECFDF5" if t < 0.4 else ("#FEF3C7" if t < 0.65 else "#E2E8F0"))
            svg.rect(tx0 + j * col_w + 3, ry + 2, col_w - 6, row_h - 6, fill=bg, stroke="#FFFFFF", rx=4)
            svg.text(tx0 + j * col_w + col_w / 2, ry + 20, f"{mr:.2f}", size=10.8, weight="700", fill=C["ink"], anchor="middle", family=MONO)

    return svg.render()


# ---------------------------------------------------------------------------
# Figure 5: Local Laptop Edge Pareto Frontier
# ---------------------------------------------------------------------------
def build_fig5() -> str:
    gate = load_json("v15_wave3_gate.json")
    vab = load_json("wave35_vram_ab.json")
    r5 = load_json("r5_challenger_bakeoff.json")

    svg = SVG(
        980, 520,
        "Local Laptop Edge Speed / Latency Pareto Frontier",
        "Measured RTF p50 vs raw TTFA p50 (log scale) across ZONOS3-Mini-Vibrant (+steer), stock ZONOS3-Mini, and competing local TTS engines on RTX 3050 4GB + i5-11400H.",
    )
    svg.header_footer(
        "Figure 5 · Laptop Edge Speed / Latency Pareto (RTX 3050 4 GB · i5-11400H · 32 GB RAM)",
        "Bubble area scales with peak RSS (MiB). s1–s3: eval-v1 (n=120); stock/tuned/other: sweep36 (n=36).",
        "Sources: v15_wave3_gate.json (eval-v1, n=120), wave35_vram_ab.json (sweep36, n=36), r5_challenger_bakeoff.json (sweep36, n=36).",
    )

    px0, px1, py0, py1 = 76.0, 940.0, 92.0, 412.0
    svg.rect(px0, py0, px1 - px0, py1 - py0, fill=C["panel"], stroke=C["grid"])

    x_min, x_max = 0.14, 1.62
    y_min, y_max = 80.0, 3200.0

    # Target zone
    tx1 = lin(0.30, x_min, x_max, px0, px1)
    ty0 = log_scale(160.0, y_min, y_max, py1, py0)
    svg.rect(px0, ty0, tx1 - px0, py1 - ty0, fill=C["teal"], opacity=0.11)
    svg.line(tx1, ty0, tx1, py1, stroke=C["teal"], stroke_width=1.4, dash="4,3")
    svg.line(px0, ty0, tx1, ty0, stroke=C["teal"], stroke_width=1.4, dash="4,3")
    svg.text(px0 + 6, py1 - 8, "Target: ≤0.30×, ≤160ms", size=8.6, fill="#065F46", weight="700")

    for xv in (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6):
        px = lin(xv, x_min, x_max, px0, px1)
        svg.line(px, py0, px, py1, stroke=C["grid"])
        svg.text(px, py1 + 18, f"{xv:.1f}×", size=10.2, fill=C["muted"], anchor="middle")
    for yv in (100, 160, 250, 500, 1000, 2000):
        py = log_scale(yv, y_min, y_max, py1, py0)
        svg.line(px0, py, px1, py, stroke=C["grid"])
        svg.text(px0 - 8, py + 4, f"{yv}", size=10.2, fill=C["muted"], anchor="end")

    svg.text((px0 + px1) / 2, py1 + 39, "RTF p50 (lower = faster; 1.0× = real-time)", size=11.0, fill=C["ink2"], anchor="middle")
    svg.text(24, (py0 + py1) / 2, "Raw TTFA p50 (ms, log scale)", size=11.0, fill=C["ink2"], anchor="middle", rotate=-90)

    # (rtf, ttfa, rss, label, color, lx, ly, anchor) with clean leader lines for clustered points
    points: list[tuple[float, float, float, str, str, float, float, str]] = []
    v_s1 = gate["eval_v1_runs"]["v15_steer_s1"]["gates"]
    v_s2 = gate["eval_v1_runs"]["v15_steer_s2"]["gates"]
    v_s3 = gate["eval_v1_runs"]["v15_steer_s3"]["gates"]
    a0 = vab["arms"]["no_stream_reuse_0"]
    a1 = vab["arms"]["no_stream_reuse_1"]
    r5_map = {r["run_id"]: r for r in r5["runs"]}

    # Place clustered ZONOS3 labels on a clean vertical stack to the right of the target zone
    cluster = [
        (v_s1["edge_rtf_p50"]["value"], v_s1["edge_ttfa_raw_p50_ms"]["value"], v_s1["edge_peak_rss_mib"]["value"],
         "V1.5+steer s1 (n=120, 479 MiB)", C["teal"], 236, 240, "start"),
        (a0["rtf_p50"], a0["ttfa_raw_p50_ms"], a0["peak_rss_mib"],
         "V1.5+steer sw36 reuse=0 (673 MiB)", C["blue"], 236, 260, "start"),
        (a1["rtf_p50"], a1["ttfa_raw_p50_ms"], a1["peak_rss_mib"],
         "V1.5+steer sw36 reuse=1 (673 MiB)", C["blue"], 236, 280, "start"),
        (v_s2["edge_rtf_p50"]["value"], v_s2["edge_ttfa_raw_p50_ms"]["value"], v_s2["edge_peak_rss_mib"]["value"],
         "V1.5+steer s2 (n=120, 357 MiB)", C["teal"], 236, 300, "start"),
        (v_s3["edge_rtf_p50"]["value"], v_s3["edge_ttfa_raw_p50_ms"]["value"], v_s3["edge_peak_rss_mib"]["value"],
         "V1.5+steer s3 (n=120, 582 MiB)", C["teal"], 236, 320, "start"),
        (r5_map["r4_tuned_gpu"]["rtf_p50"], r5_map["r4_tuned_gpu"]["ttfa_raw_p50_ms"], r5_map["r4_tuned_gpu"]["peak_rss_mib"],
         "Tuned zonos3-lean (sw36)", C["slate"], 236, 345, "start"),
        (r5_map["r4_stock_gpu"]["rtf_p50"], r5_map["r4_stock_gpu"]["ttfa_raw_p50_ms"], r5_map["r4_stock_gpu"]["peak_rss_mib"],
         "Stock zonos3-lean (sw36)", C["slate"], 236, 368, "start"),
    ]
    points.extend(cluster)

    for rid, lbl, col, ldx, ldy, anc in [
        ("r5_ming3_q8_icl_modeB_sw36", "Ming3 Q8 ICL (2,215 MiB VRAM)", C["vermilion"], 14, -12, "start"),
        ("r5_lure_turbo_modeB_sw36", "Lure Turbo mB (2,819 MiB VRAM)", C["purple"], 0, -24, "middle"),
        ("r5_lure_turbo_modeA_sw36", "Lure Turbo mA", C["purple"], 0, 29, "middle"),
        ("r5_supertonic3_cpu_sw36", "Supertonic3 CPU", C["amber"], 14, 4, "start"),
        ("r5_tinyspeech_cpu_sw36", "TinySpeech CPU (stalls=273)", C["vermilion"], -12, 4, "end"),
    ]:
        row = r5_map[rid]
        px = lin(row["rtf_p50"], x_min, x_max, px0, px1)
        py = log_scale(row["ttfa_raw_p50_ms"], y_min, y_max, py1, py0)
        points.append((row["rtf_p50"], row["ttfa_raw_p50_ms"], row["peak_rss_mib"], lbl, col, px + ldx, py + ldy, anc))

    # Draw subtle leader lines for the cluster stack first
    for rtf, ttfa, rss, lbl, col, lx, ly, anc in cluster:
        px = lin(rtf, x_min, x_max, px0, px1)
        py = log_scale(ttfa, y_min, y_max, py1, py0)
        svg.line(px, py, lx - 5, ly - 3, stroke=col, stroke_width=0.9, opacity=0.55)

    for rtf, ttfa, rss, lbl, col, lx, ly, anc in points:
        px = lin(rtf, x_min, x_max, px0, px1)
        py = log_scale(ttfa, y_min, y_max, py1, py0)
        rad = max(5.5, min(17.0, math.sqrt(rss) * 0.34))
        svg.circle(px, py, rad, fill=col, stroke="#FFFFFF", stroke_width=1.4, opacity=0.82)
        svg.text(lx, ly, lbl, size=9.2, fill=C["ink"], weight="600", anchor=anc)

    # Legend box bottom-right (open quadrant, includes RSS bubble-size guide)
    ly0 = py1 - 164
    svg.rect(px1 - 245, ly0, 232, 152, fill="#FFFFFF", stroke=C["grid"], rx=4, opacity=0.95)
    svg.text(px1 - 235, ly0 + 17, "Engine Groups", size=10.0, weight="700", fill=C["ink"])
    leg = [
        (C["teal"], "V1.5+steer (3 seeds, n=120)"),
        (C["blue"], "V1.5+steer (sweep36 VRAM A/B)"),
        (C["slate"], "Stock / Tuned zonos3-lean (sw36)"),
        (C["vermilion"], "Other local GPU/CPU TTS (sw36)"),
    ]
    for i, (col, txt) in enumerate(leg):
        yc = ly0 + 33 + i * 16
        svg.circle(px1 - 228, yc - 3, 4.8, fill=col)
        svg.text(px1 - 218, yc + 1, txt, size=9.2, fill=C["ink2"])
    svg.line(px1 - 235, ly0 + 92, px1 - 23, ly0 + 92, stroke=C["grid"], stroke_width=0.9)
    svg.text(px1 - 235, ly0 + 107, "Peak RSS (MiB):", size=8.6, weight="600", fill=C["ink2"])
    bx_s = px1 - 148
    for rss_v, lbl_s in ((800, "800"), (1600, "1600"), (2500, "2500")):
        rs = max(5.5, min(17.0, math.sqrt(rss_v) * 0.34))
        svg.circle(bx_s + rs, ly0 + 119, rs, fill=C["slate"], opacity=0.32, stroke=C["slate"], stroke_width=0.9)
        svg.text(bx_s + rs, ly0 + 145, lbl_s, size=7.6, fill=C["muted"], anchor="middle")
        bx_s += 2 * rs + 14

    return svg.render()


# ---------------------------------------------------------------------------
# Figure 6: Codec Round-Trip Ablation — Raw vs FLAC→ZAC-1 Re-encoded
# ---------------------------------------------------------------------------
def build_fig6() -> str:
    ctrl = load_json("stage1_reencoded_control.json")
    ev = load_json("raw_vs_reencoded_eval.json")
    ag = ctrl["agreement"]
    cb = ag["per_codebook_agreement"]
    paired = ev["reencoded_sw36_paired"]["s1b_reencoded_minus_s1b_raw"]

    svg = SVG(
        980, 500,
        "Codec Round-Trip Ablation: Raw ZAC-1 Codes vs Re-encoded",
        "Per-codebook discrete token agreement across 8,422 pilot corpus clips (24.59% overall, 75.41% churn) and matched sweep36 paired waveform deltas with 95% CIs.",
    )
    svg.header_footer(
        "Figure 6 · Codec Round-Trip Ablation: Raw ZAC-1 vs FLAC → ZAC-1",
        "75.41% of discrete tokens change on re-encoding; WeSpk shifts −0.0195 (p=0.529, n.s.) and step-500 val loss is +0.360 higher (+0.087 at step 0).",
        (
            f"Sources: stage1_reencoded_control.json (n={ag['examples_total']:,} clips, ${ag['est_l4_usd']:.3f} L4), "
            f"raw_vs_reencoded_eval.json (sweep36, n={paired['n_paired']} paired, ${ev['est_l4_usd']:.4f} L4)."
        ),
    )

    # Panel A: Per-codebook token agreement bars (x: 68..540, y: 108..395)
    ax0, ax1, ay0, ay1 = 68.0, 540.0, 108.0, 395.0
    svg.text(ax0, 88, f"A. Per-Codebook Token Agreement (overall {ag['overall_token_agreement'] * 100:.2f}%)", size=12.2, weight="600", fill=C["ink"])
    svg.rect(ax0, ay0, ax1 - ax0, ay1 - ay0, fill=C["panel"], stroke=C["grid"])

    for yv in (0, 20, 40, 60, 80, 100):
        py = lin(yv, 0, 100, ay1, ay0)
        svg.line(ax0, py, ax1, py, stroke=C["grid"])
        svg.text(ax0 - 8, py + 4, f"{yv}%", size=10.0, fill=C["muted"], anchor="end")
    svg.text(22, (ay0 + ay1) / 2, "Exact Token Agreement (%)", size=10.8, fill=C["ink2"], anchor="middle", rotate=-90)

    # Overall mean dashed line
    mean_pct = ag["overall_token_agreement"] * 100.0
    py_m = lin(mean_pct, 0, 100, ay1, ay0)
    svg.line(ax0, py_m, ax1, py_m, stroke=C["vermilion"], stroke_width=1.6, dash="5,3")
    svg.text(ax1 - 6, py_m - 6, f"overall mean: {mean_pct:.2f}% (churn {(100 - mean_pct):.2f}%)", size=9.2, fill=C["vermilion"], weight="700", anchor="end")

    keys = [f"cb{i}" for i in range(10)]
    bw = (ax1 - ax0) / 10.0
    for i, k in enumerate(keys):
        pct = cb[k] * 100.0
        bx = ax0 + i * bw + 7.0
        w = bw - 14.0
        by = lin(pct, 0, 100, ay1, ay0)
        col = C["blue"] if i < 2 else (C["sky"] if i < 5 else C["purple"])
        svg.rect(bx, by, w, ay1 - by, fill=col, rx=3)
        svg.text(bx + w / 2, by - 5, f"{pct:.1f}%", size=8.8, fill=C["ink2"], weight="600", anchor="middle")
        svg.text(bx + w / 2, ay1 + 17, k, size=9.8, fill=C["ink2"], anchor="middle", family=MONO)
    svg.text((ax0 + ax1) / 2, ay1 + 36, "ZAC-1 Codebook Index (cb0 = coarse/semantic → cb9 = fine residual)", size=10.4, fill=C["ink2"], anchor="middle")

    # Panel B: Paired sweep36 forest plot (reencoded - raw)
    bx0, bx1, by0, by1 = 626.0, 946.0, 108.0, 312.0
    svg.text(586, 88, "B. Paired sweep36 Delta (re-encoded − raw, 95% CI)", size=12.0, weight="600", fill=C["ink"])
    svg.rect(bx0, by0, bx1 - bx0, by1 - by0, fill=C["panel"], stroke=C["grid"])

    d0, d1 = -0.10, 0.24
    zx = lin(0.0, d0, d1, bx0, bx1)
    svg.line(zx, by0, zx, by1, stroke=C["ink2"], stroke_width=1.3, dash="4,3")
    for xv in (-0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20):
        px = lin(xv, d0, d1, bx0, bx1)
        svg.line(px, by0, px, by1, stroke=C["grid"])
        svg.text(px, by1 + 16, f"{xv:+.2f}" if xv != 0 else "0", size=9.1, fill=C["muted"], anchor="middle")

    forest = [
        ("WeSpk", paired["wespk"], C["vermilion"]),
        ("UTMOSv2", paired["utmosv2"], C["blue"]),
        ("UTMOS22", paired["utmos22"], C["purple"]),
    ]
    for i, (lbl, rec, col) in enumerate(forest):
        yc = by0 + 44.0 + i * 56.0
        md = rec["mean_diff"]
        lo, hi = rec["ci95"]
        x_lo, x_hi, x_md = lin(lo, d0, d1, bx0, bx1), lin(hi, d0, d1, bx0, bx1), lin(md, d0, d1, bx0, bx1)
        svg.line(x_lo, yc, x_hi, yc, stroke=col, stroke_width=2.6)
        svg.line(x_lo, yc - 6, x_lo, yc + 6, stroke=col, stroke_width=2.0)
        svg.line(x_hi, yc - 6, x_hi, yc + 6, stroke=col, stroke_width=2.0)
        svg.circle(x_md, yc, 5.5, fill=col, stroke="#FFFFFF", stroke_width=1.2)
        svg.text(bx0 - 8, yc + 4, lbl, size=10.4, fill=C["ink"], weight="700", anchor="end")
        svg.text(x_md, yc - 12, f"{md:+.4f} (p={rec['wilcoxon_p']:.3f})", size=8.8, fill=col, weight="700", anchor="middle")

    # Summary box below Panel B for secondary acoustic & training scalars
    raw_sw = ev["reencoded_sw36"]["s1b_raw"]
    ree_sw = ev["reencoded_sw36"]["s1b_reencoded"]
    svg.rect(586, 336, 360, 102, fill=C["slate_bg"], stroke=C["grid"], rx=4)
    svg.text(598, 355, "Additional Matched Control Scalars (500 steps)", size=10.4, weight="700", fill=C["ink"])
    notes = [
        f"• Val loss: {ctrl['train']['best_val']['val']:.4f} vs 4.1547 raw (+0.360; +0.087 at step 0)",
        f"• Whisper WER: {raw_sw['wer_whisper_turbo']:.4f} raw → {ree_sw['wer_whisper_turbo']:.4f} re-enc",
        f"• Spectral tilt: {raw_sw['spectral_tilt_db']:.2f} → {ree_sw['spectral_tilt_db']:.2f} dB (+{ree_sw['spectral_tilt_db'] - raw_sw['spectral_tilt_db']:.2f} flatter)",
        f"• Audiobox CE/PQ: null (before 'path' key fix)",
    ]
    for i, ln in enumerate(notes):
        svg.text(598, 374 + i * 16.5, ln, size=9.4, fill=C["ink2"])

    return svg.render()


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    builders = [
        ("fig1_train_val_curve.svg", build_fig1),
        ("fig2_sota_61b_recovery.svg", build_fig2),
        ("fig3_whisper_steering.svg", build_fig3),
        ("fig4_podium_blind.svg", build_fig4),
        ("fig5_edge_pareto.svg", build_fig5),
        ("fig6_raw_vs_reencoded.svg", build_fig6),
    ]
    for filename, fn in builders:
        content = fn()
        out_path = OUT_DIR / filename
        out_path.write_text(content, encoding="utf-8")
        print(f"WROTE {out_path} ({len(content.encode('utf-8')):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
