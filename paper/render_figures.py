"""Render the 6 release SVG figures to crisp, headerless 2x HiDPI PNGs for LaTeX / arXiv.

Strips only the outer card chrome (border rect, blue accent bar, `"Figure N · ..."` title/subtitle,
and bottom `"Sources: ..."` footer line/text) inside a temporary copy so the standalone SVGs in
`assets/figures/` stay untouched for GitHub/HF web viewing while the PDF figures have
zero duplicate captions and zero outer box clutter.
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import tempfile

EDGE_EXE = pathlib.Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SVG_DIR = REPO_ROOT / "assets" / "figures"
OUT_DIR = pathlib.Path(__file__).resolve().parent / "figures"

# Top/bottom crop y-bounds (in SVG user units) tuned per figure so legends, panel headers, and
# x-axis labels keep comfortable whitespace with zero clipping.
CROP_Y: dict[int, tuple[int, int]] = {
    1: (66, 460),   # Panel headers at y=88, x-axis label at y=440
    2: (60, 540),   # Top legend pill at y=65, bottom suite labels at y=496
    3: (66, 482),   # Panel headers at y=88, amber takeaway banner ends at y=478
    4: (62, 470),   # Amber caveat banner at y=68, bucket tiles end at y=456
    5: (76, 462),   # Plot rect starts at y=92, x-axis label at y=451
    6: (66, 460),   # Panel headers at y=88, bottom note ends at y=424
}


def strip_chrome(svg_text: str, fig_num: int) -> tuple[str, int, int]:
    m = re.search(r'viewBox="\s*0\s+0\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s*"', svg_text)
    orig_w = int(round(float(m.group(1)))) if m else 980
    orig_h = int(round(float(m.group(2)))) if m else 520

    lines = svg_text.splitlines()
    # Keep header lines 0..3 (<xml>, <svg>, <title>, <desc>) and content lines 10..end,
    # dropping lines 4..9 (outer rect, top blue bar, title, subtitle, footer rule, footer text).
    keep: list[str] = []
    for idx, line in enumerate(lines):
        if 4 <= idx <= 9 and (
            'fill="#0072B2"/>' in line
            or 'stroke="#E2E8F0" stroke-width="1.00"/>' in line
            or 'y="34.00"' in line
            or 'y="54.00"' in line
            or f'y1="{orig_h - 32}.00"' in line
            or f'y="{orig_h - 14}.00"' in line
        ):
            continue
        keep.append(line)

    y0, y1 = CROP_Y.get(fig_num, (64, orig_h - 36))
    new_h = y1 - y0
    out = "\n".join(keep)
    out = re.sub(
        r'width="\d+(?:\.\d+)?"\s+height="\d+(?:\.\d+)?"\s+viewBox="[^"]+"',
        f'width="{orig_w}" height="{new_h}" viewBox="0 {y0} {orig_w} {new_h}"',
        out,
        count=1,
    )
    return out, orig_w, new_h


def main(only=None) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svgs = sorted(SVG_DIR.glob("fig*.svg"))
    if len(svgs) != 6:
        raise RuntimeError(f"Expected 6 SVGs in {SVG_DIR}, found {len(svgs)}")
    with tempfile.TemporaryDirectory() as td:
        for i, svg_path in enumerate(svgs, 1):
            if only and i not in only:
                continue
            raw = svg_path.read_text(encoding="utf-8")
            clean_svg, w, h = strip_chrome(raw, i)
            html = (
                '<!doctype html><html><head><meta charset="utf-8">'
                "<style>"
                "*{margin:0;padding:0;box-sizing:border-box;}"
                f"html,body{{width:{w}px;height:{h}px;overflow:hidden;background:#ffffff;}}"
                f"svg{{display:block;width:{w}px;height:{h}px;}}"
                "</style></head>"
                f"<body>{clean_svg}</body></html>"
            )
            html_file = pathlib.Path(td) / f"fig{i}.html"
            html_file.write_text(html, encoding="utf-8")
            out_png = OUT_DIR / f"fig{i}.png"
            cmd = [
                str(EDGE_EXE),
                "--headless=new",
                f"--user-data-dir={td}/profile",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=2",
                f"--window-size={w},{h}",
                f"--screenshot={out_png}",
                html_file.as_uri(),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"Rendered {out_png.name}: {out_png.stat().st_size:,} B ({w}x{h} @2x, chrome stripped)")


if __name__ == "__main__":
    main()
