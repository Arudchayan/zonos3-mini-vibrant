"""Render the 6 release SVG figures to crisp 2x HiDPI PNGs for LaTeX / arXiv."""
from __future__ import annotations

import pathlib
import re
import subprocess
import tempfile

EDGE_EXE = pathlib.Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SVG_DIR = REPO_ROOT / "release" / "hf_v1" / "assets" / "figures"
OUT_DIR = pathlib.Path(__file__).resolve().parent / "figures"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svgs = sorted(SVG_DIR.glob("fig*.svg"))
    if len(svgs) != 6:
        raise RuntimeError(f"Expected 6 SVGs in {SVG_DIR}, found {len(svgs)}")
    with tempfile.TemporaryDirectory() as td:
        for i, svg_path in enumerate(svgs, 1):
            txt = svg_path.read_text(encoding="utf-8")
            m = re.search(r'viewBox="\s*0\s+0\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s*"', txt)
            w = int(round(float(m.group(1)))) if m else 980
            h = int(round(float(m.group(2)))) if m else 520
            html = (
                "<!doctype html><html><head><meta charset=\"utf-8\">"
                "<style>"
                "*{margin:0;padding:0;box-sizing:border-box;}"
                f"html,body{{width:{w}px;height:{h}px;overflow:hidden;background:#ffffff;}}"
                f"svg{{display:block;width:{w}px;height:{h}px;}}"
                "</style></head>"
                f"<body>{txt}</body></html>"
            )
            html_file = pathlib.Path(td) / f"fig{i}.html"
            html_file.write_text(html, encoding="utf-8")
            out_png = OUT_DIR / f"fig{i}.png"
            cmd = [
                str(EDGE_EXE),
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=2",
                f"--window-size={w},{h}",
                f"--screenshot={out_png}",
                html_file.as_uri(),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"Rendered {out_png.name}: {out_png.stat().st_size:,} B ({w}x{h} @2x)")


if __name__ == "__main__":
    main()
