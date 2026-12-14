#!/usr/bin/env python3
"""Regenerate the paper's three-panel quantitative figure from evaluation summaries."""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "7fd87f8" / "seed42"
OUTPUT = ROOT / "ieeeconf" / "figures" / "quantitative_results.pdf"
METHODS = ("chassis_only", "ungated_joint", "sage")
LABELS = ("Chassis", "Always-on*", "SAGE")
SEEDS = (42, 100, 200, 300)
STAGES = ("random_rough", "pyramid_stairs", "wave", "discrete_obstacles")
STAGE_LABELS = ("Rough", "Stairs", "Wave", "Obst.")
# Neutral gray plus a low-saturation coral/teal complementary pair.  The
# subdued palette remains distinguishable in print without dominating the
# surrounding paper typography.
COLORS = ((0.62, 0.64, 0.65), (0.76, 0.51, 0.46), (0.35, 0.62, 0.59))


def load_data() -> dict[str, list[dict]]:
    return {
        method: [
            json.loads(
                (RESULTS / f"evaluation_{method}_train42_test{seed}.summary.json").read_text()
            )
            for seed in SEEDS
        ]
        for method in METHODS
    }


def esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_postscript(data: dict[str, list[dict]]) -> str:
    width, height = 504, 148
    lines = [
        "%!PS-Adobe-3.0 EPSF-3.0",
        f"%%BoundingBox: 0 0 {width} {height}",
        "/Helvetica findfont 6 scalefont setfont",
        "1 setlinejoin 1 setlinecap",
    ]

    def cmd(value: str) -> None:
        lines.append(value)

    def color(rgb: tuple[float, float, float]) -> None:
        cmd(f"{rgb[0]} {rgb[1]} {rgb[2]} setrgbcolor")

    def text(x: float, y: float, value: str, size: float = 6, anchor: str = "left") -> None:
        cmd(f"/Helvetica findfont {size} scalefont setfont")
        cmd(f"{x:.2f} {y:.2f} moveto ({esc(value)})")
        if anchor == "center":
            cmd("dup stringwidth pop -2 div 0 rmoveto")
        elif anchor == "right":
            cmd("dup stringwidth pop neg 0 rmoveto")
        cmd("show")

    def rotated_text(x: float, y: float, value: str) -> None:
        cmd("gsave")
        cmd(f"{x:.2f} {y:.2f} translate 90 rotate")
        text(0, 0, value, 6, "center")
        cmd("grestore")

    def line(x1: float, y1: float, x2: float, y2: float, gray: float = 0.0, lw: float = 0.4) -> None:
        cmd(f"{gray} setgray {lw} setlinewidth newpath {x1:.2f} {y1:.2f} moveto {x2:.2f} {y2:.2f} lineto stroke")

    def rect(x: float, y: float, w: float, h: float, rgb: tuple[float, float, float]) -> None:
        color(rgb)
        cmd(f"newpath {x:.2f} {y:.2f} moveto {w:.2f} 0 rlineto 0 {h:.2f} rlineto {-w:.2f} 0 rlineto closepath fill")
        # Use a hairline derived from the fill instead of a heavy black frame.
        color(tuple(channel * 0.86 for channel in rgb))
        cmd(f"0.18 setlinewidth newpath {x:.2f} {y:.2f} moveto {w:.2f} 0 rlineto 0 {h:.2f} rlineto {-w:.2f} 0 rlineto closepath stroke")

    def panel_axes(left: float, right: float, ymax: float, step: float, title: str, ylabel: str) -> tuple[float, float]:
        bottom, top = 25, 124
        text((left + right) / 2, 139, title, 7.5, "center")
        for tick in range(0, int(ymax) + 1, int(step)):
            y = bottom + (top - bottom) * tick / ymax
            line(left, y, right, y, 0.82, 0.25)
            text(left - 5, y - 2, str(tick), 5.5, "right")
        line(left, bottom, right, bottom, 0.0, 0.6)
        line(left, bottom, left, top, 0.0, 0.6)
        rotated_text(left - 26, (bottom + top) / 2, ylabel)
        return bottom, top

    # (a) Completion and (b) forward progress.
    completion = [[s["completion_rate"] * 100 for s in data[m]] for m in METHODS]
    progress = [[s["average_passage_distance_m_valid"] for s in data[m]] for m in METHODS]
    for left, right, title, ylabel, values, ymax, step in (
        (42, 160, "(a) Course completion", "Completion rate (%)", completion, 80, 20),
        (190, 310, "(b) Forward progress", "Max. forward progress (m)", progress, 90, 20),
    ):
        bottom, top = panel_axes(left, right, ymax, step, title, ylabel)
        centers = [left + 24, left + 59, left + 94]
        for x, label, rgb, batch_values in zip(centers, LABELS, COLORS, values):
            mean = statistics.mean(batch_values)
            std = statistics.pstdev(batch_values)
            bar_top = bottom + (top - bottom) * mean / ymax
            err = (top - bottom) * std / ymax
            rect(x - 8, bottom, 16, max(bar_top - bottom, 0.45), rgb)
            line(x, bar_top - err, x, bar_top + err, 0.0, 0.5)
            line(x - 3, bar_top - err, x + 3, bar_top - err, 0.0, 0.5)
            line(x - 3, bar_top + err, x + 3, bar_top + err, 0.0, 0.5)
            text(x, 15, label, 5.7, "center")
            text(x, min(bar_top + err + 3, 127), f"{mean:.1f}", 5.7, "center")

    # (c) Stage reach.
    left, right = 344, 496
    bottom, top = panel_axes(left, right, 100, 25, "(c) Terrain stages", "Stage-boundary reach (%)")
    stage_values = {
        method: [
            statistics.mean(s["stage_metrics_valid_episodes"][stage]["passed_rate"] * 100 for s in data[method])
            for stage in STAGES
        ]
        for method in METHODS
    }
    group_centers = [363, 400, 437, 474]
    for stage_index, (center, label) in enumerate(zip(group_centers, STAGE_LABELS)):
        for method_index, (method, rgb) in enumerate(zip(METHODS, COLORS)):
            value = stage_values[method][stage_index]
            x = center - 9 + method_index * 7
            bar_top = bottom + (top - bottom) * value / 100
            rect(x, bottom, 5.5, max(bar_top - bottom, 0.35), rgb)
        text(center, 15, label, 5.5, "center")

    legend_x = [359, 400, 449]
    for x, label, rgb in zip(legend_x, LABELS, COLORS):
        rect(x, 129, 5, 4, rgb)
        text(x + 7, 129, label, 5.2)

    cmd("showpage")
    return "\n".join(lines) + "\n"


def main() -> None:
    data = load_data()
    with tempfile.TemporaryDirectory(prefix="sage-paper-figure-") as temp_dir:
        eps = Path(temp_dir) / "quantitative_results.eps"
        eps.write_text(build_postscript(data))
        subprocess.run(
            [
                "ps2pdf",
                "-dEPSCrop",
                "-dPDFSETTINGS=/prepress",
                str(eps),
                str(OUTPUT),
            ],
            check=True,
        )
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
