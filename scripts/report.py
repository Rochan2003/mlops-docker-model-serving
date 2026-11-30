"""Draws the measurements as three small bar charts, one per thing measured.

Usage: python scripts/report.py
"""

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path as Shape  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MEASUREMENTS = ROOT / "evidence" / "measurements.json"
OUT = ROOT / "evidence" / "comparison.png"

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
THIS_REPO, COURSE = "#2a78d6", "#8a8983"
DPI = 160

PANELS = [
    ("image_size", "disk_mb", "Serving image size on disk (MB)", "MB", [
        ("course", "Course setup"),
        ("course_slim_base", "Course setup, slim base image"),
        ("serve", "This repo"),
    ]),
    ("rebuild_after_code_change_s", "median", "Rebuild after a one line code change (seconds)", "s", [
        ("course", "Course setup"),
        ("course_deps_first", "Course setup, code copied after the install"),
        ("serve", "This repo"),
    ]),
    ("up_to_first_answer_s", "median", "docker compose up to the first answer (seconds)", "s", [
        ("course", "Course setup"),
        ("serve", "This repo"),
    ]),
]


def fmt(value, unit):
    if unit == "MB":
        return f"{value:,.0f} MB"
    places = Decimal("0.1") if value >= 10 else Decimal("0.01")
    return f"{Decimal(str(value)).quantize(places, rounding=ROUND_HALF_UP)} s"


def rounded_bar(ax, y, width, height, colour):
    """A bar with a 4px rounded end at the value and a square end at the baseline."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    box = ax.get_window_extent()
    radius_px = 4 * DPI / 96
    rx = min(radius_px * (x1 - x0) / box.width, width)
    ry = min(radius_px * abs(y1 - y0) / box.height, height / 2)
    k = 0.5523                                           # cubic Bezier quarter circle
    bottom, top = y - height / 2, y + height / 2
    verts = [(0, bottom), (width - rx, bottom),
             (width - rx + k * rx, bottom), (width, bottom + ry - k * ry), (width, bottom + ry),
             (width, top - ry),
             (width, top - ry + k * ry), (width - rx + k * rx, top), (width - rx, top),
             (0, top), (0, bottom)]
    codes = [Shape.MOVETO, Shape.LINETO, Shape.CURVE4, Shape.CURVE4, Shape.CURVE4, Shape.LINETO,
             Shape.CURVE4, Shape.CURVE4, Shape.CURVE4, Shape.LINETO, Shape.CLOSEPOLY]
    ax.add_patch(PathPatch(Shape(verts, codes), facecolor=colour, linewidth=0, zorder=3))


def main():
    data = json.loads(MEASUREMENTS.read_text())
    rows = sum(len(p[4]) for p in PANELS)
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(8.5, 1.0 + 0.55 * rows + 0.5 * len(PANELS)),
                             gridspec_kw={"height_ratios": [len(p[4]) for p in PANELS]},
                             facecolor=SURFACE)

    for ax, (section, field, title, unit, bars) in zip(axes, PANELS):
        values = [data[section][key][field] for key, _ in bars]
        top = max(values)
        ax.set_facecolor(SURFACE)
        ax.set_xlim(0, top * 1.22)
        ax.set_ylim(len(bars) - 0.5, -0.5)
        fig.canvas.draw()

        for i, ((key, label), value) in enumerate(zip(bars, values)):
            rounded_bar(ax, i, value, 0.46, THIS_REPO if key == "serve" else COURSE)
            ax.text(value + top * 0.015, i, fmt(value, unit), va="center", ha="left",
                    fontsize=9, color=INK if key == "serve" else MUTED,
                    fontweight="bold" if key == "serve" else "normal")

        ax.set_yticks(range(len(bars)), [label for _, label in bars], fontsize=9, color=MUTED)
        ax.set_title(title, loc="left", fontsize=10, color=INK, pad=6)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.tick_params(axis="x", colors=MUTED, labelsize=8, length=0)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#c8c7c1")

    machine = data["machine"]
    fig.suptitle("What the changes to the containers save", x=0.012, ha="left",
                 fontsize=12, color=INK, y=0.995)
    fig.text(0.012, 0.955, f"Median of {data['runs']} runs, {machine['host']}, Docker {machine['docker']}, "
             f"measured {data['measured']}", fontsize=8.5, color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.6)

    # tight_layout moves the axes, so redraw the bars for the final geometry
    for patch_ax in axes:
        for patch in list(patch_ax.patches):
            patch.remove()
    for ax, (section, field, title, unit, bars) in zip(axes, PANELS):
        values = [data[section][key][field] for key, _ in bars]
        for i, ((key, _), value) in enumerate(zip(bars, values)):
            rounded_bar(ax, i, value, 0.46, THIS_REPO if key == "serve" else COURSE)

    fig.savefig(OUT, dpi=DPI, facecolor=SURFACE)
    print(f"[report] wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
