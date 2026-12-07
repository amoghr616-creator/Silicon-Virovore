#!/usr/bin/env python3
"""Recreate AmphiMize poster Figures 4-7 as native Matplotlib charts.

Important provenance note:
- Figures 4, 5, and 6 use values digitized approximately from the rasterized
  poster panels supplied for this task because their original Google Sheets
  source tables were not provided.
- Figure 7 uses the six numeric labels printed on the poster.
- These are Python/Matplotlib redraws, not the original source-data plots.
  Replace the digitized arrays with original raw data before treating the
  reconstructed values as exact research results.

Usage:
    python3 amphimize_python_graphs.py
    python3 amphimize_python_graphs.py --outdir python_graphs --dpi 400 --show

Outputs: four PNGs, one contact sheet, and a CSV containing the plotted values.
"""
from __future__ import annotations
from pathlib import Path
import matplotlib
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
import argparse
import csv
import json
import math
import hashlib
import sys
from pathlib import Path
from typing import Iterable

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image, ImageOps, ImageDraw
from matplotlib.font_manager import FontProperties, findfont
import matplotlib.text

def apply_google_sans(fig):
    """
    Register Google Sans directly with Matplotlib and apply it
    to every text element in the supplied figure.
    """

    font_directories = [
        Path.home() / "Library" / "Fonts",
        Path("/Library/Fonts"),
    ]

    font_files = []

    for directory in font_directories:
        if directory.exists():
            font_files.extend(directory.glob("GoogleSans*.ttf"))
            font_files.extend(directory.glob("Google Sans*.ttf"))
            font_files.extend(directory.glob("GoogleSans*.otf"))
            font_files.extend(directory.glob("Google Sans*.otf"))

    if font_files:
        # Explicit registration avoids relying on Matplotlib's
        # previously cached system-font list.
        font_path = str(font_files[0])
        font_manager.fontManager.addfont(font_path)

        # Read the actual family name from the font file.
        font_family = FontProperties(fname=font_path).get_name()

    else:
        # Check whether Matplotlib already knows the font.
        try:
            font_path = font_manager.findfont(
                FontProperties(family="Google Sans"),
                fallback_to_default=False
            )
            font_family = "Google Sans"

        except Exception as exc:
            raise RuntimeError(
                "Google Sans was not found. Install it with:\n"
                "brew install --cask font-google-sans\n"
                "Then rerun this script."
            ) from exc

    # Apply Google Sans to all figure text without changing
    # font sizes, weights, alignments, or plot geometry.
    for artist in fig.findobj(match=matplotlib.text.Text):
        artist.set_fontfamily(font_family)

    fig.canvas.draw()

    print(f"Google Sans applied: {font_path}")

    return font_path

# ---------------------------------------------------------------------------
# Google-Sheets-like visual theme, matched to the supplied poster panels.
# ---------------------------------------------------------------------------
BLUE = "#4285F4"       # Google Charts blue
YELLOW = "#F9C74F"     # warm yellow used in poster
NAVY_BAR = "#2D5F8B"   # Figure 7 dark blue
ORANGE = "#E65F00"     # Figure 7 orange
GRID = "#C9C9C9"
CYAN_FRAME = "#79C9ED"
TEXT = "#111111"
WHITE = "#FFFFFF"

# The source poster is visually closest to Arial/Helvetica. Arial is selected
# first so macOS uses it when installed; the fallback keeps Linux compatible.
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Arimo", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "font.size": 8.6,
    "axes.titlesize": 10.6,
    "axes.titleweight": "normal",
    "axes.labelsize": 9.0,
    "axes.labelcolor": TEXT,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "text.color": TEXT,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.75,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "savefig.facecolor": WHITE,
    "savefig.edgecolor": WHITE,
    "legend.frameon": False,
})

# ---------------------------------------------------------------------------
# FIGURE 4 - points digitized from the original poster raster.
# Run index and Delta G values are approximate pixel-to-axis conversions.
# ---------------------------------------------------------------------------
FIG4_RUNS = np.arange(1, 11, dtype=float)
FIG4_ADAPTIVE = np.array([
    -9.475, -8.988, -8.502, -9.275, -8.258,
    -8.557, -8.375, -7.936, -8.206, -9.482,
], dtype=float)
FIG4_BASELINE = np.array([
    -9.209, -10.064, -10.752, -9.447, -9.138,
    -9.645, -9.594, -8.948, -8.833, -9.775,
], dtype=float)

# ---------------------------------------------------------------------------
# FIGURE 5 - scatter-marker centers digitized from the poster raster.
# These are approximate x/y points, not original seed-level CSV records.
# Multiple points at similar x values are retained because the source panel
# visually contains dense horizontal point bands and scattered observations.
# ---------------------------------------------------------------------------
FIG5_ADAPTIVE_TEXT = r"""
1.04,0.87625 1.04,0.84634 2.04,0.85568 2.55,0.83353 3.04,0.82869 4.05,0.81268 5.04,0.79727 6.02,0.84224
7.03,0.83357 7.03,0.84210 8.05,0.86323 9.05,0.82251 10.03,0.84725 11.02,0.79494 11.52,0.83355 12.05,0.86471
13.05,0.82661 13.55,0.83358 14.05,0.87613 15.04,0.83918 16.06,0.81576 17.05,0.85243 18.05,0.84978 19.05,0.85592
20.03,0.86781 22.50,0.83342 23.04,0.82444 24.05,0.82079 25.05,0.84222 26.04,0.82312 27.06,0.79033 28.04,0.79706
29.05,0.87325 31.04,0.84084 32.04,0.86899 33.05,0.82510 34.05,0.82201 35.05,0.81114 36.06,0.82901 37.05,0.78663
38.05,0.82353 39.04,0.81105 41.05,0.84041 42.06,0.81310 43.05,0.82716 44.04,0.79860 44.55,0.83357 45.04,0.81308
46.06,0.82750 47.05,0.78982 48.03,0.80809 49.05,0.86562 49.59,0.83379 51.05,0.86263 52.04,0.81579 54.05,0.80980
55.05,0.83357 56.06,0.85723 56.07,0.83362 57.08,0.81875 58.05,0.84632 60.06,0.80232 60.54,0.83361 61.06,0.82088
62.06,0.81114 63.05,0.84865 64.06,0.87397 65.06,0.86861 66.06,0.83802 67.07,0.82238 68.05,0.84526 70.05,0.84423
71.05,0.84176 71.56,0.83353 72.06,0.85028 73.07,0.80904 75.04,0.83997 76.06,0.78907 77.06,0.86452 78.05,0.85509
79.04,0.83807 80.06,0.85128 81.06,0.84862 82.07,0.78872 82.56,0.83355 83.07,0.78508 84.05,0.86270 85.07,0.86983
86.06,0.79803 87.05,0.85166 88.07,0.81704 89.06,0.85746 91.06,0.81417 93.05,0.82311 93.58,0.83353 94.05,0.86038
95.07,0.86654 96.08,0.86516 98.07,0.82929 100.06,0.86934
"""

FIG5_BASELINE_TEXT = r"""
1.02,0.71587 2.00,0.71686 2.01,0.71015 3.04,0.69901 3.06,0.71015 4.03,0.70880 5.03,0.71014 5.05,0.70406
6.04,0.70533 6.05,0.71009 7.03,0.70537 7.04,0.71012 8.04,0.70864 9.06,0.70863 10.04,0.71024 10.05,0.71673
11.03,0.70873 12.06,0.71006 12.06,0.70419 13.02,0.71680 13.02,0.71013 14.03,0.71679 14.03,0.71023 15.03,0.70881
16.04,0.71026 16.05,0.71436 17.03,0.71428 17.07,0.71018 18.05,0.71015 18.05,0.70399 19.06,0.70861 20.03,0.71017
20.04,0.71685 21.04,0.71018 21.05,0.71682 22.02,0.71014 22.06,0.70535 23.04,0.71014 23.06,0.70530 24.02,0.70530
24.03,0.71009 25.04,0.71676 25.06,0.71017 26.01,0.70531 26.04,0.71015 27.03,0.71010 27.04,0.70407 28.04,0.70418
28.07,0.71013 29.05,0.71432 29.05,0.71015 30.03,0.70089 30.05,0.71017 31.04,0.71678 31.05,0.71014 32.05,0.71444
32.05,0.71022 33.04,0.71008 33.06,0.70409 34.03,0.70418 34.05,0.71011 35.02,0.71011 35.05,0.71677 36.05,0.71017
36.07,0.71429 37.05,0.70879 38.04,0.70384 38.05,0.71015 39.06,0.71690 39.07,0.71009 40.05,0.71424 40.06,0.71015
41.06,0.71015 41.06,0.70406 42.05,0.70533 42.06,0.71015 43.06,0.71014 43.07,0.70533 44.05,0.70869 45.04,0.71012
45.05,0.71437 46.03,0.71014 46.04,0.70162 47.04,0.70533 47.07,0.71004 48.04,0.70533 48.06,0.71011 49.04,0.70867
50.05,0.70401 50.09,0.71014 51.03,0.71015 51.04,0.71430 52.05,0.70407 52.07,0.71010 53.05,0.69675 53.06,0.71011
54.05,0.71014 54.07,0.70404 55.05,0.70861 56.06,0.71018 56.07,0.71686 57.04,0.71014 57.06,0.71685 58.06,0.70883
59.06,0.71690 59.07,0.71014 60.04,0.71015 60.07,0.71425 61.05,0.71680 61.07,0.71014 62.04,0.71683 62.04,0.71015
63.05,0.70406 63.05,0.71025 64.06,0.71013 64.06,0.71673 65.05,0.71019 65.08,0.71436 66.06,0.70871 67.04,0.71682
67.06,0.71022 68.05,0.71022 68.07,0.71683 69.05,0.71435 69.06,0.71025 70.06,0.70408 70.06,0.71011 71.05,0.71011
71.07,0.70418 72.05,0.71688 72.07,0.71011 73.05,0.71014 73.06,0.71693 74.06,0.71018 74.06,0.71431 75.06,0.71677
75.06,0.71014 76.05,0.71019 76.08,0.71682 77.06,0.70418 77.06,0.71018 78.06,0.70419 78.07,0.71017 79.06,0.71014
79.07,0.71686 80.06,0.70160 80.07,0.71018 81.08,0.71431 81.08,0.71017 82.06,0.71011 82.07,0.71681 83.07,0.70867
84.06,0.71023 84.06,0.71684 85.06,0.71021 85.07,0.71686 86.07,0.71015 86.07,0.70533 87.06,0.70869 88.06,0.71689
88.07,0.71014 89.05,0.71683 89.06,0.71017 90.07,0.71022 90.07,0.71678 91.08,0.70423 91.08,0.71016 92.06,0.71435
92.09,0.71018 93.03,0.71018 93.06,0.71427 94.05,0.71011 94.05,0.70533 95.06,0.71011 95.07,0.70533 96.05,0.71015
96.07,0.70535 97.07,0.71678 97.08,0.71014 98.06,0.70860 99.05,0.71015 99.08,0.71690 100.07,0.71202
"""


def parse_xy(text: str) -> tuple[np.ndarray, np.ndarray]:
    pairs = []
    for token in text.split():
        x_s, y_s = token.split(",")
        pairs.append((float(x_s), float(y_s)))
    arr = np.asarray(pairs, dtype=float)
    return arr[:, 0], arr[:, 1]

FIG5_ADAPTIVE_X, FIG5_ADAPTIVE_Y = parse_xy(FIG5_ADAPTIVE_TEXT)
FIG5_BASELINE_X, FIG5_BASELINE_Y = parse_xy(FIG5_BASELINE_TEXT)

# ---------------------------------------------------------------------------
# FIGURE 6 - CI endpoints and estimates digitized from the source raster.
# These approximate points preserve the displayed axis geometry.
# ---------------------------------------------------------------------------
FIG6_LABELS = ["≥3 peptides/context (n=254.0)", "≥5 peptides/context (n=111.0)"]
FIG6_ESTIMATES = np.array([-0.0819, -0.0447])
FIG6_LOWER = np.array([-0.1539, -0.1255])
FIG6_UPPER = np.array([-0.0112, 0.0416])

# ---------------------------------------------------------------------------
# FIGURE 7 - values transcribed from the numeric labels printed on the poster.
# ---------------------------------------------------------------------------
FIG7_LABELS = ["P2 − P1", "P3 − P2", "P4-TA − P3", "P3 − P1", "P4-TA − P1", "P4-TA − P2"]
FIG7_VALUES = np.array([0.00819, 0.00192, 0.01050, 0.01010, 0.01010, 0.00192])
FIG7_COLORS = [NAVY_BAR, NAVY_BAR, ORANGE, NAVY_BAR, ORANGE, ORANGE]


def add_cyan_frame(fig: plt.Figure, linewidth: float = 1.55) -> None:
    """Draw the rounded cyan chart-card border used on the poster."""
    from matplotlib.patches import FancyBboxPatch
    fig.patches.append(FancyBboxPatch(
        (0.006, 0.006), 0.988, 0.988,
        boxstyle="round,pad=0.0,rounding_size=0.035",
        transform=fig.transFigure, fill=False,
        edgecolor=CYAN_FRAME, linewidth=linewidth,
        joinstyle="round", zorder=20,
    ))
def style_scatter_axes(ax, *, grid_axis="both"):
    ax.set_facecolor(WHITE)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(axis="both", colors=TEXT, length=0, pad=4, labelsize=8.5)
def make_fig4(outdir: Path, dpi: int) -> Path:
    # Same approximate 1.72:1 card proportions as the poster panel.
    fig, ax = plt.subplots(figsize=(5.27, 3.07), dpi=120)
    fig.subplots_adjust(left=0.20, right=0.965, bottom=0.19, top=0.67)
    ax.scatter(FIG4_RUNS, FIG4_ADAPTIVE, s=28, color=BLUE, label="Adaptive", zorder=3)
    ax.scatter(FIG4_RUNS, FIG4_BASELINE, s=28, color=YELLOW, label="Baseline", zorder=3)
    ax.set_xlim(0.85, 10.15)
    ax.set_ylim(-12, -7)
    ax.set_xticks([2, 4, 6, 8, 10])
    ax.set_yticks([-12, -11, -10, -9, -8, -7])
    ax.set_xlabel("Run", fontsize=9.2, labelpad=9)
    ax.set_ylabel("kcal/mol", fontsize=9.2, labelpad=8)
    style_scatter_axes(ax)
    fig.text(0.103, 0.925, "Prototype 1: Median Top-5 Delta G (kcal/mol)",
             ha="left", va="top", fontsize=10.6, color=TEXT)
    fig.text(0.103, 0.855, "Adaptive Vs. Baseline",
             ha="left", va="top", fontsize=10.3, color=TEXT)
    ax.legend(loc="upper center", bbox_to_anchor=(0.52, 1.205), ncol=2,
              fontsize=9.3, markerscale=1.18, handletextpad=0.45,
              columnspacing=1.15, borderaxespad=0)
    add_cyan_frame(fig)
    path = outdir / "Fig4_Prototype1_Median_Top5_DeltaG_PYTHON.png"
    fig.savefig(path, dpi=dpi, bbox_inches=None, facecolor=WHITE, metadata={
        "Title": "Prototype 1: Median Top-5 Delta G (kcal/mol)",
        "Software": "Python / Matplotlib",
        "Data provenance": "Approximate plot coordinates digitized from poster.",
    })
    return _finish(fig, path)

def make_fig5(outdir: Path, dpi: int) -> Path:
    # Same approximate 1.74:1 card proportions as the poster panel.
    fig, ax = plt.subplots(figsize=(5.33, 3.07), dpi=120)
    fig.subplots_adjust(left=0.15, right=0.895, bottom=0.09, top=0.81)
    ax.scatter(FIG5_ADAPTIVE_X, FIG5_ADAPTIVE_Y, s=7.0, color=BLUE,
               edgecolors="none", alpha=0.98, zorder=3)
    ax.scatter(FIG5_BASELINE_X, FIG5_BASELINE_Y, s=7.0, color=YELLOW,
               edgecolors="none", alpha=0.98, zorder=3)
    band_x = np.arange(1, 101, dtype=float)
    ax.plot(band_x, np.full_like(band_x, 0.8335), color=BLUE, linewidth=0.55,
            marker="s", markersize=2.25, markevery=1, zorder=2)
    ax.plot(band_x, np.full_like(band_x, 0.8380), color="#A9C8F8", linewidth=0,
            marker="s", markersize=1.9, markevery=1, zorder=1, alpha=0.82)
    ax.plot(band_x, np.full_like(band_x, 0.8280), color="#A9C8F8", linewidth=0,
            marker="s", markersize=1.9, markevery=1, zorder=1, alpha=0.82)
    ax.set_xlim(0, 101)
    ax.set_ylim(0.65, 0.90)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0.65, 0.70, 0.75, 0.80, 0.85, 0.90])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    style_scatter_axes(ax)
    fig.text(0.118, 0.925,
             "Prototype 2: Adaptive and Baseline Best Fitness Comparison",
             ha="left", va="top", fontsize=10.6, color=TEXT)
    ax.text(-2.7, 0.876181, "0.876181", color=BLUE, fontsize=8.5,
            ha="left", va="bottom", clip_on=False)
    ax.text(-2.7, 0.717084, "0.717084", color=YELLOW, fontsize=8.5,
            ha="left", va="bottom", clip_on=False)
    add_cyan_frame(fig)
    path = outdir / "Fig5_Prototype2_Adaptive_Baseline_Fitness_PYTHON.png"
    fig.savefig(path, dpi=dpi, bbox_inches=None, facecolor=WHITE, metadata={
        "Title": "Prototype 2: Adaptive and Baseline Best Fitness Comparison",
        "Software": "Python / Matplotlib",
        "Data provenance": "Approximate marker coordinates digitized from poster.",
    })
    return _finish(fig, path)


def make_fig6(outdir: Path, dpi: int) -> Path:
    # Taller chart card, matching the poster's two-row CI figure.
    fig, ax = plt.subplots(figsize=(5.27, 3.33), dpi=120)
    fig.subplots_adjust(left=0.435, right=0.965, bottom=0.18, top=0.80)
    y_positions = np.array([1, 0], dtype=float)
    xerr = np.vstack((FIG6_ESTIMATES - FIG6_LOWER, FIG6_UPPER - FIG6_ESTIMATES))
    ax.errorbar(FIG6_ESTIMATES, y_positions, xerr=xerr, fmt="o",
                color="#1F77B4", ecolor="#1F77B4", elinewidth=0.75,
                capsize=3.0, capthick=0.75, markersize=4.6, zorder=3)
    ax.axvline(0, color="#1F77B4", linestyle="--", linewidth=0.8)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(FIG6_LABELS, fontsize=7.4)
    ax.set_xlim(-0.165, 0.055)
    ax.set_xticks([-0.150, -0.100, -0.050, 0.000, 0.050])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3f"))
    ax.set_xlabel("Mean within-context Spearman correlation\n(95% group-bootstrap CI)",
                  fontsize=7.8, labelpad=7)
    fig.text(0.52, 0.925, "PPIKB: Prototype 3 native sequence-only score vs measured pKd",
             ha="center", va="top", fontsize=9.0, color=TEXT)
    ax.set_ylim(-0.25, 1.25)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#222222")
        spine.set_linewidth(0.75)
    ax.tick_params(axis="both", colors=TEXT, length=2, width=0.7, pad=4, labelsize=8.5)
    add_cyan_frame(fig)
    path = outdir / "Fig6_Prototype3_PPIKB_Correlation_CI_PYTHON.png"
    google_sans_path = apply_google_sans(fig)
    fig.savefig(path, dpi=dpi, bbox_inches=None, facecolor=WHITE, metadata={
        "Title": "PPIKB: Prototype 3 native sequence-only score vs measured pKd",
        "Software": "Python / Matplotlib",
        "Data provenance": "Approximate estimate and CI endpoints digitized from poster.",
    })
    return _finish(fig, path)

def make_fig7(outdir: Path, dpi: int) -> Path:
    # Wide card proportions, matching the poster's paired-prototype bar chart.
    fig, ax = plt.subplots(figsize=(7.80, 3.10), dpi=120)
    fig.subplots_adjust(left=0.115, right=0.975, bottom=0.19, top=0.77)
    x = np.arange(len(FIG7_VALUES))
    bars = ax.bar(x, FIG7_VALUES, color=FIG7_COLORS, width=0.55,
                  edgecolor="#1f1f1f", linewidth=0.65, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(FIG7_LABELS, fontsize=7.3)
    ax.set_ylim(0, 0.0130)
    ax.set_yticks(np.arange(0, 0.0121, 0.002))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3f"))
    ax.set_ylabel("Mean Paired Change in Native Fitness (Δ)", fontsize=8.5, labelpad=8)
    ax.set_xlabel("Paired Prototype Contrast", fontsize=8.0, labelpad=6)
    ax.set_title("P1–P4 Matched Comparisons: Mean Paired Change in Native Fitness",
                 fontsize=10.6, fontweight="normal", pad=12)
    ax.grid(True, axis="y", color="#D5D5D5", linestyle="--", linewidth=0.55)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#222222")
        spine.set_linewidth(0.75)
    ax.tick_params(axis="both", colors=TEXT, length=0, pad=4, labelsize=7.8)
    for rect, val in zip(bars, FIG7_VALUES):
        ax.text(rect.get_x() + rect.get_width()/2, rect.get_height() + 0.00015,
                f"+{val:.5f}", ha="center", va="bottom", fontsize=8.0, color=TEXT)
    ax.annotate(
        "P4-TA and P3 yield identical primary endpoint results (+0.01010 vs P1)",
        xy=(4.22, FIG7_VALUES[4] + 0.00020), xycoords="data",
        xytext=(2.9, 0.01245), textcoords="data",
        ha="center", va="center", fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF",
                  edgecolor=ORANGE, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color="#111111", linewidth=1.0,
                        shrinkA=4, shrinkB=4),
        zorder=5,
    )
    add_cyan_frame(fig)
    path = outdir / "Fig7_P1_P4_Matched_Native_Fitness_PYTHON.png"
    google_sans_path = apply_google_sans(fig)
    fig.savefig(path, dpi=dpi, bbox_inches=None, facecolor=WHITE, metadata={
        "Title": "P1–P4 Matched Comparisons: Mean Paired Change in Native Fitness",
        "Software": "Python / Matplotlib",
        "Data provenance": "Bar values transcribed from numeric labels printed on poster.",
    })
    return _finish(fig, path)


def _finish(fig: plt.Figure, path: Path) -> Path:
    # The caller controls optional interactive display. Keep figures open until
    # all outputs are generated; close after save only in non-show mode.
    fig.canvas.draw()
    return path


def write_data_csv(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["figure", "series", "x", "y", "source_note"])
        for x, y in zip(FIG4_RUNS, FIG4_ADAPTIVE):
            w.writerow(["Fig4", "Adaptive", f"{x:.3f}", f"{y:.5f}", "Digitized approx. from poster raster"])
        for x, y in zip(FIG4_RUNS, FIG4_BASELINE):
            w.writerow(["Fig4", "Baseline", f"{x:.3f}", f"{y:.5f}", "Digitized approx. from poster raster"])
        for x, y in zip(FIG5_ADAPTIVE_X, FIG5_ADAPTIVE_Y):
            w.writerow(["Fig5", "Adaptive", f"{x:.3f}", f"{y:.5f}", "Digitized approx. from poster raster"])
        for x, y in zip(FIG5_BASELINE_X, FIG5_BASELINE_Y):
            w.writerow(["Fig5", "Baseline", f"{x:.3f}", f"{y:.5f}", "Digitized approx. from poster raster"])
        for label, x, lo, hi in zip(FIG6_LABELS, FIG6_ESTIMATES, FIG6_LOWER, FIG6_UPPER):
            w.writerow(["Fig6", label, f"{lo:.5f}", f"{x:.5f}", "CI lower; estimate stored as y; upper=" + f"{hi:.5f}"])
        for label, value in zip(FIG7_LABELS, FIG7_VALUES):
            w.writerow(["Fig7", label, "", f"{value:.5f}", "Transcribed from poster numeric label"])


def make_contact_sheet(paths: list[Path], outpath: Path) -> None:
    thumbs = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        im.thumbnail((1050, 620), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (1080, 680), WHITE)
        canvas.paste(im, ((1080-im.width)//2, 18))
        draw = ImageDraw.Draw(canvas)
        draw.text((24, 648), p.stem.replace("_PYTHON", ""), fill="#222222")
        thumbs.append(canvas)
    contact = Image.new("RGB", (2160, 1360), "#EAF2F8")
    positions = [(0,0), (1080,0), (0,680), (1080,680)]
    for im, pos in zip(thumbs, positions):
        contact.paste(im, pos)
    contact.save(outpath, format="PNG", optimize=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Python/Matplotlib redraws of AmphiMize poster graphs.")
    parser.add_argument("--outdir", default="amphimize_python_graphs", help="Output folder (default: amphimize_python_graphs)")
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution (default: 300; use 400 for print)")
    parser.add_argument("--show", action="store_true", help="Open chart windows after generating PNGs")
    args = parser.parse_args()
    if args.dpi < 100 or args.dpi > 800:
        parser.error("--dpi must be between 100 and 800")

    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    outputs = [
        make_fig4(outdir, args.dpi),
        make_fig5(outdir, args.dpi),
        make_fig6(outdir, args.dpi),
        make_fig7(outdir, args.dpi),
    ]
    data_csv = outdir / "digitized_values_used.csv"
    write_data_csv(data_csv)
    contact = outdir / "Python_Generated_Graphs_Contact_Sheet.png"
    make_contact_sheet(outputs, contact)

    manifest = {
        "generator": "Python / Matplotlib",
        "matplotlib_version": matplotlib.__version__,
        "dpi": args.dpi,
        "font_family_requested": "Arial (fallback Helvetica, Liberation Sans, DejaVu Sans)",
        "outputs": [p.name for p in outputs] + [contact.name, data_csv.name],
        "data_provenance": {
            "Fig4": "Approximate values digitized from the supplied poster raster.",
            "Fig5": "Approximate scatter-marker coordinates digitized from the supplied poster raster.",
            "Fig6": "Approximate estimate and confidence-interval endpoints digitized from the supplied poster raster.",
            "Fig7": "Values transcribed from the six numeric labels printed on the supplied poster.",
        },
        "warning": "These are Python-generated redraws. They do not prove the original poster graphs were originally authored in Python. Replace digitized values with raw source data for exact research plots.",
    }
    from matplotlib import font_manager
    manifest["font_resolution"] = {
        "requested": "Arial-like sans serif",
        "resolved_file": font_manager.findfont(plt.rcParams["font.sans-serif"][0]),
        "note": "The PDF chart panels are raster artwork, so the original font metadata is not embedded."
    }
    manifest["sha256"] = {
        p.name: sha256_file(p) for p in outputs + [contact, data_csv]
    }
    manifest_path = outdir / "generation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"[OK] Generated {len(outputs)} Python/Matplotlib charts at {args.dpi} DPI")
    for p in outputs:
        with Image.open(p) as im:
            print(f"[OK] {p}  {im.width}x{im.height}px")
    print(f"[OK] Contact sheet: {contact}")
    print(f"[OK] Data CSV:      {data_csv}")
    print(f"[OK] Manifest:      {manifest_path}")
    print("[NOTE] Figures 4-6 are approximate raster-digitized redraws; Figure 7 values were transcribed from poster labels.")
    print("[NOTE] Do not describe digitized values as original raw measurements.")

    if args.show:
        plt.show()
    else:
        plt.close("all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
