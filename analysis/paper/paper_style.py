"""analysis/paper/paper_style.py -- shared style for the behavior paper figures (Figures 1-2).

A copy of cheerios `paper/paper_style.py` (Figures 3-5) so the two repos' figures match: full page
width 183 mm, 6.5 pt Arial, lowercase bold panel letters, PNG while the figures still change.
Adds the trial-period colors Figure 3 uses (background green, wait purple, drinking blue).
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fig1"))
import common as C  # noqa: E402  (paths and the task's reward functions)

# The paper's one output folder, shared with cheerios (Figures 3-5; there it is paths.PAPER_DIR):
# /Users/rebekahzhang/data/paper -> figures/, source_data/, assets/ (and cheerios' cache/, checks/).
OUT = os.path.join(os.path.dirname(os.path.normpath(C.DATA_DIR)), "paper")
FIGS, SRC = os.path.join(OUT, "figures"), os.path.join(OUT, "source_data")
W_IN = 183 / 25.4

GROUP = {"s": "#ffb400", "l": "#9080ff"}
GROUP_NAME = {"s": "Short", "l": "Long"}
# Trial periods, as in Figure 3 (cheerios paper/fig3_encoding_map.py PERIOD_COL / PERIOD_TXT).
PERIOD_FILL = {"background": "#bfe0c4", "wait": "#d9d2f2", "consumption": "#c6d9ee"}
PERIOD_TXT = {"background": "#3f8a52", "wait": "#6a55c2", "consumption": "#3b6ea8"}
OUTCOME = {0: "#c8463c", 1: "#2166ac"}          # after omission / after reward
INK, GRAY, LIGHT = "#272727", "#767676", "#cfcece"
# Summary marks, as Figures 3-5 draw them (2026-12-02): lines that summarize mice at 1.2 pt, small white-edged dots
# on few-point lines (none on long ones), stars at 6 pt over a flat 0.5 pt bracket, mean +- CI as a black cross.
SUMMARY_LW = 1.2
DOT = dict(ms=2.2, mec="white", mew=0.2)
STAR_PT = 6

RC = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 6.5,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.6,
    "axes.titlesize": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False, "legend.fontsize": 6, "lines.linewidth": 1.0,
}


def use():
    """Apply the paper rcParams (call after importing any module that sets its own)."""
    plt.rcParams.update(RC)


def cross(ax, x, est, lo, hi, w=0.07):
    """Mean and 95% CI as Figure 5 draws them (cheerios short_mc/smc_style.summary_bar): heavy black arm at the
    estimate, thinner black bar over the CI. Place it beside the dots it summarizes, not on top of them."""
    ax.plot([x - w, x + w], [est, est], color=INK, lw=2.4, zorder=5, solid_capstyle="round")
    ax.plot([x, x], [lo, hi], color=INK, lw=1.3, zorder=5, solid_capstyle="round")


def bracket(ax, x0, x1, y, label, dy=0.0):
    """Flat 0.5 pt line from x0 to x1 at y, the stars (or n.s.) centered above it, as in Figure 5m."""
    ax.plot([x0, x1], [y, y], color=INK, lw=0.5, zorder=5, solid_capstyle="butt")
    ax.text((x0 + x1) / 2, y + dy, label, ha="center", va="bottom", fontsize=STAR_PT, color=INK)


def letter(ax, s, dx=-0.3, dy=2):
    """Bold lowercase panel letter; dx in inches left of the axes' left edge, dy in points above its top."""
    ax.annotate(s, xy=(0, 1), xycoords="axes fraction", xytext=(dx * 72, dy), textcoords="offset points",
                fontsize=8, fontweight="bold", va="bottom", ha="right")


# PNG only while the figures are still changing (as in cheerios). For submission set
# FORMATS = ("pdf", "svg", "png").
FORMATS = ("png",)


def save(fig, name, dpi=450):
    os.makedirs(FIGS, exist_ok=True)
    for ext in FORMATS:
        fig.savefig(os.path.join(FIGS, f"{name}.{ext}"), dpi=dpi)
    plt.close(fig)
    print(f"-> {os.path.join(FIGS, name)} ({', '.join(FORMATS)})")


def source(name, df):
    os.makedirs(SRC, exist_ok=True)
    df.to_csv(os.path.join(SRC, f"{name}.csv"), index=False)
