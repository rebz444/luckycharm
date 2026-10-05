"""Shared scaffolding for Figure 2 v3 — the converged strategy test plan.

v3 (figure2_v3.md) runs four decisive tests to pick between three frameworks for
the wait behavior:
    A. single discounted target
    B. two timing populations (a censored cue_off-aiming population + a reward-aimer)
    C. timed + reactive/impulsive.

Each test is its own standalone script writing named outputs under
    figures/fig2_v3/   (PNG only, per Rebekah)
    results/fig2_v3/   (tables + a short verdict note)

We reuse the validated fig2 machinery so numbers stay consistent with the locked-in
behavior_summary results:
    common.py   -> reward model, OPTIMA, SESSION_SETS, group styling, data paths
    anchors.py  -> committed filter rules, CV estimator, state-tagged anchor loader

Global conventions carried from the plan (do not violate silently):
  - Trials = last 1/3 of each mouse's sessions (Fig 1 trained-mouse proxy).
  - Per-mouse, then aggregate; unanimity across the 31 mice is the selling point.
  - Misses excluded unless a readout explicitly needs them.
"""

import os
import sys

import numpy as np

# --- make the existing fig2 modules importable -------------------------------
_FIG2_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         'fig2')
if _FIG2_DIR not in sys.path:
    sys.path.insert(0, _FIG2_DIR)

import common as C       # analysis/fig2/common.py  (re-exports fig1/common)
import anchors as A      # analysis/fig2/anchors.py

# --- re-exports for convenience ----------------------------------------------
PALETTE = {'s': '#ffb400', 'l': '#9080ff'}    # Short = amber, Long = periwinkle
GROUP_ORDER = C.GROUP_ORDER                    # ['s', 'l']
GROUP_LABELS = C.GROUP_LABELS                  # {'s': 'Short BG', 'l': 'Long BG'}
OPTIMA = C.OPTIMA                              # {'s': ~3.86 s, 'l': ~5.03 s}
BG_MEAN_S = C.BG_MEAN_S                         # {'s': 1.0, 'l': 5.0}
RANDOM_SEED = C.RANDOM_SEED
sem = C.sem
reward_prob = C.reward_prob
reward_rate = C.reward_rate

TRIALS_PATH = C.TRIALS_PATH
DATA_FOLDER = C.DATA_FOLDER
SESSION_SETS = C.SESSION_SETS                  # 'all_sessions' / 'last_third'

# --- v3 output locations ------------------------------------------------------
RESULTS_V3 = os.path.join(C.RESULTS_DIR, 'fig2_v3')
FIG_V3 = os.path.join(os.path.dirname(C.FIG_DIR), 'fig2_v3')
for _d in (RESULTS_V3, FIG_V3):
    os.makedirs(_d, exist_ok=True)


def events_path(d):
    return os.path.join(DATA_FOLDER, d, f'events_processed_{d}.csv')


# =============================================================================
# Plot / IO helpers  (mirror analysis/fig2_v2/panels_common.py)
# =============================================================================

def apply_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
        'axes.spines.top': False, 'axes.spines.right': False,
        'figure.dpi': 120,
    })


def despine(ax, which=('top', 'right')):
    for s in which:
        ax.spines[s].set_visible(False)


def savefig(fig, name, dpi=200):
    """Save a figure as PNG into figures/fig2_v3/ (PNG only, per Rebekah)."""
    png = os.path.join(FIG_V3, name + '.png')
    fig.savefig(png, dpi=dpi, bbox_inches='tight')
    print(f"  saved {png}")


def write_note(name, lines):
    path = os.path.join(RESULTS_V3, name + '_note.txt')
    with open(path, 'w') as f:
        f.write('\n'.join(lines).rstrip() + '\n')
    print(f"  note -> {path}")
    for ln in lines:
        print('   |', ln)


def stars(p):
    if p is None or not np.isfinite(p):
        return 'n/a'
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'
