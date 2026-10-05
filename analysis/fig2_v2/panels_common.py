"""Shared scaffolding for Figure 2 v2 — the *panel* build (rev. 2 brief).

Figure 2 v2 reframes the strategy figure around one sentence:
    mice don't track the reward function — they run a context-set,
    outcome-updated, internally-anchored timing policy.

Each panel is built INDIVIDUALLY for review (no assembled multi-panel figure
yet). One panel = one script = one named, standalone output under
    figures/fig2_v2/   (PNG)
and any derived tables + a short text note under
    results/fig2_v2/

We reuse the existing, validated Figure-2 machinery (analysis/fig2):
    common.py   -> reward model, OPTIMA, SESSION_SETS, group styling, data paths
    anchors.py  -> committed filter rules, CV estimator, per-mouse CV pivots,
                   state-tagged anchor loader
so panel numbers stay identical to the locked-in behavior_summary results.

Hard constraints carried from the brief (do not violate silently):
  1. Trials = last 1/3 of each mouse's sessions (no expert criterion). Per-mouse;
     never pool trials across mice for a *statistic* (pooling only for descriptive
     density shape, clearly labelled).
  2. Panel B uses R2M-corrected dT (reuse Task-5 output), never raw w_{n+1}-w_n.
  3. No clock-speed / additive-vs-multiplicative panel.
  4. Panel D leads with outcome-resolved alignment distributions, not a CV heatmap.
  5. Show every mouse — unanimity is the selling point.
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
PALETTE = {'s': '#ffb400', 'l': '#9080ff'}    # Short = amber, Long = periwinkle (brief)
GROUP_ORDER = C.GROUP_ORDER                    # ['s', 'l']
GROUP_LABELS = C.GROUP_LABELS                  # {'s': 'Short BG', 'l': 'Long BG'}
OPTIMA = C.OPTIMA                              # {'s': 3.86 s, 'l': 5.03 s}
BG_MEAN_S = C.BG_MEAN_S
RANDOM_SEED = C.RANDOM_SEED
sem = C.sem
reward_prob = C.reward_prob
reward_rate = C.reward_rate

TRIALS_PATH = C.TRIALS_PATH
SESSION_SETS = C.SESSION_SETS                  # 'all_sessions' / 'last_third'

# --- v2 output locations ------------------------------------------------------
# RESULTS_DIR  = .../behavior_data/analysis/results
# C.FIG_DIR    = .../behavior_data/analysis/figures/fig2
RESULTS_V2 = os.path.join(C.RESULTS_DIR, 'fig2_v2')
FIG_V2 = os.path.join(os.path.dirname(C.FIG_DIR), 'fig2_v2')
for _d in (RESULTS_V2, FIG_V2):
    os.makedirs(_d, exist_ok=True)


# =============================================================================
# Plot / IO helpers
# =============================================================================

def apply_style():
    """Consistent, vector-friendly style for all v2 panels (editable PDF fonts)."""
    import matplotlib as mpl
    mpl.rcParams.update({
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        'svg.fonttype': 'none',
        'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
        'axes.spines.top': False, 'axes.spines.right': False,
        'figure.dpi': 120,
    })


def despine(ax, which=('top', 'right')):
    for s in which:
        ax.spines[s].set_visible(False)


def savefig(fig, name, dpi=200):
    """Save a panel as PNG into figures/fig2_v2/ (PNG only, per Rebekah)."""
    png = os.path.join(FIG_V2, name + '.png')
    fig.savefig(png, dpi=dpi)
    print(f"  saved {png}")


def write_note(name, lines):
    """Write the 2-3 line panel note (what it shows / key numbers / status)."""
    path = os.path.join(RESULTS_V2, name + '_note.txt')
    with open(path, 'w') as f:
        f.write('\n'.join(lines).rstrip() + '\n')
    print(f"  note -> {path}")
    for ln in lines:
        print('   |', ln)


def stars(p):
    if p is None or not np.isfinite(p):
        return 'n/a'
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'


def jitter(n, width=0.08, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    return (rng.random(n) - 0.5) * 2 * width
