"""Shared config and loaders for the two-cohort (Short + Long) behavior talk figures.

The Short-only committee-talk code (analysis/short_only) is pinned to the 14-mouse cohort and
asserts on it. These scripts redo its sb6 / sb8 slides on the current cohort, both groups:
33 mice (15 Short, 18 Long; 6_data_cleaning.py since 2026-11-16).

Style, outcome colors and the paired statistics are reused from short_only/so_common so the
slides read as one series. Group colors are fig1's (Short amber, Long periwinkle).

Trial conventions (same as cheerios / sb8, plus the 2026-11 stall and run rules):
  - misses are dropped first, so "previous trial" = the previous non-missed trial;
  - history never crosses a run (dir, block_num): a stitched session's second run starts fresh;
  - task-program stall trials (`stall`) stay in the sequence as HISTORY but are dropped as
    OUTCOMES (memory: task-program-stalls);
  - trained window = each mouse's last third of sessions (fig1 common.late_sessions).
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'short_only'))
import so_common as S   # noqa: E402  rcParams (talk style), colors, stats helpers

C1 = S.C1
GROUPS = ['s', 'l']
GROUP_NAME = {'s': 'Short', 'l': 'Long'}
GROUP_COL = dict(C1.PALETTE)            # Short amber, Long periwinkle
N_MICE = {'s': 15, 'l': 18}
BG_RANGE = {'s': (0.8, 1.2), 'l': (4.0, 6.0)}

OUTCOME, OUTCOME_LAB = S.OUTCOME, S.OUTCOME_LAB
GRAND, NLIGHT, BAND = S.GRAND, S.NLIGHT, S.BAND
R2M_WINDOW, R2M_MIN = S.R2M_WINDOW, S.R2M_MIN      # centered 100-trial moving median, min 20
MAX_WAIT = C1.MAX_WAIT_S
RANDOM_SEED = C1.RANDOM_SEED

RESULTS_DIR = os.path.join(C1.OUTPUT_ROOT, 'results', 'behavior_talk')
FIG_DIR = os.path.join(C1.OUTPUT_ROOT, 'figures', 'behavior_talk')
for _d in (RESULTS_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)

paired_wilcoxon = S.paired_wilcoxon
one_sample_wilcoxon = S.one_sample_wilcoxon
stars = S.stars
panel = S.panel
sig_bracket = S.sig_bracket
late_sessions = C1.late_sessions
reward_prob = C1.reward_prob


def tint(color, f=0.55):
    """Mix `color` with white by fraction f (0 = color, 1 = white)."""
    r, g, b = to_rgb(color)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def save(fig, name):
    """PNG only (memory: png-only-figures)."""
    path = os.path.join(FIG_DIR, f'{name}.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {path}')


def holm(pvals):
    pv = np.asarray(pvals, float)
    adj, run_ = np.empty_like(pv), 0.0
    for rank, i in enumerate(np.argsort(pv)):
        run_ = max(run_, min(1.0, (len(pv) - rank) * pv[i]))
        adj[i] = run_
    return adj


BASE_COLS = ['mouse', 'group', 'dir', 'session', 'session_trial_num', 'block_num',
             'time_waited', 'reward', 'miss_trial', 'stall']


def load_trials(extra=(), verbose=True):
    """trials_cleaned.csv, both groups, stall rows KEPT (flagged) so they can serve as history."""
    cols = list(dict.fromkeys(BASE_COLS + list(extra)))
    df = pd.read_csv(C1.TRIALS_PATH, usecols=cols)
    df['miss_trial'] = df['miss_trial'].astype(bool)
    df['stall'] = df['stall'].astype(bool)
    df['session_trial_num'] = df['session_trial_num'].astype(int)
    df['block_num'] = df['block_num'].fillna(0).astype(int)
    n = df.groupby('group')['mouse'].nunique().to_dict()
    assert n == N_MICE, f'expected {N_MICE} mice per group, got {n}'
    df = df.sort_values(['mouse', 'dir', 'block_num', 'session_trial_num']).reset_index(drop=True)
    if verbose:
        print(f'[load_trials] {len(df):,} trials, {df.mouse.nunique()} mice {n}, '
              f'{df.dir.nunique()} sessions; {int(df.stall.sum()):,} stall trials kept as history')
    return df


def add_history(df, n_lag=5):
    """Non-missed trials only, in order within each run (dir, block_num). Adds:
        rewarded, prev_rewarded, prev_wait, R1..R<n_lag> (outcome k non-missed trials back),
        trial_num (position in the session's non-missed sequence),
        excess = wait(n) - moving_median(n-1)   (cheerios bn_reward_wait_r2m.add_excess, per run).
    Stall rows stay in (history); drop them from the TARGETS with `~stall`."""
    d = df[~df['miss_trial']].copy()
    d['rewarded'] = (d['reward'] > 0).astype(int)
    g = d.groupby(['dir', 'block_num'], sort=False)
    d['prev_rewarded'] = g['rewarded'].shift(1)
    d['prev_wait'] = g['time_waited'].shift(1)
    for k in range(1, n_lag + 1):
        d[f'R{k}'] = g['rewarded'].shift(k)
    med = g['time_waited'].transform(
        lambda w: w.rolling(R2M_WINDOW, center=True, min_periods=R2M_MIN).median())
    d['excess'] = d['time_waited'] - med.groupby([d['dir'], d['block_num']]).shift(1)
    d['trial_num'] = d.groupby('dir').cumcount()
    return d
