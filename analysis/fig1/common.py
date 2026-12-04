"""Shared config and helpers for Figure 1 (novel task + learnability).

Data source (confirmed in repo): the cleaned trial-level dataframe produced by
`6_data_cleaning.py`, one row per trial:
    /Users/rebekahzhang/data/behavior_data/exp2/trials_cleaned.csv
and the matching per-session log:
    /Users/rebekahzhang/data/behavior_data/exp2/sessions_cleaned.csv

We reuse this loader output rather than reparsing raw events (per the brief, §2).
Scale sanity check on load: 31 mice, 593,721 trials (Short 'l'? no -> 's' 14 mice
/ 290,400; Long 'l' 17 mice / 303,321).

Key columns used here:
    mouse        mouse ID
    group        's' (Short BG) or 'l' (Long BG)
    dir          session ID (unique per session)
    session      within-mouse training-day index (0..N, the ordering axis)
    time_waited  cue_off -> decision, the WAIT (primary timing variable, seconds)
    reward       current-trial reward, 0.0 or 5.0
    miss_trial   True if no decision within 60 s
    bg_repeats   # background restarts (BG-violation count)
    num_bg_licks # licks during background period
"""

import os

import numpy as np
import pandas as pd

# =============================================================================
# Paths
# =============================================================================

DATA_DIR = '/Users/rebekahzhang/data/behavior_data'
EXP = 'exp2'
DATA_FOLDER = os.path.join(DATA_DIR, EXP)

TRIALS_PATH = os.path.join(DATA_FOLDER, 'trials_cleaned.csv')
SESSIONS_PATH = os.path.join(DATA_FOLDER, 'sessions_cleaned.csv')

# Output locations: analysis outputs live alongside the data root (large + regenerable),
# but NOT inside exp2/ (that holds raw deposited data). REPO_ROOT kept for locating
# sibling code (e.g. delta_t_analysis).
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUTPUT_ROOT = os.path.join(DATA_DIR, 'analysis')      # /Users/.../behavior_data/analysis
RESULTS_DIR = os.path.join(OUTPUT_ROOT, 'results')
FIG_DIR = os.path.join(OUTPUT_ROOT, 'figures', 'fig1')

for _d in (RESULTS_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)

# =============================================================================
# Plot styling (matches repo conventions in 6_data_cleaning.py)
# =============================================================================

GROUP_LABELS = {'s': 'Short BG', 'l': 'Long BG'}
PALETTE = {'s': '#ffb400', 'l': '#9080ff'}
MARKERS = {'s': 'o', 'l': 's'}
GROUP_ORDER = ['s', 'l']

# =============================================================================
# Task / reward model constants (from brief §1)
# =============================================================================

REWARD_VOLUME = 5.0          # R, reward size used in the rate function
CONSUMPTION_S = 3.0          # t_c, fixed consumption period
MAX_WAIT_S = 60.0            # max wait before a miss
BG_MEAN_S = {'s': 1.0, 'l': 5.0}   # t_bg per group (Short / Long)

# Reproducibility
RANDOM_SEED = 0


def reward_prob(t):
    """p(t) = 0.9 * (1 - exp(-t/3)); reward probability as a function of wait t (s)."""
    t = np.asarray(t, dtype=float)
    return 0.9 * (1.0 - np.exp(-t / 3.0))


def reward_rate(t_w, t_bg, R=REWARD_VOLUME, t_c=CONSUMPTION_S):
    """rate(t_w) = p(t_w) * R / (t_bg + t_w + t_c)."""
    t_w = np.asarray(t_w, dtype=float)
    return reward_prob(t_w) * R / (t_bg + t_w + t_c)


def optimal_wait(t_bg, R=REWARD_VOLUME, t_c=CONSUMPTION_S,
                 max_wait=MAX_WAIT_S, n=200001):
    """Numerically maximize reward_rate over t_w in [0, max_wait]. Returns (t_opt, rate_opt)."""
    grid = np.linspace(0.0, max_wait, n)
    rate = reward_rate(grid, t_bg, R, t_c)
    i = int(np.argmax(rate))
    return float(grid[i]), float(rate[i])


# =============================================================================
# Data loading
# =============================================================================

# Minimal column set for Figure 1 — keeps the ~560 MB file load light.
FIG1_COLS = ['mouse', 'group', 'dir', 'session', 'time_waited',
             'reward', 'miss_trial', 'bg_repeats', 'num_bg_licks']


def drop_stall_trials(path, cols):
    """read_csv(path, usecols=cols) minus task-program stall trials (column `stall`, see
    task_timing.py), when the table has the flag. Fig 1 uses no cross-trial history, so dropping
    the rows is enough."""
    have = pd.read_csv(path, nrows=0).columns
    use = list(dict.fromkeys(list(cols) + (['stall'] if 'stall' in have else [])))
    df = pd.read_csv(path, usecols=use)
    if 'stall' in df.columns:
        st = df['stall'].astype(bool)
        print(f"[stall] dropped {int(st.sum()):,} task-program stall trials ({st.mean():.2%})")
        df = df.loc[~st].drop(columns='stall').reset_index(drop=True)
    return df


def load_trials(cols=FIG1_COLS, verify_scale=True):
    """Load the cleaned trial dataframe (one row per trial) with only the needed columns.
    Task-program stall trials are dropped."""
    df = drop_stall_trials(TRIALS_PATH, cols)
    if verify_scale:
        n_mice = df['mouse'].nunique()
        print(f"[load_trials] {len(df):,} trials, {n_mice} mice, "
              f"sessions {df['session'].min()}-{df['session'].max()}")
        by_g = df.groupby('group')['mouse'].nunique()
        print(f"[load_trials] mice per group: {by_g.to_dict()}")
    return df


def load_sessions():
    """Load the cleaned per-session log."""
    return pd.read_csv(SESSIONS_PATH)


def late_sessions(trials, frac=3):
    """Keep each mouse's last 1/`frac` of sessions — the 'trained behavior' proxy.

    Used wherever Figure 1/2 wants settled (late) behavior instead of the whole
    training history. Operates per mouse on the `session` ordering axis.
    """
    out = []
    for _, d in trials.groupby('mouse'):
        keep = np.sort(d['session'].unique())
        n_late = int(np.ceil(len(keep) / frac))
        out.append(d[d['session'].isin(keep[-n_late:])])
    return pd.concat(out, ignore_index=True)


def sem(x):
    """Standard error of the mean, ignoring NaNs; NaN if <2 finite values."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return np.nan
    return x.std(ddof=1) / np.sqrt(x.size)


def stars(p):
    """Significance stars for a p-value: *** <.001, ** <.01, * <.05, else n.s."""
    if not np.isfinite(p):
        return 'n/a'
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'
