"""Shared config and helpers for Figure 2 (behavioral strategy).

Data source (same as Figure 1): the cleaned trial-level dataframe produced by
`6_data_cleaning.py`, one row per trial:
    /Users/rebekahzhang/data/behavior_data/exp2/trials_cleaned.csv

Per the brief (§6), Figure 2 analyses are restricted to "trained" behavior. There
is no separate expert/novice criterion; we use two trained-mouse proxies:
    - ALL sessions per mouse
    - the LAST 1/3 of each mouse's training sessions (the robust proxy used for
      the Fig 1 empirical-waits panel)

We reuse the Fig 1 `common` module for the reward model + styling so the optimum
values and group colors stay identical across figures.

Key columns used here:
    mouse        mouse ID
    group        's' (Short BG) or 'l' (Long BG)
    session      within-mouse training-day index (0..N)
    dir          session ID (unique per session)
    time_waited  cue_off -> decision, the WAIT (primary timing variable, seconds)
    miss_trial   True if no decision within 60 s (capped at 60 s)
    good_trial   True iff no background licks AND not a miss (clean trial)
"""

import importlib.util
import os

import numpy as np
import pandas as pd

# Reuse Figure 1's common module (reward model, group styling, paths, sem()).
# Load it by path under a distinct name to avoid clashing with this `common`.
_FIG1_COMMON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'fig1', 'common.py')
_spec = importlib.util.spec_from_file_location('fig1_common', _FIG1_COMMON)
C1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C1)

# --- re-export the shared pieces under the same names ---------------------
DATA_FOLDER = C1.DATA_FOLDER
TRIALS_PATH = C1.TRIALS_PATH
SESSIONS_PATH = C1.SESSIONS_PATH
RESULTS_DIR = C1.RESULTS_DIR

GROUP_LABELS = C1.GROUP_LABELS
PALETTE = C1.PALETTE
MARKERS = C1.MARKERS
GROUP_ORDER = C1.GROUP_ORDER

BG_MEAN_S = C1.BG_MEAN_S
MAX_WAIT_S = C1.MAX_WAIT_S
RANDOM_SEED = C1.RANDOM_SEED

reward_prob = C1.reward_prob
reward_rate = C1.reward_rate
optimal_wait = C1.optimal_wait
sem = C1.sem

# Fig 2 figures live in their own subdir (under the data folder, not the repo).
REPO_ROOT = C1.REPO_ROOT
FIG_DIR = os.path.join(C1.OUTPUT_ROOT, 'figures', 'fig2')
os.makedirs(FIG_DIR, exist_ok=True)

# Per-group reward-rate optimum (seconds), derived numerically (matches Fig 1).
OPTIMA = {g: optimal_wait(BG_MEAN_S[g])[0] for g in GROUP_ORDER}


# =============================================================================
# Data loading / trial selection
# =============================================================================

FIG2_COLS = ['mouse', 'group', 'session', 'dir',
             'time_waited', 'miss_trial', 'good_trial']


def drop_stall_trials(path, cols):
    """read_csv(path, usecols=cols) minus task-program stall trials (column `stall`, see
    task_timing.py), when the table has the flag. Safe for scripts whose history comes from the
    pipeline's previous_trial_* columns, or that pair n with n+1 only when session_trial_num is
    consecutive (a dropped trial breaks the pair). Not for code that builds lags by shifting."""
    have = pd.read_csv(path, nrows=0).columns
    use = list(dict.fromkeys(list(cols) + (['stall'] if 'stall' in have else [])))
    df = pd.read_csv(path, usecols=use)
    if 'stall' in df.columns:
        st = df['stall'].astype(bool)
        print(f"[stall] dropped {int(st.sum()):,} task-program stall trials ({st.mean():.2%})")
        df = df.loc[~st].drop(columns='stall').reset_index(drop=True)
    return df


def load_trials(cols=FIG2_COLS, verify_scale=True, drop_stall=True):
    """Load the cleaned trial dataframe with only the columns Fig 2 needs. Stall trials are dropped
    unless drop_stall=False, which the GLM-HMM scripts use: build_design makes lags by shifting
    within each sequence, so dropping rows would break sequences, and the shipped labels were fit
    with every trial."""
    df = (drop_stall_trials(TRIALS_PATH, cols) if drop_stall
          else pd.read_csv(TRIALS_PATH, usecols=list(cols)))
    if verify_scale:
        print(f"[load_trials] {len(df):,} trials, {df['mouse'].nunique()} mice, "
              f"sessions {df['session'].min()}-{df['session'].max()}, "
              f"miss rate {df['miss_trial'].mean():.3%}, "
              f"good_trial {df['good_trial'].mean():.1%}")
    return df


def last_third_sessions(df):
    """Keep only the last 1/3 of each mouse's training sessions.

    Per mouse: rank distinct `session` values, keep the top third (ceil(n/3)
    sessions). This is the Fig 1 'trained-mouse' proxy.
    """
    keep_keys = set()
    for mouse, g in df.groupby('mouse'):
        sess = np.sort(g['session'].unique())
        n_keep = int(np.ceil(len(sess) / 3.0))
        for s in sess[-n_keep:]:
            keep_keys.add((mouse, s))
    mask = [(m, s) in keep_keys for m, s in zip(df['mouse'], df['session'])]
    return df.loc[mask].copy()


# Session-set selectors: name -> function(df) -> filtered df.
SESSION_SETS = {
    'all_sessions': lambda df: df,
    'last_third': last_third_sessions,
}

# Trial filters (misses are ALWAYS dropped for the decomposition, per Rebekah).
# name -> function(df) -> filtered df.
TRIAL_FILTERS = {
    'all_trials': lambda df: df.loc[~df['miss_trial'].astype(bool)].copy(),
    'good_only': lambda df: df.loc[df['good_trial'].astype(bool)].copy(),
}

# Condition labels for figures/notes.
COND_LABELS = {
    ('all_sessions', 'all_trials'): 'all sessions / all trials',
    ('all_sessions', 'good_only'): 'all sessions / good trials',
    ('last_third', 'all_trials'): 'last 1/3 sessions / all trials',
    ('last_third', 'good_only'): 'last 1/3 sessions / good trials',
}
