"""Shared scaffolding for the Figure 2 timing-anchor / strategy battery.

Centralizes the pieces every anchor analysis reuses so the committed filter rules,
the candidate-anchor map, and the CV / hazard estimators live in one place:

  - TIMING_REFS            : label -> trial-dataframe column, for all 7 candidate anchors
                             (the 5 precomputed anchors + the 2 state-tagged anchors built
                             by build_state_anchors.py for Item 3).
  - filter_trials()        : the committed trim rules lifted verbatim from
                             timing_anchor_cv.ipynb (drop misses, bg_length <= group 97th
                             pct, bg_repeats <= cutoff, anchor time < 0.5 s = system error).
  - cv()                   : coefficient of variation (>=3 obs), matching the notebook.
  - empirical_hazard()     : binned discrete-time hazard with right-censoring, lifted from
                             hazard.ipynb (used by the hazard-shape readout, Item 1b).
  - load_anchor_trials()   : load trials_cleaned with the columns the battery needs and
                             merge the state-tagged anchors.

Reward model, group styling, OPTIMA, SESSION_SETS, sem(), RESULTS_DIR/FIG_DIR are re-used
from analysis/fig2/common.py (which itself re-exports analysis/fig1/common.py).
"""

import os

import numpy as np
import pandas as pd

import common as C   # analysis/fig2/common.py

# --- re-exports for convenience ----------------------------------------------
OPTIMA = C.OPTIMA
BG_MEAN_S = C.BG_MEAN_S
GROUP_ORDER = C.GROUP_ORDER
GROUP_LABELS = C.GROUP_LABELS
PALETTE = C.PALETTE
RESULTS_DIR = C.RESULTS_DIR
FIG_DIR = C.FIG_DIR
RANDOM_SEED = C.RANDOM_SEED
sem = C.sem
reward_prob = C.reward_prob

# --- committed filter / analysis constants (from timing_anchor_cv.ipynb) ------
BG_REPEAT_CUTOFF = {'s': 7, 'l': 15}     # max bg_repeats kept per group
MIN_TIME_SINCE_LICK = 0.5                # s; anchor times below this are system errors
MIN_SESS_TRIALS = 3                      # min trials for a per-session CV (cv() returns NaN)
MIN_TRIALS = 200                         # min usable trials for a per-mouse/anchor statistic

# --- candidate timing anchors -------------------------------------------------
# Base 5 are precomputed columns in trials_cleaned.csv; the last 2 are state-tagged
# anchors materialized by build_state_anchors.py (Item 3) and merged in load_anchor_trials.
TIMING_REFS = {
    'cue_on':                'time_waited_since_cue_on',
    'cue_off':               'time_waited',
    'last_lick':             'time_waited_since_last_lick',
    'last_lick_bout':        'time_waited_since_last_lick_bout',
    'last_reward':           'time_waited_since_last_reward',
    'last_BG_lick':          'time_waited_since_last_BG_lick',
    'last_consumption_lick': 'time_waited_since_last_consumption_lick',
}
STATE_ANCHOR_COLS = ['time_waited_since_last_BG_lick',
                     'time_waited_since_last_consumption_lick']

# Where the Item-3 precompute writes the state-tagged anchors.
STATE_ANCHOR_PATH = os.path.join(RESULTS_DIR, 'state_tagged_anchors.csv')

# Columns load_anchor_trials pulls from the (large) cleaned trial dataframe.
ANCHOR_TRIAL_COLS = [
    'mouse', 'group', 'session', 'dir', 'session_trial_num', 'block_num',
    'miss_trial', 'good_trial',
    'bg_length', 'bg_drawn', 'bg_repeats', 'num_bg_licks',
    'reward', 'previous_trial_reward', 'previous_trial_miss_trial',
    'time_waited', 'time_waited_since_cue_on', 'time_waited_since_last_lick',
    'time_waited_since_last_lick_bout', 'time_waited_since_last_reward',
]


def load_anchor_trials(merge_state=True, verify_scale=True):
    """Load trials_cleaned with the anchor-battery columns; merge state-tagged anchors.

    Misses are kept here (some readouts — e.g. hazard censoring — need them); each
    analysis applies its own filter (e.g. filter_trials) as appropriate.
    """
    df = C.drop_stall_trials(C.TRIALS_PATH, ANCHOR_TRIAL_COLS)   # history = previous_trial_*
    df['session_trial_num'] = df['session_trial_num'].astype(int)

    if merge_state:
        if not os.path.exists(STATE_ANCHOR_PATH):
            raise FileNotFoundError(
                f"State-tagged anchors not found at {STATE_ANCHOR_PATH}. "
                "Run: python analysis/fig2/build_state_anchors.py first.")
        st = pd.read_csv(STATE_ANCHOR_PATH)
        st['session_trial_num'] = st['session_trial_num'].astype(int)
        df = df.merge(st, on=['dir', 'session_trial_num'], how='left')

    if verify_scale:
        print(f"[load_anchor_trials] {len(df):,} trials, {df['mouse'].nunique()} mice, "
              f"{df['dir'].nunique()} sessions; "
              f"mice/group {df.groupby('group')['mouse'].nunique().to_dict()}")
        if merge_state:
            for col in STATE_ANCHOR_COLS:
                print(f"    {col}: {df[col].notna().sum():,} non-NaN "
                      f"({df[col].notna().mean():.1%})")
    return df


def filter_trials(df, good_only=False, keep_miss=False):
    """Committed trim rules from timing_anchor_cv.ipynb (cell 9), per group.

    Drops bg_length above the group 97th pct, bg_repeats above the group cutoff, and
    system-error trials whose last_lick / last_lick_bout anchor time is below
    MIN_TIME_SINCE_LICK. Percentile cutoffs are computed on the hit-trial set so they
    match the notebook exactly. Misses are dropped (CV/Weber) unless keep_miss=True
    (hazard readout needs them as right-censored observations). Returns a filtered copy.
    """
    base = df if keep_miss else df.loc[~df['miss_trial'].astype(bool)]
    t = base.copy()
    if good_only:
        t = t.loc[t['good_trial'].astype(bool)]

    hits = t.loc[~t['miss_trial'].astype(bool)]
    p97 = hits.groupby('group')['bg_length'].quantile(0.97)
    t = t[t['bg_length'] <= t['group'].map(p97)]

    cutoff = t['group'].map(BG_REPEAT_CUTOFF)
    t = t[t['bg_repeats'] <= cutoff]

    bad = pd.Series(False, index=t.index)
    for col in ('time_waited_since_last_lick', 'time_waited_since_last_lick_bout'):
        bad |= t[col].notna() & (t[col] < MIN_TIME_SINCE_LICK)
    return t[~bad].copy()


def cv(x):
    """Coefficient of variation; NaN if < MIN_SESS_TRIALS valid obs or zero mean.

    Lifted verbatim from timing_anchor_cv.ipynb (cell 12).
    """
    x = pd.Series(x).dropna()
    if len(x) < MIN_SESS_TRIALS or x.mean() == 0:
        return np.nan
    return x.std() / x.mean()


def empirical_hazard(times, events, edges):
    """Binned discrete-time hazard with right-censoring (from hazard.ipynb cell 15).

    times   : elapsed time from anchor to the decision (event=1) or trial end (event=0).
    events  : 1 = decision occurred in that bin (hit), 0 = censored (miss).
    edges   : bin edges (so all anchors can share a common temporal grid).

    Returns (centers, hazard) where hazard[k] = events-in-bin-k / at-risk-at-left-edge-k.
    The at-risk denominator handles censoring (Nelson-Aalen style discrete hazard).
    """
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    left, right = edges[:-1], edges[1:]
    centers = (left + right) / 2.0
    event_counts = np.array(
        [((times >= L) & (times < R) & (events == 1)).sum() for L, R in zip(left, right)])
    at_risk = np.array([(times >= L).sum() for L in left])
    hazard = event_counts / np.maximum(at_risk, 1)
    return centers, hazard


# =============================================================================
# Shared CV aggregation (used by Items 1, 3-analysis, 5) — matches the notebook
# =============================================================================

def refs_in(df, refs=None):
    """Anchor labels (in canonical order) whose column is present in df."""
    refs = refs or TIMING_REFS
    return [r for r in refs if TIMING_REFS[r] in df.columns]


def per_session_cv(trials, refs=None):
    """Long df (dir, mouse, group, reference, cv): one CV per session x anchor.

    Mirrors timing_anchor_cv.ipynb cell 12.
    """
    out = []
    for label in refs_in(trials, refs):
        col = TIMING_REFS[label]
        ps = (trials.groupby(['dir', 'mouse', 'group'])[col].apply(cv)
              .reset_index().rename(columns={col: 'cv'}))
        ps['reference'] = label
        out.append(ps)
    return pd.concat(out, ignore_index=True)


def per_mouse_cv(session_cvs):
    """Pivot of per-mouse median session-CV per anchor, with best_ref and group.

    Mirrors timing_anchor_cv.ipynb cell 17.
    """
    refs = [r for r in TIMING_REFS if r in session_cvs['reference'].unique()]
    mouse_cv = (session_cvs.groupby(['mouse', 'group', 'reference'])['cv'].median()
                .reset_index().rename(columns={'cv': 'median_cv'}))
    piv = mouse_cv.pivot_table(index='mouse', columns='reference', values='median_cv')
    piv = piv[refs]
    piv['best_ref'] = piv.idxmin(axis=1)
    grp = session_cvs[['mouse', 'group']].drop_duplicates().set_index('mouse')['group']
    piv['group'] = piv.index.map(grp)
    return piv


def best_beats_runnerup(session_cvs, mouse, refs=None):
    """Per-mouse one-sided Wilcoxon that the lowest-median-CV anchor beats the runner-up.

    Pairs anchors within session (the natural blocking unit). Returns
    (best_ref, runner_ref, p) where p tests runner-CV > best-CV across the mouse's
    sessions. NaN p if < 3 paired sessions.
    """
    from scipy.stats import wilcoxon
    sub = (session_cvs[session_cvs['mouse'] == mouse]
           .pivot_table(index='dir', columns='reference', values='cv'))
    cols = [r for r in (refs_in(_ColShim(session_cvs), refs)) if r in sub.columns]
    med = sub[cols].median().sort_values()
    if len(med) < 2:
        return (med.index[0] if len(med) else None), None, np.nan
    best, runner = med.index[0], med.index[1]
    paired = sub[[best, runner]].dropna()
    if len(paired) < 3:
        return best, runner, np.nan
    try:
        _, p = wilcoxon(paired[runner], paired[best], alternative='greater')
    except ValueError:
        p = np.nan
    return best, runner, float(p)


def bootstrap_median_cv_ci(session_cvs, mouse, ref, B=2000, seed=RANDOM_SEED, q=(2.5, 97.5)):
    """Session-cluster bootstrap CI on a mouse's median session-CV for one anchor."""
    vals = session_cvs[(session_cvs['mouse'] == mouse) &
                       (session_cvs['reference'] == ref)]['cv'].dropna().values
    if vals.size < 3:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    meds = [np.median(rng.choice(vals, vals.size, replace=True)) for _ in range(B)]
    lo, hi = np.percentile(meds, q)
    return (float(lo), float(hi))


class _ColShim:
    """Adapt a long session_cvs frame to refs_in's 'columns present' check."""
    def __init__(self, session_cvs):
        present = set(session_cvs['reference'].unique())
        self.columns = [TIMING_REFS[r] for r in TIMING_REFS if r in present]
