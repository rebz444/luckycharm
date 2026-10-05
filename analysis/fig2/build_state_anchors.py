"""Item 3 (runs FIRST) — build state-tagged 'last lick' anchors from raw events.

The precomputed `time_waited_since_last_lick` is state-blind: it pools every lick in
the block, so "the last lick" mixes background-restart licks, consumption licks, and
decision licks. We split it into two anchors that are each meaningful (per Rebekah's
scoping):

  time_waited_since_last_BG_lick
      = decision (or trial-end, for misses) minus the time of the LAST in_background
        lick WITHIN THE CURRENT TRIAL'S OWN background period.
        -> residual-BG + wait after the mouse's final restart (restart / own-licking
           timing). NaN on good trials and any trial with no background lick. Cross-trial
           background licks are deliberately excluded (too much happens in between).

  time_waited_since_last_consumption_lick
      = decision (or trial-end) minus the time of the LAST in_consumption lick of the
        IMMEDIATELY PRECEDING trial (reward-clock timing).
        -> defined only when trial n-1 is adjacent, same block, a non-miss, and actually
           had a consumption lick. NaN otherwise (no consumption to time from; never
           glued across a miss).

Both are elapsed-to-decision (hits) or elapsed-to-trial-end (misses), matching the
convention of the existing anchor columns (session_processing_helper._compute_time_since_anchor)
so they slot straight into the CV/hazard machinery.

Output: results/state_tagged_anchors.parquet, keyed by (dir, session_trial_num).

Run:  python analysis/fig2/build_state_anchors.py
"""

import os
import sys

import numpy as np
import pandas as pd

import common as C

DATA_FOLDER = C.DATA_FOLDER
OUT_PATH = os.path.join(C.RESULTS_DIR, 'state_tagged_anchors.csv')

EVENT_COLS = ['session_time', 'state', 'value', 'key', 'session_trial_num', 'block_num']


def _events_path(d):
    return os.path.join(DATA_FOLDER, d, f'events_processed_{d}.csv')


def session_anchors(ev):
    """Compute the two state-tagged anchors for one session's events dataframe.

    Returns a DataFrame with columns: session_trial_num,
    time_waited_since_last_BG_lick, time_waited_since_last_consumption_lick.
    """
    ev = ev.copy()
    ev['session_trial_num'] = ev['session_trial_num'].astype('Int64')
    licks = ev[(ev['key'] == 'lick') & (ev['value'] == 1)]

    # Per-trial event landmarks (all in absolute session_time).
    decision = (licks[licks['state'] == 'in_wait']
                .groupby('session_trial_num')['session_time'].min())          # first wait lick
    last_bg = (licks[licks['state'] == 'in_background']
               .groupby('session_trial_num')['session_time'].max())           # last bg lick (this trial)
    last_cons = (licks[licks['state'] == 'in_consumption']
                 .groupby('session_trial_num')['session_time'].max())         # last consumption lick
    trial_end = (ev[(ev['key'] == 'trial') & (ev['value'] == 0)]
                 .groupby('session_trial_num')['session_time'].max())
    block = ev.groupby('session_trial_num')['block_num'].first()

    tnums = np.sort([t for t in ev['session_trial_num'].dropna().unique()])
    out = pd.DataFrame({'session_trial_num': tnums}).set_index('session_trial_num')
    out['decision'] = decision
    out['last_bg'] = last_bg
    out['last_cons'] = last_cons
    out['trial_end'] = trial_end
    out['block'] = block

    # Anchor event time = decision lick (hit) or trial end (miss/censored).
    out['anchor_event'] = out['decision'].where(out['decision'].notna(), out['trial_end'])

    # --- BG-lick anchor (within current trial) -------------------------------
    out['time_waited_since_last_BG_lick'] = out['anchor_event'] - out['last_bg']

    # --- consumption-lick anchor (immediately preceding adjacent non-miss) ----
    out = out.sort_index()
    prev_cons = out['last_cons'].shift(1)
    prev_block = out['block'].shift(1)
    prev_tnum = pd.Series(out.index, index=out.index).shift(1)
    adjacent = (pd.Series(out.index, index=out.index) - prev_tnum == 1) & \
               (out['block'] == prev_block) & prev_cons.notna()
    cons_anchor = out['anchor_event'] - prev_cons
    out['time_waited_since_last_consumption_lick'] = cons_anchor.where(adjacent, np.nan)

    return out.reset_index()[['session_trial_num',
                              'time_waited_since_last_BG_lick',
                              'time_waited_since_last_consumption_lick']]


def main():
    dirs = pd.read_csv(C.TRIALS_PATH, usecols=['dir'])['dir'].unique()
    print(f"Building state-tagged anchors for {len(dirs)} sessions ...")

    frames = []
    skipped = []
    for i, d in enumerate(dirs):
        path = _events_path(d)
        if not os.path.exists(path):
            skipped.append(d)
            continue
        try:
            ev = pd.read_csv(path, usecols=EVENT_COLS)
        except ValueError:
            ev = pd.read_csv(path)[EVENT_COLS]
        res = session_anchors(ev)
        res['dir'] = d
        frames.append(res)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(dirs)} sessions")

    all_anchors = pd.concat(frames, ignore_index=True)
    all_anchors = all_anchors[['dir', 'session_trial_num',
                               'time_waited_since_last_BG_lick',
                               'time_waited_since_last_consumption_lick']]
    all_anchors.to_csv(OUT_PATH, index=False)

    print(f"\nSaved {OUT_PATH}  ({len(all_anchors):,} trials)")
    if skipped:
        print(f"  WARNING: {len(skipped)} sessions had no events file (skipped)")
    for col in ('time_waited_since_last_BG_lick', 'time_waited_since_last_consumption_lick'):
        v = all_anchors[col]
        print(f"  {col}: {v.notna().sum():,} non-NaN ({v.notna().mean():.1%}); "
              f"median {v.median():.3f}s")


if __name__ == '__main__':
    sys.exit(main())
