"""Follow-up Q5 — do mice predict cue_off, and do they re-time a fixed interval per lick?

Two predictions of the "anticipate cue_off by timing the BG duration" account:

  P1  The first lick from cue_on should cluster near the BG duration (~1 s Short / ~5 s Long),
      i.e. mice lick around when they expect cue_off. We plot the first-lick density (from
      cue_on) per group against the drawn-BG distribution.

  P2  RESTART DYNAMICS. When a lick lands inside the cue period (before the true, jittered
      cue_off), the BG timer restarts and the mouse must wait another BG duration. Where does
      the NEXT lick land? If the mouse re-times a FIXED interval from each lick, successive
      inter-lick intervals (ILIs) during background should stay ~constant (~BG mean), not grow.
      We compute consecutive background ILIs and compare ILI_1 vs ILI_2 vs ILI_3 ...

P2 needs raw events. Output: results/cueoff_prediction_ili.csv + figure cueoff_prediction.png

Run:  python analysis/fig2/cueoff_prediction.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C
import anchors as A

BG_MEAN = {'s': 1.0, 'l': 5.0}
BG_RANGE = {'s': (0.8, 1.2), 'l': (4.0, 6.0)}     # +/-20% drawn range
MAX_RESTART_IDX = 4
BOUT_GAP = 0.5      # s; licks separated by > this start a new bout (a new timing attempt)
EVENT_COLS = ['session_time', 'state', 'value', 'key', 'session_trial_num', 'trial_time']


def _events_path(d):
    return os.path.join(C.DATA_FOLDER, d, f'events_processed_{d}.csv')


def _bout_onsets(t):
    """Collapse a sorted lick-time array into bout-onset times (gap > BOUT_GAP = new bout)."""
    if t.size == 0:
        return t
    new_bout = np.concatenate([[True], np.diff(t) > BOUT_GAP])
    return t[new_bout]


def collect_bg_ilis(dirs):
    """Inter-BOUT intervals during background, keyed by restart (bout-gap) index.

    Collapses within-bout licks (~6 Hz) first, so each interval is a genuine re-timing
    attempt: the gap from one lick bout to the next while the background keeps restarting.
    """
    ili_rows, first_rows = [], []
    for i, d in enumerate(dirs):
        path = _events_path(d)
        if not os.path.exists(path):
            continue
        ev = pd.read_csv(path, usecols=EVENT_COLS)
        licks = ev[(ev['key'] == 'lick') & (ev['value'] == 1)]
        bg = licks[licks['state'] == 'in_background']
        for tnum, g in bg.groupby('session_trial_num'):
            onsets = _bout_onsets(np.sort(g['trial_time'].values))
            if onsets.size == 0:
                continue
            first_rows.append(onsets[0])                  # first bout onset from cue_on
            for k, v in enumerate(np.diff(onsets)):
                if k < MAX_RESTART_IDX:
                    ili_rows.append({'restart_idx': k + 1, 'ili': v})
        if (i + 1) % 150 == 0:
            print(f"  {i + 1}/{len(dirs)} sessions")
    return pd.DataFrame(ili_rows), np.array(first_rows)


def main():
    df = pd.read_csv(C.TRIALS_PATH,
                     usecols=['mouse', 'group', 'session', 'dir', 'first_lick', 'miss_trial'])
    late = C.SESSION_SETS['last_third'](df)
    late = late[~late['miss_trial'].astype(bool)]

    # P1 — first-lick-from-cue_on density (uses the trial-level `first_lick` column directly)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    print("=== P1 — first-lick (from cue_on) vs BG duration ===")
    for j, g in enumerate(C.GROUP_ORDER):
        fl = late.loc[late['group'] == g, 'first_lick'].dropna()
        fl = fl[(fl > 0) & (fl < np.quantile(fl, 0.99))]
        ax = axes[0, j]
        ax.hist(fl, bins=80, color=C.PALETTE[g], alpha=0.7, density=True)
        ax.axvline(BG_MEAN[g], color='k', ls='--', lw=2, label=f'mean BG {BG_MEAN[g]}s')
        ax.axvspan(*BG_RANGE[g], color='green', alpha=0.12, label='drawn BG range')
        mode = fl.round(1).mode().iloc[0]
        ax.axvline(fl.median(), color='red', ls=':', lw=1.5, label=f'median {fl.median():.2f}s')
        ax.set_xlim(0, BG_MEAN[g] * 3)
        ax.set_title(f'{C.GROUP_LABELS[g]} — first lick from cue_on (median {fl.median():.2f}s, mode~{mode}s)')
        ax.set_xlabel('first lick time from cue_on (s)'); ax.legend(fontsize=7)
        print(f"  {C.GROUP_LABELS[g]}: first-lick median {fl.median():.2f}s, "
              f"mode ~{mode}s (BG mean {BG_MEAN[g]}s)")

    # P2 — restart inter-lick intervals
    dirs = late['dir'].unique()
    print(f"\n=== P2 — restart dynamics ({len(dirs)} sessions) ===")
    ili = []
    first = {}
    for g in C.GROUP_ORDER:
        gdirs = late.loc[late['group'] == g, 'dir'].unique()
        print(f"  collecting {C.GROUP_LABELS[g]} ({len(gdirs)} sessions)...")
        ili_g, first_g = collect_bg_ilis(gdirs)
        ili_g['group'] = g
        ili.append(ili_g)
        first[g] = first_g
    ili = pd.concat(ili, ignore_index=True)
    ili.to_csv(os.path.join(A.RESULTS_DIR, 'cueoff_prediction_ili.csv'), index=False)

    for j, g in enumerate(C.GROUP_ORDER):
        ax = axes[1, j]
        s = ili[ili['group'] == g]
        stats = s.groupby('restart_idx')['ili'].agg(['median', 'count', A.sem])
        for k in range(1, MAX_RESTART_IDX + 1):
            sub = s.loc[s['restart_idx'] == k, 'ili']
            sub = sub[sub < np.quantile(sub, 0.97)] if len(sub) else sub
            if len(sub):
                ax.hist(sub, bins=60, histtype='step', density=True, lw=1.5,
                        label=f'ILI {k} (med {sub.median():.2f}s, n={len(sub)})')
        ax.axvline(BG_MEAN[g], color='k', ls='--', lw=2, label=f'BG mean {BG_MEAN[g]}s')
        ax.set_xlim(0, BG_MEAN[g] * 3)
        ax.set_xlabel('inter-BOUT interval during background (s)')
        ax.set_title(f'{C.GROUP_LABELS[g]} — successive restart inter-bout intervals')
        ax.legend(fontsize=7)
        print(f"  {C.GROUP_LABELS[g]} median inter-bout interval by restart index:")
        print("   ", {int(k): round(v, 2) for k, v in stats['median'].items()})

    fig.suptitle('Q5 — cue_off prediction (top: first-lick density) & restart re-timing '
                 '(bottom: successive ILIs)', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = os.path.join(A.FIG_DIR, 'cueoff_prediction.png')
    fig.savefig(out, dpi=200); plt.close(fig)
    print(f"\n  saved {out}")


if __name__ == '__main__':
    main()
