"""Test 1b — within-trial dynamics of successive restart licks.

For each bad trial we rank its restart bout onsets (1st, 2nd, ... re-timing attempt) and ask,
per group: as the mouse keeps restarting within a trial, does its per-cycle phase (ISI/bg_drawn)
  - change LOCATION (mean phase drifts toward/away from cue_off), and/or
  - reduce in SPREAD (SD shrinks = more stereotyped timing)?

Bout onsets (6 Hz bursts collapsed), per-cycle phase, committed bg_repeats cap -- all shared with
test1_censored_cueoff.py. NOTE the selection effect: high ranks are reached only by the (fewer,
more restart-prone) trials, and any attempt that reaches phase 1 becomes cue_off and is NOT
recorded -- so the ranks are conditioned on "hasn't hit cue_off yet." n and n_mice are annotated
so this is visible.

Output: figures/fig2_v3/test1b_restart_dynamics.png + results/fig2_v3/test1b_restart_dynamics.csv
Run:  python analysis/fig2_v3/test1b_restart_dynamics.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common_v3 as V
import test1_censored_cueoff as T

MIN_N = 50        # min onsets at a rank to plot
MIN_MICE = 8      # min contributing mice at a rank to plot
MIN_MOUSE_OBS = 5  # min onsets for a per-mouse mean at a rank


def main():
    V.apply_style()
    trials = pd.read_csv(V.TRIALS_PATH, usecols=T.TRIAL_COLS)
    trials['session_trial_num'] = trials['session_trial_num'].astype(int)
    trials = V.SESSION_SETS['last_third'](trials)
    _, onsets = T.load_bouts(trials)
    trials, onsets = T.apply_outlier_cap(trials, onsets, T.BG_REPEAT_CAP)
    onsets = onsets.sort_values(['dir', 'session_trial_num', 'trial_time'])
    onsets['rank'] = onsets.groupby(['dir', 'session_trial_num']).cumcount() + 1
    onsets['phase'] = onsets['phase'].clip(0, 1)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), sharex='col')
    rows = []
    for j, g in enumerate(V.GROUP_ORDER):
        og = onsets[onsets['group'] == g]
        tab = og.groupby('rank').agg(n=('phase', 'size'), nmice=('mouse', 'nunique'),
                                     mean=('phase', 'mean'), sd=('phase', 'std'),
                                     sem=('phase', V.sem))
        keep = tab[(tab['n'] >= MIN_N) & (tab['nmice'] >= MIN_MICE)]
        ks = keep.index.values
        for k in ks:
            rows.append(dict(group=g, rank=int(k), **{c: keep.loc[k, c] for c in keep.columns}))

        # per-mouse mean phase at each rank (only cells with enough obs)
        pm = (og.groupby(['mouse', 'rank'])['phase']
              .agg(['mean', 'size']).reset_index())
        pm = pm[pm['size'] >= MIN_MOUSE_OBS]

        # --- top: LOCATION (mean phase) with SD error bars + per-mouse faint lines ---
        ax = axes[0, j]
        for m, dm in pm.groupby('mouse'):
            dm = dm[dm['rank'].isin(ks)].sort_values('rank')
            ax.plot(dm['rank'], dm['mean'], color=V.PALETTE[g], alpha=0.18, lw=0.8, zorder=1)
        ax.errorbar(ks, keep['mean'], yerr=keep['sd'], color=V.PALETTE[g], lw=2, marker='o',
                    ms=6, capsize=3, zorder=3, label='mean ± SD (spread)')
        ax.axhline(1.0, color='k', ls='--', lw=1, alpha=0.6)
        ax.text(ks[-1], 1.0, 'cue_off', ha='right', va='bottom', fontsize=7)
        for k in ks:
            ax.annotate(f"n={int(keep.loc[k,'n'])}", (k, keep.loc[k, 'mean'] - keep.loc[k, 'sd']),
                        textcoords='offset points', xytext=(0, -9), ha='center', fontsize=5.5,
                        color='gray')
        ax.set_ylim(0, 1.05)
        ax.set_ylabel('per-cycle phase (ISI / bg_drawn)')
        ax.set_title(f"{V.GROUP_LABELS[g]} — location of successive restart attempts")
        ax.legend(fontsize=7, loc='lower right'); V.despine(ax)

        # --- bottom: SPREAD (SD of phase) vs rank ---
        ax = axes[1, j]
        ax.plot(ks, keep['sd'], color=V.PALETTE[g], lw=2, marker='s', ms=6)
        ax.set_ylim(0, max(0.4, keep['sd'].max() * 1.15))
        ax.set_xlabel('restart attempt # within trial (1 = first bg lick)')
        ax.set_ylabel('SD of per-cycle phase (spread)')
        ax.set_title(f"{V.GROUP_LABELS[g]} — spread across attempts")
        ax.set_xticks(ks); V.despine(ax)

        # per-mouse slope of mean phase vs rank (location trend), ranks in ks
        slopes = []
        for m, dm in pm.groupby('mouse'):
            dm = dm[dm['rank'].isin(ks)]
            if dm['rank'].nunique() >= 3:
                slopes.append(np.polyfit(dm['rank'], dm['mean'], 1)[0])
        slopes = np.array(slopes)
        npos = int((slopes > 0).sum())
        print(f"  {V.GROUP_LABELS[g]}: mean phase rank1={keep['mean'].iloc[0]:.2f} -> "
              f"rank{int(ks[-1])}={keep['mean'].iloc[-1]:.2f}; "
              f"SD {keep['sd'].iloc[0]:.2f} -> {keep['sd'].iloc[-1]:.2f}; "
              f"per-mouse location slope +ve in {npos}/{len(slopes)} mice "
              f"(median {np.median(slopes):+.3f}/attempt)")

    fig.suptitle('Test 1b — successive restart licks: does timing home in (location) or '
                 'tighten (spread)?', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    V.savefig(fig, 'test1b_restart_dynamics'); plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(V.RESULTS_V3, 'test1b_restart_dynamics.csv'), index=False)


if __name__ == '__main__':
    main()
