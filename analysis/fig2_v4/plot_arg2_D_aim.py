"""Arg 2, panel D — the reconstructed aim, relative to cue_off.

Layout follows the v3 `test1d_aim_reconstruction.png` (both groups overlaid as step densities on
one shared axis), with two additions:
  * the peak is the argmax of the histogram that is ACTUALLY DRAWN -- one bin grid, no smoothing
  * a per-mouse peak strip under each panel (every mouse is the statistic; the pooled density is
    descriptive)

WHY THE PEAK CHANGED. The v3 version finds the peak with `_density_peaks`, which builds its OWN
histogram on a different grid and Gaussian-smooths it (sigma = 1.5 bins = 0.15 s). This
distribution has a hard left cliff -- the LATE filter truncates restart aims at -(1-LATE)*bg_drawn
-- and smoothing across that cliff drags the argmax rightward into the tail. That is where the
reported Short peak of "+0.15 s" comes from. Sweeping sigma on a fixed grid: 0 -> +0.05 s,
1.5 -> +0.15 s, 3.0 -> +0.25 s. Long is stable at +0.85 s because its peak is broad and symmetric,
which is exactly why Long looked right and Short looked off.

WHAT GOES ON THE AXIS (v3's definition, kept):
  * the LAST LATE restart lick of each trial (phase > LATE) at  isi - bg_drawn   [negative]
  * the DECISION lick of each non-miss trial at  time_waited                     [positive]
The task's restart mechanic makes this exact: a restart re-runs the SAME bg_drawn from the lick,
so cycle k's scheduled cue_off is (lick_k + bg_drawn) to within 0.3 ms.

CAVEAT ON THE LATE FILTER (see NOTES.md). phase > 0.6 admits aims only in (-(1-0.6)*bg_drawn, 0):
a 0.4 s window in Short but a 2.0 s window in Long. So a peak's *distance from cue_off* is partly a
property of the filter, and the two groups' peaks are not directly comparable. The filter is sound
for COUNTING (the late fraction) but not for LOCATING. The non-circular test -- does the restart
density RISE toward cue_off -- is in NOTES.md: Long 17/17 mice, Short 1/14, between-group p=2.6e-6.

Conventions: last-1/3 sessions; misses excluded; bg_repeats cap {s:7, l:15}; bout onsets
(BOUT_GAP = 0.25 s).

Run:  conda activate LUCKYCHARM && python analysis/fig2_v4/plot_arg2_D_aim.py
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'fig2_v3'))
import common_v3 as V   # noqa: E402

FIGS = os.path.join(os.path.dirname(V.FIG_V3), 'fig2_v4')
os.makedirs(FIGS, exist_ok=True)

BOUT_GAP = 0.25                       # 6 Hz bursts -> one attempt
BG_REPEAT_CAP = {'s': 7, 'l': 15}     # committed cutoff (anchors.py)
LATE = 0.6                            # phase > LATE = anticipatory near-miss of cue_off
BG_RANGE = {'s': (0.8, 1.2), 'l': (4.0, 6.0)}   # drawn BG range (+/-20%)
PALETTE = V.PALETTE
GNAME = V.GROUP_LABELS
BG_MEAN = V.BG_MEAN_S

# ONE grid per panel, shared by the plot and the peak-finder. No smoothing anywhere.
GRID = {'cueoff': dict(lo=-2.5, hi=8.0, binw=0.10),
        'cueon': dict(lo=0.0, hi=20.0, binw=0.15)}

TRIAL_COLS = ['dir', 'mouse', 'group', 'session', 'session_trial_num', 'bg_drawn',
              'bg_repeats', 'good_trial', 'miss_trial', 'time_waited',
              'time_waited_since_cue_on']
BOUTS_CACHE = os.path.join(V.RESULTS_V3, 'test1_bg_bouts.csv')


def load():
    tr = pd.read_csv(V.TRIALS_PATH, usecols=TRIAL_COLS)
    tr['session_trial_num'] = tr['session_trial_num'].astype(int)
    tr = V.SESSION_SETS['last_third'](tr)
    tr = tr[~tr['miss_trial'].astype(bool)]
    tr = tr[tr['bg_repeats'] <= tr['group'].map(BG_REPEAT_CAP)]

    licks = pd.read_csv(BOUTS_CACHE)
    licks['session_trial_num'] = licks['session_trial_num'].astype(int)
    licks['is_onset'] = (licks['lick_idx'] == 0) | (licks['isi'] > BOUT_GAP)
    on = licks[licks['is_onset']].merge(tr, on=['dir', 'session_trial_num'], how='inner')
    on['phase'] = on['isi'] / on['bg_drawn']
    on['aim'] = on['isi'] - on['bg_drawn']          # signed distance to the scheduled cue_off

    # ONE row per trial: the LAST LATE restart lick (the final anticipatory approach)
    late = on[on['phase'] > LATE]
    last_late = (late.sort_values(['dir', 'session_trial_num', 'trial_time'])
                     .groupby(['dir', 'session_trial_num'], as_index=False).last())
    return tr, last_late


def density(x, g):
    """Normalised histogram on the panel's fixed grid. No smoothing, no re-grid."""
    lo, hi, bw = g['lo'], g['hi'], g['binw']
    edges = np.arange(lo, hi + bw, bw)
    x = np.asarray(x)
    x = x[(x >= lo) & (x <= hi)]
    y, _ = np.histogram(x, bins=edges, density=True)
    return 0.5 * (edges[:-1] + edges[1:]), y


def peak(x, g):
    ctr, y = density(x, g)
    return ctr[int(np.argmax(y))]


def main():
    tr, last_late = load()
    print(f"[D] last-1/3, misses out, capped: {len(tr):,} trials, {tr['mouse'].nunique()} mice; "
          f"{len(last_late):,} trials contribute a last-LATE restart lick "
          f"({len(last_late)/len(tr):.0%})")

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 6.2),
                             gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.45})
    rows = []

    for j, (key, xlab) in enumerate([
            ('cueoff', 'reconstructed aim relative to cue_off (s)\n'
                       '[last late restart: ISI $-$ bg_drawn   |   decision: time_waited]'),
            ('cueon', 'time from cue_on (s)\n'
                      '[last late restart/trial + decision licks; shade = drawn BG range]')]):
        g = GRID[key]
        ax = axes[0, j]

        if key == 'cueon':
            for grp in ['s', 'l']:
                ax.axvspan(*BG_RANGE[grp], color=PALETTE[grp], alpha=0.12, lw=0, zorder=0)
                ax.axvline(BG_MEAN[grp], color=PALETTE[grp], ls=':', lw=1.2, zorder=1)
        else:
            ax.axvline(0, color='k', ls='--', lw=1.5, zorder=1, label='cue_off (aim = 0)')

        pk_m = {}
        for grp in ['s', 'l']:
            t_g = tr[tr['group'] == grp]
            l_g = last_late[last_late['group'] == grp]
            if key == 'cueoff':
                x = np.concatenate([l_g['aim'].values, t_g['time_waited'].values])
            else:
                x = np.concatenate([l_g['trial_time'].values,
                                    t_g['time_waited_since_cue_on'].values])
            ctr, y = density(x, g)
            ax.step(ctr, y, where='mid', color=PALETTE[grp], lw=1.8, zorder=3,
                    label=f'{GNAME[grp]}  (last late restart n={len(l_g):,})')

            pk = ctr[int(np.argmax(y))]
            ax.plot([pk], [y.max()], 'v', color=PALETTE[grp], ms=7, mec='k', mew=0.5, zorder=5)
            ax.annotate(f'{pk:.2f} s', (pk, y.max()), textcoords='offset points', xytext=(0, 7),
                        ha='center', fontsize=7.5, fontweight='bold', color=PALETTE[grp])

            # per-mouse peaks -- the statistic
            pm = []
            for m, dm in t_g.groupby('mouse'):
                lm = l_g[l_g['mouse'] == m]
                xm = (np.concatenate([lm['aim'].values, dm['time_waited'].values])
                      if key == 'cueoff' else
                      np.concatenate([lm['trial_time'].values,
                                      dm['time_waited_since_cue_on'].values]))
                pm.append(peak(xm, g))
            pk_m[grp] = np.array(pm)
            rows.append(dict(panel=key, group=grp, pooled_peak=pk,
                             mouse_peak_median=float(np.median(pm)), n_mice=len(pm)))

        ax.set_xlim(g['lo'], g['hi'])
        ax.set_xlabel(xlab, fontsize=8)
        ax.set_ylabel('density')
        ax.legend(frameon=False, fontsize=7, loc='upper right')

        # ---- per-mouse peak strip ----
        ax = axes[1, j]
        ypos = {'s': 0.28, 'l': -0.28}
        if key == 'cueoff':
            ax.axvline(0, color='k', ls='--', lw=1.5, zorder=1)
        else:
            for grp in ['s', 'l']:
                ax.axvline(BG_MEAN[grp], color=PALETTE[grp], ls=':', lw=1.2, zorder=1)
        for grp in ['s', 'l']:
            pm, y0 = pk_m[grp], ypos[grp]
            yv = np.full(len(pm), y0) + np.random.RandomState(0).normal(0, 0.045, len(pm))
            ax.scatter(pm, yv, s=28, color=PALETTE[grp], alpha=0.85, edgecolor='k',
                       linewidth=0.4, zorder=3)
            med = float(np.median(pm))
            ax.vlines(med, y0 - 0.16, y0 + 0.16, color='k', lw=2.2, zorder=5)
            ax.annotate(f'{med:.2f} s', (med, y0 + 0.16), textcoords='offset points',
                        xytext=(0, 3), ha='center', va='bottom', fontsize=7,
                        fontweight='bold', color='0.2')
        ax.set_xlim(g['lo'], g['hi'])
        ax.set_ylim(-0.6, 0.6)
        ax.set_yticks([ypos['s'], ypos['l']])
        ax.set_yticklabels([GNAME['s'], GNAME['l']], fontsize=7.5)
        ax.set_xlabel('per-mouse peak (s)', fontsize=8)

    out = os.path.join(FIGS, 'arg2_D_aim_distribution.png')
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)

    res = pd.DataFrame(rows)
    print('\n[D] peaks (argmax of the histogram that is drawn; no smoothing):')
    print(res.to_string(index=False))
    print(f'\nwrote {out}')


if __name__ == '__main__':
    main()
