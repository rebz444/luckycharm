"""sb3 -- One session, every lick (the real-data version of sb1).

Brief: SHORT_BEHAVIOR_TALK.md, sb3. Example session = D4 (C.example_session(): RZ050 11-20 is not
in trials_cleaned, so the fallback rule applies -> the mouse with the median late median wait,
then its late session whose median wait is closest to that mouse's late median).

Raster: every event within -5 to +10 s of each trial's cue off, rows = trials sorted by wait
(shortest at the top). Marks, by the task state the event happened in (events file):
  background lick   lick onset in in_background
  decision lick     lick onset in in_wait (exactly one per completed trial)
  consumption lick  lick onset in in_consumption (or the ~30 ms trial_transition after it)
  cue on            first 'visual' 1 of a trial (this trial's, and the next trial's when the
                    window reaches it)
Events from neighbouring trials are drawn by the same rule (e.g. the previous trial's
consumption licks before cue on, the next trial's background licks after its cue on).
Left strip: previous outcome (after reward blue / after omission red), previous = the previous
non-missed trial (cheerios behaviour_table convention, as on the neural slides).
Shaded: the analysis window [cue off - 0.7 s, cue off).
Misses (no decision lick) are EXCLUDED from the raster; the count is printed and on the panel.

Run:  python sb3_example_session.py run | plot
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import so_common as C
from sb1_task import read_events, trial_landmarks

NAME = 'sb3_example_session'
TR_CACHE = os.path.join(C.RESULTS_DIR, 'sb3_trials.csv')
EV_CACHE = os.path.join(C.RESULTS_DIR, 'sb3_events.csv')
XLIM = (-5.0, 10.0)
# Event marks are neutral, as on the neural rasters (cue on black, licks LICK gray); the only
# hue is CONS for consumption. Kinds are separated by shape.
KINDS = [  # kind, label, color, marker, size, lw, zorder
    ('cons', 'consumption licks', C.CONS, '|', 5, 0.55, 2),
    ('bg', 'background licks', C.LICK, '|', 5, 0.7, 3),
    ('cue_on', 'cue on', C.GRAND, '>', 3.0, 0, 4),
    ('decision', 'decision lick', C.GRAND, 'o', 2.2, 0, 5),
]


# =============================================================================================
def build():
    sdir, mouse = C.example_session()
    t = C.load_short_trials(['mouse', 'group', 'dir', 'session', 'session_trial_num', 'block_num',
                             'time_waited', 'reward', 'miss_trial', 'bg_drawn', 'bg_length',
                             'num_bg_licks'], verbose=False)
    t = t[t['dir'] == sdir].sort_values('session_trial_num').copy()
    ev = read_events(sdir)
    lm = trial_landmarks(ev)
    tr = t.merge(lm, on='session_trial_num', how='left')
    assert tr['cue_off'].notna().all()
    # previous outcome: previous non-missed trial (cheerios behaviour_table)
    hit = tr[~tr['miss_trial']].copy()
    hit['prev_rewarded'] = (hit['reward'] > 0).astype(float).shift(1)
    tr = tr.merge(hit[['session_trial_num', 'prev_rewarded']], on='session_trial_num',
                  how='left')
    tr['prev_trial_missed'] = tr['miss_trial'].shift(1).fillna(False).astype(bool)
    tr.to_csv(TR_CACHE, index=False)

    # every event, session time
    k, v = ev['key'], ev['value']
    lk = ev[(k == 'lick') & (v == 1)].copy()
    kind = lk['state'].map({'in_background': 'bg', 'in_wait': 'decision',
                            'in_consumption': 'cons', 'trial_transition': 'cons'})
    evs = pd.DataFrame({'time': lk['session_time'].values, 'kind': kind.values,
                        'state': lk['state'].values})
    cue = pd.DataFrame({'time': lm['cue_on'].dropna().values, 'kind': 'cue_on',
                        'state': 'cue_on'})
    evs = pd.concat([evs, cue], ignore_index=True).sort_values('time')
    evs.to_csv(EV_CACHE, index=False)
    print(f'  cached {TR_CACHE}\n  cached {EV_CACHE}')
    return tr, evs


# =============================================================================================
def numbers(tr, evs):
    N = {}
    N['dir'] = tr['dir'].iloc[0]
    N['mouse'] = tr['mouse'].iloc[0]
    hit = ~tr['miss_trial'].astype(bool)
    N['n_all'], N['n_hit'], N['n_miss'] = len(tr), int(hit.sum()), int((~hit).sum())
    N['rew_all'] = (tr['reward'] > 0).mean()
    N['rew_hit'] = (tr.loc[hit, 'reward'] > 0).mean()
    N['med_wait'] = tr.loc[hit, 'time_waited'].median()
    N['med_wait_cap'] = tr['time_waited'].median()
    N['mean_wait_cap'] = tr['time_waited'].mean()
    N['frac_bglick'] = (tr.loc[hit, 'n_bg_licks_ev'] > 0).mean()
    N['med_bg_length'] = tr.loc[hit, 'bg_length'].median()
    N['n_win'] = int((tr.loc[hit, 'n_licks_window'] > 0).sum())
    N['min_gap'] = tr.loc[hit, 'gap_last_lick_to_cueoff'].min()
    pr = tr.loc[hit, 'prev_rewarded']
    N['n_prev_r'], N['n_prev_o'], N['n_prev_na'] = int((pr == 1).sum()), int((pr == 0).sum()), \
        int(pr.isna().sum())
    N['n_after_miss'] = int(tr.loc[hit, 'prev_trial_missed'].sum())
    kinds = evs['kind'].value_counts().to_dict()
    unk = evs['kind'].isna().sum()
    print(f'\n--- example session {N["dir"]} ({N["mouse"]}) ---')
    print(f'  trials {N["n_all"]} ({N["n_hit"]} completed, {N["n_miss"]} misses, excluded from '
          f'the raster); session index {int(tr["session"].iloc[0])}')
    print(f'  rewarded: {N["rew_all"]:.3f} of all trials, {N["rew_hit"]:.3f} of completed')
    print(f'  wait (cue off -> decision), completed trials: median {N["med_wait"]:.3f} s, IQR '
          f'[{tr.loc[hit, "time_waited"].quantile(.25):.3f}, '
          f'{tr.loc[hit, "time_waited"].quantile(.75):.3f}] s; misses at cap: median '
          f'{N["med_wait_cap"]:.3f}, mean {N["mean_wait_cap"]:.3f} s')
    print(f'  completed trials with >= 1 background lick: {N["frac_bglick"]:.3f}; median realized '
          f'background {N["med_bg_length"]:.3f} s')
    print(f'  trials with a lick in the analysis window: {N["n_win"]}; min last lick -> cue off '
          f'{N["min_gap"]:.3f} s')
    print(f'  previous outcome (previous non-missed trial): reward {N["n_prev_r"]}, omission '
          f'{N["n_prev_o"]}, none (first trial) {N["n_prev_na"]}; rows whose immediately '
          f'preceding trial was a miss: {N["n_after_miss"]}')
    print(f'  events in session: {kinds}; unclassified {unk}')
    return N


def print_numbers(N):
    print('\n=== NUMBERS ===')
    print(f'sb3 example session: {N["mouse"]} {N["dir"]} (D4 fallback rule; RZ050 11-20 absent '
          f'from trials_cleaned)')
    print(f'sb3 trials: {N["n_all"]} ({N["n_hit"]} in the raster; {N["n_miss"]} misses excluded)')
    print(f'sb3 fraction rewarded: {N["rew_all"]:.3f} of all trials ({N["rew_hit"]:.3f} of '
          f'completed)')
    print(f'sb3 median wait (completed trials): {N["med_wait"]:.2f} s  (misses at cap: '
          f'{N["med_wait_cap"]:.2f} s)')
    print(f'sb3 completed trials with >= 1 background lick: {100 * N["frac_bglick"]:.1f} %')
    print(f'sb3 trials with a lick in the analysis window: {N["n_win"]} (min last lick -> cue off '
          f'{N["min_gap"]:.2f} s)')
    print(f'sb3 previous outcome rows: {N["n_prev_r"]} after reward, {N["n_prev_o"]} after '
          f'omission, {N["n_prev_na"]} first trial')


# =============================================================================================
def plot(tr, evs, N):
    hit = tr[~tr['miss_trial'].astype(bool)].sort_values('time_waited', kind='stable')
    hit = hit.reset_index(drop=True)
    n = len(hit)
    T = np.sort(evs['time'].values)
    K = evs.sort_values('time')['kind'].values

    xs = {k[0]: [] for k in KINDS}
    ys = {k[0]: [] for k in KINDS}
    for row, co in enumerate(hit['cue_off'].values):
        i0, i1 = np.searchsorted(T, [co + XLIM[0], co + XLIM[1]])
        for tt, kk in zip(T[i0:i1], K[i0:i1]):
            if kk in xs:
                xs[kk].append(tt - co)
                ys[kk].append(row)

    fig = plt.figure(figsize=(6.6, 6.6))
    ax_s = fig.add_axes([0.10, 0.09, 0.025, 0.76])
    ax = fig.add_axes([0.145, 0.09, 0.83, 0.76], sharey=ax_s)

    # previous-outcome strip
    col = np.array([C.OUTCOME[int(p)] if np.isfinite(p) else C.NLIGHT
                    for p in hit['prev_rewarded'].values])
    for row, c in enumerate(col):
        ax_s.add_patch(Rectangle((0, row - 0.5), 1, 1, fc=c, ec='none'))
    ax_s.set_xlim(0, 1)
    ax_s.set_ylim(n - 0.5, -0.5)
    ax_s.set_xticks([])
    for sp in ('top', 'right', 'bottom'):
        ax_s.spines[sp].set_visible(False)
    ax_s.set_ylabel('trials, sorted by wait')
    ax_s.set_yticks([t for t in (0, 100, 200, 300, 400) if t < n])
    ax.axvspan(-C.WINDOW, 0, color=C.WINDOW_SHADE, lw=0, zorder=0)
    ax.axvline(0, color='0.3', lw=0.7, ls='--', zorder=1)
    for kind, lab, c, mk, s, lw, z in KINDS:
        if mk == '|':
            ax.scatter(xs[kind], ys[kind], marker='|', s=s, linewidths=lw, color=c, zorder=z)
        else:
            ax.scatter(xs[kind], ys[kind], marker=mk, s=s, linewidths=0, color=c, zorder=z)
    ax.set_xlim(*XLIM)
    ax.set_ylim(n - 0.5, -0.5)
    ax.tick_params(axis='y', left=False, labelleft=False)
    ax.spines['left'].set_visible(False)
    ax.set_xticks(np.arange(-4, 10.1, 2))
    ax.set_xlabel('time from cue off (s)')

    # one legend above the raster: every mark, the window and the previous-outcome strip
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Line2D([], [], ls='', marker='>', ms=5, mfc=C.GRAND, mec='none', label='cue on'),
         Line2D([], [], ls='', marker='|', ms=7, mew=1.2, color=C.LICK, label='background lick'),
         Line2D([], [], ls='', marker='o', ms=4, mfc=C.GRAND, mec='none', label='decision lick'),
         Line2D([], [], ls='', marker='|', ms=7, mew=1.2, color=C.CONS, label='consumption lick'),
         Patch(fc=C.WINDOW_SHADE, ec='none', label='analysis window'),
         Patch(fc=C.OUTCOME[1], ec='none', label=C.OUTCOME_LAB[1]),
         Patch(fc=C.OUTCOME[0], ec='none', label=C.OUTCOME_LAB[0])]
    fig.legend(handles=h, loc='lower center', bbox_to_anchor=(0.54, 0.855), ncol=4,
               fontsize=7, handlelength=1.4, columnspacing=1.4, handletextpad=0.5,
               frameon=False)
    C.save(fig, NAME)


def main(mode):
    if mode == 'run':
        tr, evs = build()
    else:
        tr, evs = pd.read_csv(TR_CACHE), pd.read_csv(EV_CACHE)
    N = numbers(tr, evs)
    plot(tr, evs, N)
    print_numbers(N)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'plot')
