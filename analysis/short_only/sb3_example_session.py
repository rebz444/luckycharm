"""sb3 -- One session, every lick (the real-data version of sb1).

Brief: SHORT_BEHAVIOR_TALK.md, sb3. Example session = D4 (C.example_session(): RZ050 11-20 is not
in trials_cleaned, so the fallback rule applies -> the mouse with the median late median wait,
then its late session whose median wait is closest to that mouse's late median).

Raster: every event within -5 to +10 s of each trial's cue off, rows = trials sorted by wait
(shortest at the top). Marks, by the task state the event happened in (events file):
  background lick   lick onset in in_background
  decision lick     lick onset in in_wait (exactly one per completed trial)
  consumption lick  lick onset in in_consumption (or the ~30 ms trial_transition after it)
  cue on            first 'visual' 1 of a trial (this trial's, and the next trial's)
  reward            onset of the pump pulse train on rewarded trials (~15 ms after the decision
                    lick, so it sits on the decision dot; the train lasts ~1.3 s). Omissions
                    have no train.
Earlier events are drawn by the same rule (the previous trial's decision lick, reward and
consumption licks before cue on). Each row stops at the next trial's cue on
(SHOW_NEXT_TRIAL = False); the next trial's background licks are not drawn.
Left strip: previous outcome (after reward blue / after omission red), previous = the previous
non-missed trial (cheerios behaviour_table convention, as on the neural slides).
Shaded light green: each trial's background period (its first cue on -> cue off). The analysis
window [cue off - 0.7 s, cue off) is no longer drawn; its lick-free check is still printed.
Misses (no decision lick) are EXCLUDED from the raster; the count is printed.
Rows with a task-program stall (sb1_task.timing_lags: a reaction > STALL_S = 100 ms in the trial,
in the handoff into it, or in the handoff to the next trial) are EXCLUDED too; a late handoff
otherwise shows up as a next cue on > 3 s after the decision. The count is printed.

Run:  python sb3_example_session.py run | plot
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import so_common as C
from sb1_task import read_events, trial_landmarks, events_path, EV_COLS, timing_lags, STALL_S

NAME = 'sb3_example_session'
TR_CACHE = os.path.join(C.RESULTS_DIR, 'sb3_trials.csv')
EV_CACHE = os.path.join(C.RESULTS_DIR, 'sb3_events.csv')
XLIM = (-5.0, 10.0)
SHOW_NEXT_TRIAL = False   # True: keep drawing past the next cue on (the next trial's licks)
# Marks follow the neural rasters (cue on / decision black, background licks LICK gray).
# Consumption licks are a mid blue, lighter than the reward mark (outcome blue, the same blue as
# the "after reward" strip), so reward stands out on the consumption it starts. Each trial's
# background period (its cue on -> cue off) is shaded light green.
# Consumption licks are colored by the outcome of the trial they follow (light tints of the
# strip's outcome blue / red), so the previous trial's consumption on the left matches each row's
# strip, and post-reward licking that spills into the background stands out.
CONS_BLUE = '#6baed6'    # consumption after a reward
CONS_RED = '#f4a582'     # consumption after an omission
BG_SHADE = '#dcefd6'
REWARD_C = '#4393c3'     # reward dot: between the strip's dark blue and the consumption licks
REWARD_S = 11            # reward-dot area (pt^2); the decision dot is 2.2
KINDS = [  # kind, label, color, marker, size, lw, zorder
    ('cons_r', 'consumption lick, after reward', CONS_BLUE, '|', 5, 0.6, 2),
    ('cons_o', 'consumption lick, after omission', CONS_RED, '|', 5, 0.6, 2),
    ('bg', 'background lick', C.LICK, '|', 5, 0.8, 3),
    ('cue_on', 'cue on', C.GRAND, '>', 3.0, 0, 4),
    ('decision', 'decision lick', C.GRAND, 'o', 2.2, 0, 5),
    ('reward', 'reward', REWARD_C, 'o', REWARD_S, 0, 6),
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
    tr = tr.merge(timing_lags(ev), on='session_trial_num', how='left')
    assert tr['cue_off'].notna().all()
    # previous outcome: previous non-missed trial (cheerios behaviour_table)
    hit = tr[~tr['miss_trial']].copy()
    hit['prev_rewarded'] = (hit['reward'] > 0).astype(float).shift(1)
    tr = tr.merge(hit[['session_trial_num', 'prev_rewarded']], on='session_trial_num',
                  how='left')
    tr['prev_trial_missed'] = tr['miss_trial'].shift(1).fillna(False).astype(bool)
    # reward delivery: the pump pulse train of each rewarded trial (read_events drops pump)
    raw = pd.read_csv(events_path(sdir), usecols=EV_COLS)
    pump = raw[raw['key'] == 'pump'].dropna(subset=['session_trial_num'])
    rew_ids = tr.loc[tr['reward'] > 0, 'session_trial_num']
    pump = pump[pump['session_trial_num'].astype(int).isin(rew_ids)]
    pg = pump.groupby(pump['session_trial_num'].astype(int))['session_time']
    assert len(pg) == len(rew_ids) and (pg.size() > 50).all(), 'rewarded trial without a pump train'
    tr['pump_on'] = tr['session_trial_num'].map(pg.min())
    tr['pump_off'] = tr['session_trial_num'].map(pg.max())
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
    rew = pd.DataFrame({'time': tr['pump_on'].dropna().values, 'kind': 'reward',
                        'state': 'pump'})
    evs = pd.concat([evs, cue, rew], ignore_index=True).sort_values('time')
    evs.to_csv(EV_CACHE, index=False)
    print(f'  cached {TR_CACHE}\n  cached {EV_CACHE}')
    return tr, evs


# =============================================================================================
def stalled(tr):
    """Per trial (aligned to tr): a task-program stall inside the stretch its raster row shows,
    i.e. in the trial itself, in the handoff into it, or in the handoff to the next trial."""
    s = tr.sort_values('session_trial_num').set_index('session_trial_num')
    bad = (s['lag_in_trial'] > STALL_S) | (s['handoff'] > STALL_S) | \
        (s['handoff'].shift(-1) > STALL_S)
    return tr['session_trial_num'].map(bad).fillna(False).astype(bool)


def numbers(tr, evs):
    N = {}
    N['dir'] = tr['dir'].iloc[0]
    N['mouse'] = tr['mouse'].iloc[0]
    hit = ~tr['miss_trial'].astype(bool)
    N['n_all'], N['n_hit'], N['n_miss'] = len(tr), int(hit.sum()), int((~hit).sum())
    st = stalled(tr)
    N['n_stall'] = int((hit & st).sum())
    N['n_raster'] = N['n_hit'] - N['n_stall']
    N['stall_trials'] = tr.loc[hit & st, 'session_trial_num'].tolist()
    N['max_handoff'] = tr['handoff'].max()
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
    rw = tr[tr['reward'] > 0]
    N['n_rew'] = len(rw)
    N['pump_lag_ms'] = 1000 * (rw['pump_on'] - rw['decision_lick']).median()
    N['pump_dur'] = (rw['pump_off'] - rw['pump_on']).median()
    th = tr[hit]
    q = pd.qcut(th['time_waited'], 5, labels=False)
    N['rew_by_wait_q'] = (th['reward'] > 0).groupby(q).mean().values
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
    print(f'  reward delivery: {N["n_rew"]} pump trains; onset {N["pump_lag_ms"]:.0f} ms after the '
          f'decision lick (median), train {N["pump_dur"]:.2f} s')
    print(f'  fraction rewarded by wait quintile (completed trials, shortest first): '
          + ', '.join(f'{v:.2f}' for v in N['rew_by_wait_q']))
    print(f'  task-program stalls (> {1000 * STALL_S:.0f} ms) in or next to a completed trial: '
          f'{N["n_stall"]} rows dropped from the raster (trials {N["stall_trials"]}; longest '
          f'handoff {N["max_handoff"]:.2f} s) -> {N["n_raster"]} rows')
    print(f'  events in session: {kinds}; unclassified {unk}')
    return N


def print_numbers(N):
    print('\n=== NUMBERS ===')
    print(f'sb3 example session: {N["mouse"]} {N["dir"]} (D4 fallback rule; RZ050 11-20 absent '
          f'from trials_cleaned)')
    print(f'sb3 trials: {N["n_all"]} ({N["n_hit"]} completed, {N["n_raster"]} in the raster; '
          f'{N["n_miss"]} misses and {N["n_stall"]} task-stall rows excluded)')
    print(f'sb3 fraction rewarded: {N["rew_all"]:.3f} of all trials ({N["rew_hit"]:.3f} of '
          f'completed)')
    print(f'sb3 median wait (completed trials): {N["med_wait"]:.2f} s  (misses at cap: '
          f'{N["med_wait_cap"]:.2f} s)')
    print(f'sb3 completed trials with >= 1 background lick: {100 * N["frac_bglick"]:.1f} %')
    print(f'sb3 trials with a lick in the analysis window: {N["n_win"]} (min last lick -> cue off '
          f'{N["min_gap"]:.2f} s)')
    print(f'sb3 previous outcome rows: {N["n_prev_r"]} after reward, {N["n_prev_o"]} after '
          f'omission, {N["n_prev_na"]} first trial')
    print(f'sb3 rewarded, shortest vs longest fifth of waits: {100 * N["rew_by_wait_q"][0]:.0f} % '
          f'vs {100 * N["rew_by_wait_q"][-1]:.0f} %')


# =============================================================================================
def plot(tr, evs, N):
    nxt = tr.sort_values('session_trial_num').set_index('session_trial_num')['cue_on'].shift(-1)
    hit = tr[~tr['miss_trial'].astype(bool) & ~stalled(tr)]
    hit = hit.sort_values('time_waited', kind='stable')
    hit = hit.reset_index(drop=True)
    hit['next_cue_on'] = hit['session_trial_num'].map(nxt)
    n = len(hit)
    T = np.sort(evs['time'].values)
    K = evs.sort_values('time')['kind'].values.astype(object)
    # a consumption lick belongs to the latest trial whose decision came before it
    dec = tr.dropna(subset=['decision']).sort_values('decision')
    dec_t, dec_rew = dec['decision'].to_numpy(), (dec['reward'].to_numpy() > 0)
    ic = np.where(K == 'cons')[0]
    owner = np.searchsorted(dec_t, T[ic], 'right') - 1
    assert (owner >= 0).all(), 'consumption lick before the first decision'
    K[ic] = np.where(dec_rew[owner], 'cons_r', 'cons_o')

    xs = {k[0]: [] for k in KINDS}
    ys = {k[0]: [] for k in KINDS}
    for row, (co, nco) in enumerate(hit[['cue_off', 'next_cue_on']].values):
        t1 = co + XLIM[1]
        if not SHOW_NEXT_TRIAL and np.isfinite(nco):
            t1 = min(t1, nco + 1e-6)   # keep the next cue on itself, drop what follows
        i0 = np.searchsorted(T, co + XLIM[0], 'left')
        i1 = np.searchsorted(T, t1, 'right')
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
    # background period of each row's trial: its first cue on -> cue off (x = 0)
    bg_left = (hit['cue_on'] - hit['cue_off']).to_numpy()
    ax.barh(np.arange(n), -bg_left, left=bg_left, height=1.0, color=BG_SHADE, lw=0, zorder=0)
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

    # one legend above the raster. Row 1 = trial events in the order they happen, row 2 =
    # consumption, the background period and the previous-outcome strip.
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    row1 = [Line2D([], [], ls='', marker='>', ms=5, mfc=C.GRAND, mec='none', label='cue on'),
            Line2D([], [], ls='', marker='|', ms=7, mew=1.4, color=C.LICK,
                   label='background lick'),
            Line2D([], [], ls='', marker='o', ms=4, mfc=C.GRAND, mec='none',
                   label='decision lick'),
            Line2D([], [], ls='', marker='o', ms=6, mfc=REWARD_C, mec='none',
                   label='reward')]
    row1 += [Patch(fc=BG_SHADE, ec='none', label='background')]
    row2 = [Line2D([], [], ls='', marker='|', ms=7, mew=1.4, color=CONS_BLUE,
                   label='consumption, rewarded'),
            Line2D([], [], ls='', marker='|', ms=7, mew=1.4, color=CONS_RED,
                   label='consumption, omitted'),
            Patch(fc=C.OUTCOME[1], ec='none', label=C.OUTCOME_LAB[1]),
            Patch(fc=C.OUTCOME[0], ec='none', label=C.OUTCOME_LAB[0]),
            Line2D([], [], ls='', label='')]                  # empty slot (5 x 2 grid)
    h = [hh for pair in zip(row1, row2) for hh in pair]   # legend fills column-wise
    fig.legend(handles=h, loc='lower center', bbox_to_anchor=(0.54, 0.855), ncol=5,
               fontsize=7, handlelength=1.4, columnspacing=1.2, handletextpad=0.5,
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
