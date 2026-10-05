"""sb9 -- After a reward, licking spills into the background. Short BG only.

    python analysis/short_only/sb9_spillover.py [run|plot]

Data
  behavior cohort  14 Short mice, late third (C.late_sessions, D3). Raw events per session:
                   exp2/<dir>/events_processed_<dir>.csv. Lick = key 'lick' & value 1 (the value
                   the task acts on: restarts and decisions follow it). Cue on = the trial's first
                   'visual' 1 ('visual' 1 is re-sent at every background restart); cue off = the
                   trial's 'visual' 0; decision = 'consumption' 1. Camera 'trigger' rows ignored.
                   Trials: trial n and n-1 both not missed, n-1 = the previous trial in the same
                   session and block (adjacent session_trial_num). Previous outcome = reward(n-1).
  recording sessions  the 26 Short-BG MC sessions / 9 mice (rec_trials.csv / rec_licks.csv from the
                   neural pickles), with cheerios' own trial rule (smc_q1_lick_timing / smc_p13):
                   drop missed trials, prev_rewarded = rewarded of the previous NON-MISSED trial.

Definitions (reused)
  gap      = cue_off(n) - the last lick of ANY type before cue_off(n) (30 s lookback) --
             cheerios smc_q1 lick_times / smc_q2 gap_map: on a trial without background licks this
             is trial n-1's last consumption (or decision) lick.
  bad      = trial n has >= 1 background lick = ~good_trial (analysis/fig2/reward_spillover.py uses
             good_trial; good_trial == (num_bg_licks == 0) == (bg_repeats == 0) in trials_cleaned).
  epochs   consumption_spillover.session_landmarks reads events the same way. Relative to cue on
           (n): [-3.08, 0) s is trial n-1's 3 s consumption window (cue_on(n) = decision(n-1) + 3 s
           + ~0.05 s), its decision lick sits at ~-3.07 s; [0, cue_off(n)) is trial n's background.

Panels
  a  lick PETH aligned to cue on, by previous outcome, per-mouse rate (Hz, 50 ms bins) mean +- SEM
     across 14 mice. Before cue on every lick counts; after cue on only trial n's background licks
     (licks before cue_off(n)); licks after cue off (the wait's decision lick, trial n's consumption)
     are not drawn. Marks: cue on, the median cue off per outcome.
  b  gap by previous outcome: per-mouse median, one paired line per mouse (14 mice); and the same on
     the recording sessions (per-session median, one line per session, 26 sessions / 9 mice).
  c  P(>= 1 background lick | previous outcome), paired per mouse.
Stats: per mouse -> exact paired Wilcoxon across the 14 (recording: across the 9 mice, and the
cheerios session-level count).
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import so_common as C

warnings.filterwarnings('ignore')

EV_COLS = ['session_time', 'session_trial_num', 'block_num', 'state', 'value', 'key']
LOOKBACK = 30.0
PETH_WIN = (-3.5, 3.0)       # cached window
PLOT_WIN = (-3.0, 3.0)       # drawn: starts after trial n-1's decision lick (>= 3.006 s before cue on in 99% of trials)
BIN = 0.05
EDGES = np.round(np.arange(PETH_WIN[0], PETH_WIN[1] + BIN / 2, BIN), 6)

TRIAL_CSV = os.path.join(C.RESULTS_DIR, 'sb9_trials.csv')
LICK_CSV = os.path.join(C.RESULTS_DIR, 'sb9_peth_licks.csv.gz')
PETH_CSV = os.path.join(C.RESULTS_DIR, 'sb9_peth_per_mouse.csv')
MOUSE_CSV = os.path.join(C.RESULTS_DIR, 'sb9_per_mouse.csv')
REC_SES_CSV = os.path.join(C.RESULTS_DIR, 'sb9_rec_sessions.csv')
CHEERIOS_Q1 = os.path.join(C.SMC_OUT, 'lick_timing_sessions.csv')     # 26 sessions (smc_q1)
CHEERIOS_P13 = os.path.join(C.SMC_OUT, 'gap_decoder.csv')             # 16 sessions (smc_p13)

TRIAL_COLS = ['mouse', 'group', 'dir', 'session', 'block_num', 'session_trial_num', 'miss_trial',
              'reward', 'good_trial', 'num_bg_licks', 'bg_repeats', 'bg_length', 'bg_drawn',
              'time_waited', 'time_waited_since_last_lick', 'previous_trial_reward']


# ---- behavior cohort: events -> per-trial landmarks -------------------------------------------
def session_events(d):
    ev = pd.read_csv(os.path.join(C.DATA_FOLDER, d, f'events_processed_{d}.csv'), usecols=EV_COLS)
    ev = ev[ev['key'].isin(['lick', 'visual', 'consumption'])]
    vis = ev[ev['key'] == 'visual']
    cue_on = vis[vis['value'] == 1].groupby('session_trial_num')['session_time'].min()
    off = vis[vis['value'] == 0]
    n_off = off.groupby('session_trial_num').size()
    cue_off = off.groupby('session_trial_num')['session_time'].min()
    dec = (ev[(ev['key'] == 'consumption') & (ev['value'] == 1)]
           .groupby('session_trial_num')['session_time'].min())
    lm = pd.DataFrame({'cue_on': cue_on, 'cue_off': cue_off, 'decision': dec,
                       'n_visual_off': n_off})
    lm.index.name = 'session_trial_num'
    lk = ev[(ev['key'] == 'lick') & (ev['value'] == 1)][['session_time', 'session_trial_num', 'state']]
    return lm.reset_index(), lk.sort_values('session_time')


def process_session(d, info):
    """Per-trial landmarks, gap, background-lick count, and the PETH licks for one session."""
    lm, lk = session_events(d)
    t = info.merge(lm, on='session_trial_num', how='left').sort_values('session_trial_num')
    lt = lk['session_time'].to_numpy()
    co = t['cue_off'].to_numpy()
    con = t['cue_on'].to_numpy()
    # last lick (any type) before cue off, 30 s lookback
    idx = np.searchsorted(lt, co, side='left') - 1
    last = np.where(idx >= 0, lt[np.clip(idx, 0, None)], np.nan)
    last = np.where(co - last <= LOOKBACK, last, np.nan)
    t['gap'] = co - last
    t['last_lick_in_bg'] = last >= con             # the last lick is one of trial n's own
    # background licks from events (licks in [cue_on, cue_off))
    t['n_bg_ev'] = (np.searchsorted(lt, co, side='left')
                    - np.searchsorted(lt, con, side='left'))
    t['n_bg_state'] = t['session_trial_num'].map(
        lk[lk['state'] == 'in_background'].groupby('session_trial_num').size()).fillna(0)
    # PETH licks relative to cue on: before cue on, all; after cue on, only before cue off
    rows = []
    lo = np.searchsorted(lt, con + PETH_WIN[0], side='left')
    hi = np.searchsorted(lt, np.minimum(con + PETH_WIN[1], co), side='left')
    for i, (a, b) in enumerate(zip(lo, hi)):
        if not (np.isfinite(con[i]) and np.isfinite(co[i])) or b <= a:
            continue
        rel = lt[a:b] - con[i]
        rows.append(pd.DataFrame({'dir': d, 'session_trial_num': t['session_trial_num'].iat[i],
                                  't': rel.astype(np.float32)}))
    L = pd.concat(rows, ignore_index=True) if rows else None
    return t, L


def build_cohort():
    tr = C.load_short_trials(TRIAL_COLS)
    late = C.late_sessions(tr)
    late = late.sort_values(['dir', 'session_trial_num']).reset_index(drop=True)
    dirs = late['dir'].unique()
    print(f'  reading events for {len(dirs)} late sessions ...')
    T, Ls = [], []
    for i, d in enumerate(dirs):
        t, L = process_session(d, late[late['dir'] == d])
        T.append(t)
        if L is not None:
            Ls.append(L)
        if (i + 1) % 50 == 0:
            print(f'    {i + 1}/{len(dirs)}')
    T = pd.concat(T, ignore_index=True)
    # previous trial within session x block
    T = T.sort_values(['dir', 'block_num', 'session_trial_num'])
    g = T.groupby(['dir', 'block_num'], sort=False)
    T['prev_tnum'] = g['session_trial_num'].shift(1)
    T['prev_miss'] = g['miss_trial'].shift(1)
    T['prev_reward'] = g['reward'].shift(1)
    T['prev_decision'] = g['decision'].shift(1)
    T['adjacent'] = (T['session_trial_num'] - T['prev_tnum']) == 1
    T['include'] = (~T['miss_trial'].astype(bool) & T['adjacent']
                    & (T['prev_miss'] == False) & T['cue_on'].notna() & T['cue_off'].notna())  # noqa: E712
    T['prev_rew'] = (T['prev_reward'] > 0).astype(float).where(T['prev_reward'].notna())
    T['bad'] = ~T['good_trial'].astype(bool)
    T['cueon_minus_prevdec'] = T['cue_on'] - T['prev_decision']
    T['bg_len_ev'] = T['cue_off'] - T['cue_on']
    T['gap_tc'] = T['time_waited_since_last_lick'] - T['time_waited']
    keep = ['mouse', 'dir', 'block_num', 'session_trial_num', 'miss_trial', 'reward', 'good_trial',
            'bad', 'num_bg_licks', 'bg_repeats', 'bg_length', 'bg_len_ev', 'time_waited',
            'previous_trial_reward', 'prev_rew', 'include', 'adjacent', 'gap', 'gap_tc',
            'last_lick_in_bg', 'n_bg_ev', 'n_bg_state', 'n_visual_off', 'cueon_minus_prevdec',
            'cue_on', 'cue_off', 'decision']
    T[keep].to_csv(TRIAL_CSV, index=False)
    L = pd.concat(Ls, ignore_index=True)
    L.to_csv(LICK_CSV, index=False, float_format='%.4f')
    print(f'  -> {TRIAL_CSV} ({len(T):,} trials)\n  -> {LICK_CSV} ({len(L):,} licks)')

    # per-mouse PETH
    inc = T[T['include']][['mouse', 'dir', 'session_trial_num', 'prev_rew']]
    Lm = L.merge(inc, on=['dir', 'session_trial_num'], how='inner')
    rows = []
    for (m, pr), g in inc.groupby(['mouse', 'prev_rew']):
        n = len(g)
        h, _ = np.histogram(Lm.loc[(Lm['mouse'] == m) & (Lm['prev_rew'] == pr), 't'], EDGES)
        for k in range(len(h)):
            rows.append({'mouse': m, 'prev_rew': int(pr), 't0': EDGES[k], 't1': EDGES[k + 1],
                         'count': int(h[k]), 'n_trials': n, 'rate': h[k] / n / BIN})
    pd.DataFrame(rows).to_csv(PETH_CSV, index=False)
    print(f'  -> {PETH_CSV}')


def per_mouse_table():
    T = pd.read_csv(TRIAL_CSV)
    inc = T[T['include']]
    rows = []
    for m, g in inc.groupby('mouse'):
        r = {'mouse': m}
        for pr, lab in ((1, 'rew'), (0, 'omi')):
            gg = g[g['prev_rew'] == pr]
            r[f'n_{lab}'] = len(gg)
            r[f'gap_{lab}'] = gg['gap'].median()
            r[f'gapmean_{lab}'] = gg['gap'].mean()
            r[f'gap_sessmed_{lab}'] = gg.groupby('dir')['gap'].median().median()
            r[f'pbad_{lab}'] = gg['bad'].mean()
            r[f'nbg_{lab}'] = gg['num_bg_licks'].mean()
            r[f'cueoff_{lab}'] = gg['bg_len_ev'].median()
            r[f'lastinbg_{lab}'] = gg['last_lick_in_bg'].mean()
        rows.append(r)
    P = pd.DataFrame(rows)
    # PETH window rates
    pe = pd.read_csv(PETH_CSV)
    for (lo, hi, nm) in ((0.0, 0.8, 'bg08'), (-1.0, 0.0, 'cons_last1'), (-3.0, 0.0, 'cons')):
        w = pe[(pe['t0'] >= lo - 1e-9) & (pe['t1'] <= hi + 1e-9)]
        s = w.groupby(['mouse', 'prev_rew'])['rate'].mean().unstack()
        P[f'{nm}_rew'] = P['mouse'].map(s[1])
        P[f'{nm}_omi'] = P['mouse'].map(s[0])
    P.to_csv(MOUSE_CSV, index=False)
    return P


# ---- recording sessions: cheerios smc_q1 construction ------------------------------------------
def build_rec():
    tr = C.load_rec_trials()
    lk = C.load_rec_licks()
    # trial start on the absolute clock: from the lick rows (event_start_time - event_start_trial_time)
    st_l = (lk['event_start_time'] - lk['event_start_trial_time']).groupby(
        [lk['session_id'], lk['trial_id']]).first()
    chk = tr.set_index(['session_id', 'trial_id'])['event_start_time'].reindex(st_l.index)
    dstart = float(np.nanmax(np.abs(chk.to_numpy() - st_l.to_numpy())))
    rows = []
    for sid, t in tr.groupby('session_id'):
        t = t.sort_values('trial_id').copy()
        lt = np.sort(lk.loc[lk['session_id'] == sid, 'event_start_time'].to_numpy())
        aco = t['event_start_time'].astype(float) + t['cue_off_time'].astype(float)
        idx = np.searchsorted(lt, aco.to_numpy(), side='left') - 1
        last = np.where(idx >= 0, lt[np.clip(idx, 0, None)], np.nan)
        gap = aco.to_numpy() - last
        gap[gap > LOOKBACK] = np.nan
        t['gap'] = gap
        t['bg_licks'] = t['num_bg_repeat'].astype(float)
        # cheerios: drop missed, prev = previous non-missed trial
        tt = t.loc[~t['missed'].astype(bool)].copy()
        tt['prev_rewarded'] = tt['rewarded'].shift(1)
        tt = tt.dropna(subset=['prev_rewarded'])
        # strict (this slide's cohort rule): n-1 = trial_id - 1 and not missed
        t['prev_rew_strict'] = t['rewarded'].shift(1)
        ok = (~t['missed'].astype(bool)) & (~t['missed'].shift(1).fillna(True).astype(bool)) & \
             (t['trial_id'].diff() == 1)
        ts = t[ok]
        r = {'session_id': sid, 'mouse': sid.split('_')[0],
             'n_rew': int((tt['prev_rewarded'] == 1).sum()), 'n_omi': int((tt['prev_rewarded'] == 0).sum()),
             'gap_rew': tt.loc[tt['prev_rewarded'] == 1, 'gap'].median(),
             'gap_omi': tt.loc[tt['prev_rewarded'] == 0, 'gap'].median(),
             'in_window': float((tt['gap'] < C.WINDOW).mean()),
             'gap_rew_strict': ts.loc[ts['prev_rew_strict'] == 1, 'gap'].median(),
             'gap_omi_strict': ts.loc[ts['prev_rew_strict'] == 0, 'gap'].median(),
             'pbad_rew': (tt.loc[tt['prev_rewarded'] == 1, 'bg_licks'] > 0).mean(),
             'pbad_omi': (tt.loc[tt['prev_rewarded'] == 0, 'bg_licks'] > 0).mean()}
        rows.append(r)
    R = pd.DataFrame(rows)
    R['decoder'] = R['session_id'].isin(C.decoder_session_ids())
    R.to_csv(REC_SES_CSV, index=False)
    print(f'  -> {REC_SES_CSV}  (max |trial start: rec_trials vs lick rows| = {dstart:.2e} s)')


# ---- figure --------------------------------------------------------------------------------
def plot():
    pe = pd.read_csv(PETH_CSV)
    P = pd.read_csv(MOUSE_CSV)
    R = pd.read_csv(REC_SES_CSV)
    cmap = C.mouse_colors(P['mouse'])

    fig = plt.figure(figsize=(7.6, 2.9))
    gs = GridSpec(1, 4, figure=fig, width_ratios=[2.5, 1.0, 1.0, 1.0], wspace=0.62)

    # a (hero): PETH aligned to cue on
    ax = fig.add_subplot(gs[0])
    pe = pe.assign(t=((pe['t0'] + pe['t1']) / 2).round(4))
    pe = pe[pe['t0'] >= PLOT_WIN[0] - 1e-9]
    ymax = 0
    curves = {}
    for pr in (0, 1):
        h = pe[pe['prev_rew'] == pr].pivot(index='t', columns='mouse', values='rate')
        mu, se = h.mean(1), h.std(1, ddof=1) / np.sqrt(h.shape[1])
        ax.fill_between(h.index, mu - se, mu + se, color=C.OUTCOME[pr], alpha=0.22, lw=0)
        ax.plot(h.index, mu, color=C.OUTCOME[pr], lw=1.2)
        curves[pr] = mu
        ymax = max(ymax, float((mu + se).max()))
    ytop = ymax * 1.32
    ax.set_ylim(0, ytop)
    ax.axvline(0, color=C.GRAND, lw=0.8, zorder=1)
    co = {pr: float(np.median(P['cueoff_rew' if pr else 'cueoff_omi'])) for pr in (0, 1)}
    for pr in (0, 1):
        ax.plot([co[pr], co[pr]], [0, ytop * 0.80], color=C.OUTCOME[pr], lw=0.9,
                ls=(0, (2, 1.5)), zorder=1)
    ax.text(max(co.values()) + 0.06, ytop * 0.80, 'median\ncue off', fontsize=6.3, color='0.3',
            ha='left', va='top')
    ax.text(0.0, ytop * 1.005, 'cue on', fontsize=6.5, ha='center', va='bottom', color=C.GRAND)
    # epochs
    ya = ytop * 0.92
    ax.annotate('', xy=(PLOT_WIN[0], ya), xytext=(-0.03, ya),
                arrowprops=dict(arrowstyle='<->', lw=0.6, color='0.5', shrinkA=0, shrinkB=0))
    ax.text(PLOT_WIN[0] / 2, ya + ytop * 0.015, 'consumption, trial n−1', fontsize=6.3,
            color='0.35', ha='center', va='bottom')
    ax.annotate('', xy=(0.03, ya), xytext=(PLOT_WIN[1], ya),
                arrowprops=dict(arrowstyle='<-', lw=0.6, color='0.5', shrinkA=0, shrinkB=0))
    ax.text(PLOT_WIN[1] / 2, ya + ytop * 0.015, 'background, trial n', fontsize=6.3,
            color='0.35', ha='center', va='bottom')
    # direct labels
    ax.text(-1.55, float(curves[1].loc[-1.575:-1.525].mean()) + ytop * 0.06, C.OUTCOME_LAB[1],
            color=C.OUTCOME[1], fontsize=7, ha='center', va='bottom')
    ax.text(-1.15, float(curves[0].loc[-1.175:-1.125].mean()) + ytop * 0.08, C.OUTCOME_LAB[0],
            color=C.OUTCOME[0], fontsize=7, ha='center', va='bottom')
    ax.set_xlim(*PLOT_WIN)
    ax.set_xlabel('time from cue on (s)')
    ax.set_ylabel('lick rate (Hz)')
    C.header(ax, f'{C.N_COH_LABEL} · late third · misses excluded\nmean ± SEM across mice',
             y=1.075, size=6.3)
    C.panel(ax, 'a', offset=(-30, 36))

    def paired(ax, a, b, ids, colors, n_text, ylabel, ylim=None):
        for ai, bi, i in zip(a, b, ids):
            ax.plot([0, 1], [ai, bi], '-', color=colors[i], lw=0.8, alpha=0.85, zorder=2)
            ax.plot([0, 1], [ai, bi], 'o', ms=3.0, mfc=colors[i], mec='white', mew=0.4, zorder=3)
        sa, sb = np.median(a), np.median(b)
        for xi, v in ((0, sa), (1, sb)):
            ax.plot([xi - 0.2, xi + 0.2], [v, v], color=C.GRAND, lw=2.4, zorder=5,
                    solid_capstyle='round')
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['reward', 'omission'], fontsize=7, rotation=30, ha='right',
                           rotation_mode='anchor')
        for tl, pr in zip(ax.get_xticklabels(), (1, 0)):
            tl.set_color(C.OUTCOME[pr])
        ax.set_xlabel('previous outcome', fontsize=7)
        ax.set_xlim(-0.55, 1.55)
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        C.header(ax, n_text, size=6.3)

    # b: gap, behavior cohort and recording sessions
    ax = fig.add_subplot(gs[1])
    _, p, n = C.paired_wilcoxon(P['gap_rew'], P['gap_omi'])
    k = int((P['gap_rew'] < P['gap_omi']).sum())
    paired(ax, P['gap_rew'], P['gap_omi'], P['mouse'], cmap,
           f'behavior cohort\n{C.N_COH_LABEL}\n{k}/{n} shorter, {C.ptxt(p)}',
           'last lick → cue off (s)', ylim=(0, 5))
    C.panel(ax, 'b', offset=(-30, 36))
    ax = fig.add_subplot(gs[2])
    pm = R.groupby('mouse')[['gap_rew', 'gap_omi']].mean()
    _, pr_, nr = C.paired_wilcoxon(pm['gap_rew'], pm['gap_omi'])
    paired(ax, R['gap_rew'], R['gap_omi'], R['mouse'], C.mouse_colors(R['mouse']),
           f'recording sessions\n{C.N_REC_LABEL}\n{int((R.gap_rew < R.gap_omi).sum())}/{len(R)} '
           f'sessions; mice {C.ptxt(pr_)}', 'last lick → cue off (s)', ylim=(0, 5))
    ax.set_ylabel('')

    # c: P(bg lick)
    ax = fig.add_subplot(gs[3])
    _, p, n = C.paired_wilcoxon(P['pbad_rew'], P['pbad_omi'])
    k = int((P['pbad_rew'] > P['pbad_omi']).sum())
    paired(ax, P['pbad_rew'], P['pbad_omi'], P['mouse'], cmap,
           f'behavior cohort\n{C.N_COH_LABEL}\n{k}/{n} higher, {C.ptxt(p)}',
           'P(≥1 background lick)', ylim=(0, 1))
    C.panel(ax, 'c', offset=(-30, 36))
    fig.text(0.5, -0.17, 'a: before cue on every lick; after cue on only trial n background licks '
             '(licks before its cue off; the wait and trial n consumption are not drawn); 50 ms bins. '
             'Trial n−1 decision lick sits at −3.03 s (outside the axis).\n'
             'Behavior cohort: late third; trial n and n−1 not missed, adjacent in the same block. '
             'b, c: per-mouse median gap / fraction of trials, one line per mouse (recording: per '
             'session); black bar = median; exact paired Wilcoxon.',
             ha='center', va='top', fontsize=6, color='0.35')
    C.save(fig, 'sb9_spillover')


# ---- numbers -------------------------------------------------------------------------------
def pw(a, b, lab, f='{:.3f}', more='less'):
    a, b = np.asarray(a, float), np.asarray(b, float)
    _, p, n = C.paired_wilcoxon(a, b)
    k = int((a < b).sum()) if more == 'less' else int((a > b).sum())
    word = 'lower' if more == 'less' else 'higher'
    print(f'  {lab}: after reward {f.format(np.median(a))} [IQR {f.format(np.percentile(a, 25))}, '
          f'{f.format(np.percentile(a, 75))}] vs after omission {f.format(np.median(b))} '
          f'[{f.format(np.percentile(b, 25))}, {f.format(np.percentile(b, 75))}] (median across '
          f'{n}); means {f.format(a.mean())} vs {f.format(b.mean())}; after-reward {word} in {k}/{n}; '
          f'exact paired Wilcoxon {C.ptxt(p)}')


def numbers():
    T = pd.read_csv(TRIAL_CSV)
    P = pd.read_csv(MOUSE_CSV)
    R = pd.read_csv(REC_SES_CSV)
    inc = T[T['include']]
    nm = T[~T['miss_trial'].astype(bool)]

    print('\n=== NUMBERS ===')
    print(f"sb9  behavior cohort: 14 Short mice, late third: {T['dir'].nunique()} sessions, "
          f"{len(T):,} trials; included (n, n-1 not missed, adjacent, same block) {len(inc):,} "
          f"(after reward {int((inc.prev_rew == 1).sum()):,}, after omission "
          f"{int((inc.prev_rew == 0).sum()):,})")
    print('checks (events vs trials_cleaned, non-missed trials):')
    print(f"  one visual-0 (cue off) per trial: {float((nm['n_visual_off'] == 1).mean()):.4f}")
    d = (nm['bg_len_ev'] - nm['bg_length']).abs()
    print(f"  |events cue_off - cue_on - bg_length|: median {d.median() * 1e3:.1f} ms, "
          f"99th pct {d.quantile(0.99) * 1e3:.1f} ms")
    print(f"  events background licks == num_bg_licks: {float((nm['n_bg_ev'] == nm['num_bg_licks']).mean()):.4f}"
          f" (state==in_background count: {float((nm['n_bg_state'] == nm['num_bg_licks']).mean()):.4f});"
          f" (n_bg_ev > 0) == ~good_trial: {float(((nm['n_bg_ev'] > 0) == nm['bad']).mean()):.4f}")
    c = inc['cueon_minus_prevdec']
    print(f"  cue_on(n) - decision(n-1): median {c.median():.3f} s, 1st-99th pct "
          f"{c.quantile(0.01):.3f}-{c.quantile(0.99):.3f} s")
    dg = (inc['gap_tc'] - inc['gap']).abs()
    print(f"  trials_cleaned time_waited_since_last_lick - time_waited vs the events gap: equal "
          f"(within 20 ms) on {float((dg < 0.02).mean()):.4f} of included trials; median |diff| "
          f"{dg.median() * 1e3:.1f} ms; on trials whose last lick is the previous trial's: "
          f"{float((dg[~inc['last_lick_in_bg'].astype(bool)] < 0.02).mean()):.4f} -> gap taken from events")

    print('\na  PETH (per-mouse rate, Hz; median across 14 mice):')
    pw(P['cons_rew'], P['cons_omi'], 'lick rate in trial n-1 consumption window [-3, 0) s', '{:.2f}', 'more')
    pw(P['cons_last1_rew'], P['cons_last1_omi'], 'lick rate in the last 1 s before cue on [-1, 0) s',
       '{:.2f}', 'more')
    pw(P['bg08_rew'], P['bg08_omi'], 'background lick rate in the first 0.8 s after cue on (every '
       'trial is still in its background)', '{:.2f}', 'more')
    pw(P['cueoff_rew'], P['cueoff_omi'], 'cue on -> cue off (realized background, s; per-mouse median)',
       '{:.2f}', 'more')

    print('\nb  gap = cue_off - last lick of any type (per-mouse median over trials):')
    pw(P['gap_rew'], P['gap_omi'], 'gap (s), behavior cohort', '{:.2f}')
    pw(P['gap_sessmed_rew'], P['gap_sessmed_omi'], 'gap (s), per-mouse median of session medians',
       '{:.2f}')
    pw(P['gapmean_rew'], P['gapmean_omi'], 'gap (s), per-mouse mean over trials', '{:.2f}')
    print(f"  gap < 0.7 s (a lick inside the analysis window): {float((inc['gap'] < C.WINDOW).mean()) * 100:.3f}% "
          f"of included trials; minimum gap {inc['gap'].min():.3f} s")

    print('\nb  recording sessions (rec_trials/rec_licks, cheerios smc_q1 construction: missed trials '
          'dropped, prev = previous non-missed trial, last lick of any type, 30 s lookback):')
    q1 = pd.read_csv(CHEERIOS_Q1).set_index('session_id')
    Rq = R.set_index('session_id')
    dmax = max(float((Rq['gap_rew'] - q1['gap_rew'].reindex(Rq.index)).abs().max()),
               float((Rq['gap_omi'] - q1['gap_omit'].reindex(Rq.index)).abs().max()))
    print(f"  26 per-unit sessions / 9 mice: median of session medians {R['gap_rew'].median():.2f} "
          f"(after reward) vs {R['gap_omi'].median():.2f} s (after omission); mean of session medians "
          f"{R['gap_rew'].mean():.2f} vs {R['gap_omi'].mean():.2f}; shorter after reward in "
          f"{int((R['gap_rew'] < R['gap_omi']).sum())}/{len(R)} sessions; lick inside the 0.7 s "
          f"window on {R['in_window'].mean() * 100:.3f}% of trials")
    print(f"     vs cheerios lick_timing_sessions.csv (smc_q1, same 26): its median of session medians "
          f"{q1['gap_rew'].median():.2f} / {q1['gap_omit'].median():.2f} s; max per-session |diff| "
          f"{dmax:.4f} s")
    pm = R.groupby('mouse')[['gap_rew', 'gap_omi']].mean()
    _, p, n = C.paired_wilcoxon(pm['gap_rew'], pm['gap_omi'])
    print(f"     per mouse (mean of its session medians, 9 mice): median {pm['gap_rew'].median():.2f} vs "
          f"{pm['gap_omi'].median():.2f} s; shorter in {int((pm.gap_rew < pm.gap_omi).sum())}/{n} mice; "
          f"exact paired Wilcoxon {C.ptxt(p)}")
    print(f"     strict rule (n-1 = trial_id-1, not missed): median of session medians "
          f"{R['gap_rew_strict'].median():.2f} vs {R['gap_omi_strict'].median():.2f} s")
    D = R[R['decoder']]
    p13 = pd.read_csv(CHEERIOS_P13).set_index('session_id')
    Dq = D.set_index('session_id')
    dmx = max(float((Dq['gap_rew'] - p13['gap_rew'].reindex(Dq.index)).abs().max()),
              float((Dq['gap_omi'] - p13['gap_omi'].reindex(Dq.index)).abs().max()))
    print(f"  16 decoder sessions / {D['mouse'].nunique()} mice: median of session medians "
          f"{D['gap_rew'].median():.2f} vs {D['gap_omi'].median():.2f} s; shorter in "
          f"{int((D['gap_rew'] < D['gap_omi']).sum())}/{len(D)}")
    print(f"     vs cheerios gap_decoder.csv (smc_p13, the source of the quoted 1.28 / 3.30 s): "
          f"{p13['gap_rew'].median():.2f} / {p13['gap_omi'].median():.2f} s = MEDIAN across the 16 "
          f"decoder sessions of per-session medians; max per-session |diff| vs this script {dmx:.3f} s "
          f"(p13 uses the decoder's trial set)")

    print('\nc  P(>=1 background lick) = mean(~good_trial) (reward_spillover.py definition):')
    pw(P['pbad_rew'], P['pbad_omi'], 'P(>=1 BG lick), behavior cohort', '{:.3f}', 'more')
    pw(P['nbg_rew'], P['nbg_omi'], 'background licks per trial', '{:.2f}', 'more')
    # reward_spillover.py exactly: last third, misses dropped on trial n only, previous_trial_reward
    rs = nm.assign(po=(nm['previous_trial_reward'] > 0))
    g = rs.groupby(['mouse', 'po'])['bad'].mean().unstack()
    print(f"  reward_spillover.py's exact rule (previous_trial_reward, no adjacency, misses dropped on "
          f"n only): mean across mice {g[True].mean():.3f} vs {g[False].mean():.3f}; median "
          f"{g[True].median():.3f} vs {g[False].median():.3f}")
    print(f"  recording sessions (26, cheerios trial rule, num_bg_repeat > 0): median of sessions "
          f"{R['pbad_rew'].median():.3f} vs {R['pbad_omi'].median():.3f}")
    print(f"\nn trials per mouse (included): after reward {int(P['n_rew'].min())}-{int(P['n_rew'].max())}, "
          f"after omission {int(P['n_omi'].min())}-{int(P['n_omi'].max())}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'plot'
    if mode == 'run':
        build_cohort()
        build_rec()
        per_mouse_table()
    plot()
    numbers()


if __name__ == '__main__':
    main()
