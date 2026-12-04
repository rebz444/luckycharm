"""sb1 -- Task and trial structure (schematic) + the data checks behind it.

Brief: SHORT_BEHAVIOR_TALK.md, sb1. The figure is a schematic (no data drawn except the small
gray n / fraction line on panel c). Panels:
  a  one clean trial: cue on -> background (bg_drawn) -> cue off -> wait -> decision lick ->
     reward with probability p(wait) -> 3 s consumption -> next cue on (no ITI)
  b  a trial with one background lick: the lick restarts the background, which re-runs the
     same bg_drawn from that lick (scheduled cue off = last background lick + bg_drawn)
  c  why the analysis window [cue off - 0.7, cue off) is lick-free: cue off only arrives after
     bg_drawn (>= 0.8 s) with no lick. The 0.7 s window is shaded on a and b as well.

Data checks printed (every number the notes use):
  - fraction of trials with a lick onset inside [cue off - 0.7, cue off)
      recording sessions (26 / 9 mice): rec_licks.csv + rec_trials.csv (SMC quotes 0.01 %)
      behavior cohort, late third (14 mice): raw events files, cached per trial
  - bg_drawn values / range (events `time_bg` and trials_cleaned `bg_drawn`)
  - consumption duration: cue on(n) - decision(n-1)  [decision = the `consumption` event]
  - scheduled cue off = last background lick + bg_drawn: median residual

Events (events_processed_<dir>.csv): lick onset = key 'lick' value 1; cue on = first 'visual' 1
of the trial (the cue is re-sent at every background restart, it stays on); cue off = 'visual' 0;
decision = 'consumption' 1 (the decision lick is the in_wait lick onset just before it).

Run:  python sb1_task.py run    (parse events -> cache -> plot)
      python sb1_task.py plot   (plot from cache)
"""

import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.colors import to_rgba

import so_common as C

NAME = 'sb1_task'
COH_CACHE = os.path.join(C.RESULTS_DIR, 'sb1_cohort_late_trials.csv')
REC_CACHE = os.path.join(C.RESULTS_DIR, 'sb1_rec_trials.csv')

EV_COLS = ['session_time', 'block_num', 'session_trial_num', 'state', 'time_bg', 'value', 'key']
EV_KEYS = ['trial', 'background', 'visual', 'wait', 'consumption', 'lick']


# =============================================================================================
# data: per-trial landmarks from the raw events
# =============================================================================================
def events_path(d):
    return os.path.join(C.DATA_FOLDER, d, f'events_processed_{d}.csv')


def read_events(d):
    """Task events of one session (camera 'trigger' and pump pulses dropped)."""
    ev = pd.read_csv(events_path(d), usecols=EV_COLS)
    ev = ev[ev['key'].isin(EV_KEYS)].dropna(subset=['session_trial_num']).copy()
    ev['session_trial_num'] = ev['session_trial_num'].astype(int)
    return ev


def trial_landmarks(ev):
    """One row per trial: cue on/off, wait start, decision, background licks, bg_drawn, plus
    the lick onsets around cue off (from ALL of the session's licks, so a lick from the previous
    trial's consumption would count too)."""
    k, v = ev['key'], ev['value']
    grp = lambda m: ev[m].groupby('session_trial_num')['session_time']   # noqa: E731
    out = pd.DataFrame({
        't_start': grp((k == 'trial') & (v == 1)).min(),
        't_end': grp((k == 'trial') & (v == 0)).max(),
        'cue_on': grp((k == 'visual') & (v == 1)).min(),
        'cue_off': grp((k == 'visual') & (v == 0)).min(),
        'wait_start': grp((k == 'wait') & (v == 1)).min(),
        'decision': grp((k == 'consumption') & (v == 1)).min(),
        'first_bg_start': grp((k == 'background') & (v == 1)).min(),
        'last_bg_start': grp((k == 'background') & (v == 1)).max(),
        'bg_drawn_ev': ev.groupby('session_trial_num')['time_bg'].first(),
        'block_ev': ev.groupby('session_trial_num')['block_num'].first(),
    })
    lk = ev[(k == 'lick') & (v == 1)]
    bg = lk[lk['state'] == 'in_background']
    wt = lk[lk['state'] == 'in_wait']
    out['last_bg_lick'] = bg.groupby('session_trial_num')['session_time'].max()
    out['n_bg_licks_ev'] = bg.groupby('session_trial_num').size()
    out['n_bg_licks_ev'] = out['n_bg_licks_ev'].fillna(0).astype(int)
    out['decision_lick'] = wt.groupby('session_trial_num')['session_time'].max()
    out['n_wait_licks'] = wt.groupby('session_trial_num').size()
    out['n_wait_licks'] = out['n_wait_licks'].fillna(0).astype(int)

    L = np.sort(lk['session_time'].values)
    st = lk.sort_values('session_time')['state'].values
    co = out['cue_off'].values
    ok = np.isfinite(co)
    i_hi = np.searchsorted(L, co[ok], 'left')
    i_lo = np.searchsorted(L, co[ok] - C.WINDOW, 'left')
    n_win = np.full(len(out), np.nan)
    n_win[ok] = i_hi - i_lo
    gap = np.full(len(out), np.nan)
    gst = np.full(len(out), None, dtype=object)
    has = i_hi > 0
    idx = np.where(ok)[0]
    gap[idx[has]] = co[ok][has] - L[i_hi[has] - 1]
    gst[idx[has]] = st[i_hi[has] - 1]
    out['n_licks_window'] = n_win
    out['gap_last_lick_to_cueoff'] = gap
    out['state_last_lick'] = gst
    out.index.name = 'session_trial_num'
    return out.reset_index()


# Task-program stalls: one shared implementation in the repo root (task_timing.py), also used by
# the trial pipeline. Appended (not prepended) to sys.path so the root's utils.py can't shadow
# another `utils` already on the path.
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.append(_ROOT)
from task_timing import timing_lags, STALL_S   # noqa: E402,F401


def _one_session(d):
    try:
        lm = trial_landmarks(read_events(d))
        lm['dir'] = d
        return lm
    except Exception as e:     # report, never silently drop
        print(f'  !! {d}: {e}')
        return None


def build_cohort_cache():
    """Late-third sessions of the 14 Short mice: per-trial landmarks from the events files."""
    t = C.load_short_trials(['mouse', 'group', 'dir', 'session', 'session_trial_num',
                             'block_num', 'time_waited', 'reward', 'miss_trial', 'bg_drawn',
                             'bg_length', 'bg_repeats', 'num_bg_licks'])
    late = C.late_sessions(t)
    dirs = sorted(late['dir'].unique())
    print(f'[sb1] parsing events for {len(dirs)} late sessions ({late["mouse"].nunique()} mice)')
    with Pool(8) as pool:
        res = pool.map(_one_session, dirs, chunksize=4)
    bad = [d for d, r in zip(dirs, res) if r is None]
    lm = pd.concat([r for r in res if r is not None], ignore_index=True)
    m = late.merge(lm, on=['dir', 'session_trial_num'], how='left', indicator=True)
    print(f'[sb1] trials_cleaned late trials {len(late):,}; matched in events '
          f'{(m["_merge"] == "both").sum():,}; sessions failed {len(bad)} {bad}')
    m = m.drop(columns='_merge')
    m.to_csv(COH_CACHE, index=False)
    print(f'  cached {COH_CACHE}')
    return m


def build_rec_cache():
    """26 recording sessions: lick onsets in [cue off - 0.7, cue off) from rec_licks.csv."""
    tr = C.load_rec_trials()
    lk = C.load_rec_licks()
    rows = []
    for sid, d in tr.groupby('session_id'):
        L = np.sort(lk.loc[lk['session_id'] == sid, 'event_start_time'].values)
        co = (d['event_start_time'] + d['cue_off_time']).values
        i_hi = np.searchsorted(L, co, 'left')
        i_lo = np.searchsorted(L, co - C.WINDOW, 'left')
        gap = np.where(i_hi > 0, co - L[np.maximum(i_hi - 1, 0)], np.nan)
        rows.append(d.assign(n_licks_window=i_hi - i_lo, gap_last_lick_to_cueoff=gap))
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(REC_CACHE, index=False)
    print(f'  cached {REC_CACHE}')
    return out


# =============================================================================================
# numbers
# =============================================================================================
def pct(x):
    return f'{100 * x:.3f} %'


def summarize(coh, rec):
    N = {}
    print('\n--- column semantics vs events (late cohort trials) ---')
    c = coh.dropna(subset=['cue_off']).copy()
    d_bg = (c['bg_drawn'] - c['bg_drawn_ev']).abs()
    print(f'  trials_cleaned bg_drawn == events time_bg: {(d_bg < 1e-9).mean():.4f} of trials')
    bl = c['bg_length'] - (c['cue_off'] - c['t_start'])
    print(f'  bg_length - (cue off - trial start): median {bl.median() * 1e3:.2f} ms, '
          f'IQR [{bl.quantile(.25) * 1e3:.2f}, {bl.quantile(.75) * 1e3:.2f}] ms  '
          f'-> bg_length = realized background (trial start -> cue off, incl. restarts)')
    tw = c['time_waited'] - (c['decision'] - c['wait_start'])
    hit = ~c['miss_trial'].astype(bool)
    print(f'  time_waited - (decision - wait start), non-miss: median '
          f'{tw[hit].median() * 1e3:.3f} ms; wait start - cue off median '
          f'{(c["wait_start"] - c["cue_off"]).median() * 1e3:.1f} ms')
    print(f'  num_bg_licks == in_background lick onsets: '
          f'{(c["num_bg_licks"] == c["n_bg_licks_ev"]).mean():.4f}; bg_repeats == num_bg_licks: '
          f'{(c["bg_repeats"] == c["num_bg_licks"]).mean():.4f}')
    print(f'  in_wait lick onsets per non-miss trial: '
          f'{c.loc[hit, "n_wait_licks"].value_counts().sort_index().to_dict()}')

    # ---- bg_drawn
    print('\n--- bg_drawn ---')
    vals = np.round(c['bg_drawn_ev'], 3).value_counts().sort_index()
    for val, n in vals.items():
        print(f'  bg_drawn {val:.1f} s: {n:,} trials ({n / vals.sum():.3f})')
    allc = C.load_short_trials(['mouse', 'group', 'bg_drawn'], verbose=False)['bg_drawn']
    N['bg_min'], N['bg_max'] = float(allc.min()), float(allc.max())
    N['bg_mean_all'] = float(allc.mean())
    N['bg_values'] = [float(x) for x in sorted(np.round(allc.unique(), 3))]
    print(f'  all Short trials (trials_cleaned): min {N["bg_min"]:.2f}, max {N["bg_max"]:.2f}, '
          f'mean {N["bg_mean_all"]:.4f} s; values {N["bg_values"]}')

    # ---- consumption / no ITI
    print('\n--- consumption: cue on(n) - decision(n-1) ---')
    s = coh.sort_values(['dir', 'session_trial_num']).copy()
    g = s.groupby('dir')
    s['prev_decision'] = g['decision'].shift(1)
    s['prev_decision_lick'] = g['decision_lick'].shift(1)
    s['prev_tnum'] = g['session_trial_num'].shift(1)
    s['prev_block'] = g['block_num'].shift(1)
    adj = ((s['session_trial_num'] - s['prev_tnum']) == 1) & (s['block_num'] == s['prev_block'])
    cd = (s['cue_on'] - s['prev_decision'])[adj].dropna()
    cdl = (s['cue_on'] - s['prev_decision_lick'])[adj].dropna()
    win = (s['t_end'] - s['decision']).dropna()
    N['cons_med'] = cd.median()
    N['cons_q'] = cd.quantile([.01, .25, .75, .99]).values
    N['cons_n'] = len(cd)
    N['cons_lick_med'] = cdl.median()
    N['cons_win_med'] = win.median()
    print(f'  cohort late: cue on(n) - decision(n-1): median {N["cons_med"]:.3f} s, IQR '
          f'[{N["cons_q"][1]:.3f}, {N["cons_q"][2]:.3f}], 1-99 % [{N["cons_q"][0]:.3f}, '
          f'{N["cons_q"][3]:.3f}] s  (n = {N["cons_n"]:,} adjacent pairs)')
    print(f'  cohort late: cue on(n) - decision lick(n-1): median {N["cons_lick_med"]:.3f} s')
    print(f'  cohort late: consumption state length (trial end - decision): median '
          f'{N["cons_win_med"]:.4f} s')
    r = rec.sort_values(['session_id', 'trial_id']).copy()
    gr = r.groupby('session_id')
    prev_dec = gr['event_start_time'].shift(1) + gr['decision_time'].shift(1)
    prev_ok = (~gr['missed'].shift(1).fillna(True).astype(bool)) & \
        ((r['trial_id'] - gr['trial_id'].shift(1)) == 1)
    rcd = ((r['event_start_time'] + r['cue_on_time']) - prev_dec)[prev_ok].dropna()
    N['rec_cons_med'] = rcd.median()
    N['rec_cons_q'] = rcd.quantile([.25, .75]).values
    print(f'  recording sessions: cue on(n) - decision(n-1): median {N["rec_cons_med"]:.3f} s, '
          f'IQR [{N["rec_cons_q"][0]:.3f}, {N["rec_cons_q"][1]:.3f}] (n = {len(rcd):,}); '
          f'consumption_length median {rec["consumption_length"].median():.4f} s')

    # ---- scheduled cue off = last bg lick + bg_drawn
    print('\n--- scheduled cue off = last background lick + bg_drawn ---')
    wl = c[c['n_bg_licks_ev'] > 0]
    res_l = wl['cue_off'] - (wl['last_bg_lick'] + wl['bg_drawn_ev'])
    nl = c[c['n_bg_licks_ev'] == 0]
    res_0 = nl['cue_off'] - (nl['first_bg_start'] + nl['bg_drawn_ev'])
    res_0c = nl['cue_off'] - (nl['cue_on'] + nl['bg_drawn_ev'])
    res_r = c['cue_off'] - (c['last_bg_start'] + c['bg_drawn_ev'])
    N['res_lick_med'] = res_l.median()
    N['res_lick_q'] = res_l.quantile([.01, .25, .75, .99]).values
    N['res_lick_n'] = len(res_l)
    N['res_lick_in50'] = ((res_l >= 0) & (res_l < 0.05)).mean()
    N['res_0_med'] = res_0.median()
    N['res_0c_med'] = res_0c.median()
    print(f'  trials with >= 1 background lick (n = {N["res_lick_n"]:,}): cue off - (last bg lick '
          f'+ bg_drawn) median {N["res_lick_med"] * 1e3:.1f} ms, IQR '
          f'[{N["res_lick_q"][1] * 1e3:.1f}, {N["res_lick_q"][2] * 1e3:.1f}], 1-99 % '
          f'[{N["res_lick_q"][0] * 1e3:.1f}, {N["res_lick_q"][3] * 1e3:.1f}] ms; '
          f'in [0, 50) ms: {N["res_lick_in50"]:.4f}')
    print(f'  trials with no background lick (n = {len(nl):,}): cue off - (background start + '
          f'bg_drawn) median {N["res_0_med"] * 1e3:.1f} ms; cue off - (cue on + bg_drawn) median '
          f'{N["res_0c_med"] * 1e3:.1f} ms')
    print(f'  all trials: cue off - (last background (re)start event + bg_drawn) median '
          f'{res_r.median() * 1e3:.1f} ms, IQR [{res_r.quantile(.25) * 1e3:.1f}, '
          f'{res_r.quantile(.75) * 1e3:.1f}] ms')
    N['frac_bg_lick_trials'] = (c['n_bg_licks_ev'] > 0).mean()
    print(f'  fraction of late trials with >= 1 background lick: {N["frac_bg_lick_trials"]:.3f}')

    # ---- licks in the analysis window
    print('\n--- lick onsets in [cue off - 0.7, cue off) ---')
    cw = c.dropna(subset=['n_licks_window'])
    k, n = int((cw['n_licks_window'] > 0).sum()), len(cw)
    N['coh_win_k'], N['coh_win_n'] = k, n
    pm = cw.groupby('mouse')['n_licks_window'].apply(lambda x: (x > 0).mean())
    N['coh_win_pm_max'] = pm.max()
    N['coh_gap_min'] = cw['gap_last_lick_to_cueoff'].min()
    N['coh_gap_lt08'] = (cw['gap_last_lick_to_cueoff'] < 0.8).mean()
    N['coh_n_sess'] = cw['dir'].nunique()
    print(f'  behavior cohort late ({cw["mouse"].nunique()} mice, {N["coh_n_sess"]} sessions): '
          f'{k} of {n:,} trials = {pct(k / n)}; per-mouse max {pct(N["coh_win_pm_max"])}; '
          f'mice with any: {(pm > 0).sum()}')
    print(f'  last lick onset -> cue off: min {N["coh_gap_min"]:.4f} s; fraction < 0.8 s '
          f'{pct(N["coh_gap_lt08"])}; quantiles 0.01 % {cw["gap_last_lick_to_cueoff"].quantile(1e-4):.4f}'
          f' s, 1 % {cw["gap_last_lick_to_cueoff"].quantile(.01):.4f} s')
    if k:
        print('  the trials with a window lick:')
        print(cw.loc[cw['n_licks_window'] > 0, ['dir', 'session_trial_num', 'n_licks_window',
                                                 'gap_last_lick_to_cueoff', 'state_last_lick',
                                                 'n_bg_licks_ev', 'bg_drawn_ev']]
              .to_string(index=False))
    kr, nr = int((rec['n_licks_window'] > 0).sum()), len(rec)
    N['rec_win_k'], N['rec_win_n'] = kr, nr
    N['rec_gap_min'] = rec['gap_last_lick_to_cueoff'].min()
    print(f'  recording sessions ({rec["session_id"].nunique()} sessions / '
          f'{rec["mouse"].nunique()} mice): {kr} of {nr:,} trials = {pct(kr / nr)}; last lick -> '
          f'cue off min {N["rec_gap_min"]:.4f} s')
    if kr:
        print(rec.loc[rec['n_licks_window'] > 0, ['session_id', 'trial_id', 'n_licks_window',
                                                   'gap_last_lick_to_cueoff', 'num_bg_repeat']]
              .to_string(index=False))
    return N


def print_numbers(N):
    print('\n=== NUMBERS ===')
    print(f'sb1 bg_drawn: {N["bg_min"]:.1f}-{N["bg_max"]:.1f} s, values {N["bg_values"]} s '
          f'(0.1 s steps; mean {N["bg_mean_all"]:.4f} s, all Short trials)')
    print(f'sb1 consumption, cue on(n) - decision(n-1): behavior late median {N["cons_med"]:.3f} s '
          f'(IQR {N["cons_q"][1]:.3f}-{N["cons_q"][2]:.3f}); recording median '
          f'{N["rec_cons_med"]:.3f} s; consumption state itself {N["cons_win_med"]:.3f} s')
    print(f'sb1 cue off - (last background lick + bg_drawn): median {N["res_lick_med"] * 1e3:.1f} ms '
          f'(IQR {N["res_lick_q"][1] * 1e3:.1f}-{N["res_lick_q"][2] * 1e3:.1f} ms, n = '
          f'{N["res_lick_n"]:,} trials with a background lick); no-lick trials, cue off - '
          f'(cue on + bg_drawn) median {N["res_0c_med"] * 1e3:.1f} ms')
    print(f'sb1 late trials with >= 1 background lick: {100 * N["frac_bg_lick_trials"]:.1f} %')
    print(f'sb1 lick in analysis window, recording sessions (26 sessions / 9 mice): '
          f'{N["rec_win_k"]} / {N["rec_win_n"]:,} trials = {100 * N["rec_win_k"] / N["rec_win_n"]:.3f} %'
          f'; min last lick -> cue off {N["rec_gap_min"]:.3f} s')
    print(f'sb1 lick in analysis window, behavior cohort late (14 mice, {N["coh_n_sess"]} sessions): '
          f'{N["coh_win_k"]} / {N["coh_win_n"]:,} trials = '
          f'{100 * N["coh_win_k"] / N["coh_win_n"]:.4f} %; min last lick -> cue off '
          f'{N["coh_gap_min"]:.3f} s')


# =============================================================================================
# schematic
# =============================================================================================
# so_common palette only: cue bar GRAND, background epoch BAND gray, consumption = CONS tint,
# licks LICK gray (neutral event ticks, as on the neural rasters), decision lick GRAND.
C_CUE = C.GRAND
C_BGLICK = C.LICK
C_BG = C.BAND
C_WAIT = '#ffffff'
C_CONS_FILL = to_rgba(C.CONS, 0.20)
C_REWARD = C.OUTCOME[1]
C_OMIT = C.OUTCOME[0]
Y_CUE, Y_LICK, Y_EPOCH = 2.6, 1.55, 0.55


def _vline_label(ax, x, text, y0=0.1, y1=3.25, ls='-', color='0.2', dy=0.06, ha='center',
                 lw=0.8, fs=7.5):
    ax.plot([x, x], [y0, y1], ls=ls, color=color, lw=lw, zorder=3)
    ax.text(x, y1 + dy, text, ha=ha, va='bottom', fontsize=fs, color=color)


def _bracket(ax, x0, x1, y, text, color='0.25', fs=7, above=True, lw=0.8):
    h = 0.07
    s = 1 if above else -1
    ax.plot([x0, x0, x1, x1], [y - s * h, y, y, y - s * h], color=color, lw=lw, zorder=4,
            solid_capstyle='butt')
    ax.text((x0 + x1) / 2, y + s * 0.05, text, ha='center', va='bottom' if above else 'top',
            fontsize=fs, color=color)


def _epoch(ax, x0, x1, fc, label, ec='0.35', hatch=None, alpha=None, fs=7.5, tc='0.1'):
    ax.add_patch(Rectangle((x0, Y_EPOCH - 0.22), x1 - x0, 0.44, fc=fc, ec=ec, lw=0.7,
                           hatch=hatch, alpha=alpha, zorder=2))
    if label:
        ax.text((x0 + x1) / 2, Y_EPOCH, label, ha='center', va='center', fontsize=fs, color=tc,
                zorder=5)


def _ticks(ax, xs, color, lw=1.1, h=0.22, y=Y_LICK):
    for x in xs:
        ax.plot([x, x], [y - h, y + h], color=color, lw=lw, solid_capstyle='butt', zorder=4)


def _window(ax, cue_off, label=True, y0=0.1, y1=3.0):
    ax.add_patch(Rectangle((cue_off - C.WINDOW, y0), C.WINDOW, y1 - y0, fc=C.WINDOW_SHADE,
                           ec='none', zorder=0.5))
    if label:
        ax.text(cue_off - C.WINDOW / 2, Y_LICK, 'analysis\nwindow', ha='center', va='center',
                fontsize=6.5, color='#8a6d1f', linespacing=0.95, zorder=5)


def _row_labels(ax, x):
    for y, t in ((Y_CUE, 'cue'), (Y_LICK, 'licks'), (Y_EPOCH, 'epoch')):
        ax.text(x, y, t, ha='right', va='center', fontsize=7.5, color='0.35')


def _trial_axes(ax, xlim):
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.05, 3.75)
    ax.set_yticks([])
    for sp in ('left', 'top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.set_xticks(np.arange(-1, xlim[1] + 0.01, 1))
    ax.set_xlabel('time from cue on (s)')


def draw_clean_trial(ax, xlim):
    bg, wait = 1.0, 2.0
    cue_off, dec = bg, bg + wait
    nxt = dec + C.T_C
    _trial_axes(ax, xlim)
    _row_labels(ax, xlim[0] - 0.08)
    _window(ax, cue_off)
    # previous trial's consumption tail
    _epoch(ax, xlim[0] + 0.02, 0, C_CONS_FILL, '', ec='none')
    ax.text((xlim[0] + 0) / 2, Y_EPOCH, 'consumption\n(n-1)', ha='center', va='center',
            fontsize=6.3, color='0.3', linespacing=0.95, zorder=5)
    _ticks(ax, [-0.92, -0.78, -0.64], C.CONS, lw=0.9)
    ax.text((xlim[0] + 0) / 2, Y_LICK + 0.35, 'previous\noutcome', ha='center', va='bottom',
            fontsize=6.3, color='0.3', linespacing=0.95)
    # cue
    ax.add_patch(Rectangle((0, Y_CUE - 0.16), cue_off, 0.32, fc=C_CUE, ec='none', zorder=2))
    ax.plot([xlim[0], 0], [Y_CUE - 0.16] * 2, color='0.5', lw=0.8)
    ax.plot([cue_off, xlim[1]], [Y_CUE - 0.16] * 2, color='0.5', lw=0.8)
    # epochs
    _epoch(ax, 0, cue_off, C_BG, 'background')
    _epoch(ax, cue_off, dec, C_WAIT, 'wait')
    _epoch(ax, dec, nxt, C_CONS_FILL, 'consumption')
    _epoch(ax, nxt, xlim[1] - 0.02, C_BG, '', ec='0.35')
    # licks
    _ticks(ax, [dec], C.GRAND, lw=2.0, h=0.3)
    cons = dec + 0.09 + np.arange(0, 1.45, 0.14)
    _ticks(ax, cons, C.CONS, lw=0.9)
    ax.text(cons[-1] + 0.12, Y_LICK, 'consumption licks', ha='left', va='center', fontsize=6.8,
            color=C.CONS)
    # landmarks
    _vline_label(ax, 0, 'cue on')
    _vline_label(ax, cue_off, 'cue off')
    _vline_label(ax, dec, 'decision lick')
    _vline_label(ax, nxt, 'next cue on')
    # brackets
    _bracket(ax, 0, cue_off, Y_EPOCH + 0.3, 'bg_drawn 0.8-1.2 s')
    _bracket(ax, dec, nxt, Y_EPOCH + 0.3, '3 s')
    ax.annotate('reward with\nprobability p(wait)', xy=(dec + 0.05, Y_LICK + 0.3),
                xytext=(dec + 0.55, Y_CUE + 0.05), fontsize=6.8, color=C_REWARD, ha='left',
                va='center', linespacing=0.95,
                arrowprops=dict(arrowstyle='-|>', color=C_REWARD, lw=0.8,
                                shrinkA=1, shrinkB=1, mutation_scale=7))
    ax.text(nxt + 0.08, Y_LICK, 'next cue on =\ndecision lick + 3 s\n(no ITI)', ha='left',
            va='center', fontsize=6.5, color='0.3', linespacing=0.95)


def draw_restart_trial(ax, xlim):
    bg, lick, wait = 1.0, 0.55, 1.5
    sched0 = bg
    cue_off = lick + bg
    dec = cue_off + wait
    nxt = dec + C.T_C
    _trial_axes(ax, xlim)
    _row_labels(ax, xlim[0] - 0.08)
    _window(ax, cue_off)
    _epoch(ax, xlim[0] + 0.02, 0, C_CONS_FILL, '', ec='none')
    ax.text((xlim[0] + 0) / 2, Y_EPOCH, 'consumption\n(n-1)', ha='center', va='center',
            fontsize=6.3, color='0.3', linespacing=0.95, zorder=5)
    # cue stays on through the restart
    ax.add_patch(Rectangle((0, Y_CUE - 0.16), cue_off, 0.32, fc=C_CUE, ec='none', zorder=2))
    ax.plot([xlim[0], 0], [Y_CUE - 0.16] * 2, color='0.5', lw=0.8)
    ax.plot([cue_off, xlim[1]], [Y_CUE - 0.16] * 2, color='0.5', lw=0.8)
    # epochs: first background cut short by the lick, then a full bg_drawn from the lick
    _epoch(ax, 0, lick, C_BG, '', hatch='////')
    _epoch(ax, lick, cue_off, C_BG, 'background')
    _epoch(ax, cue_off, dec, C_WAIT, 'wait')
    _epoch(ax, dec, nxt, C_CONS_FILL, 'consumption')
    _epoch(ax, nxt, xlim[1] - 0.02, C_BG, '', ec='0.35')
    # licks
    _ticks(ax, [lick], C_BGLICK, lw=2.0, h=0.3)
    _ticks(ax, [dec], C.GRAND, lw=2.0, h=0.3)
    _ticks(ax, dec + 0.12 + np.array([0.0, 0.16, 0.31]), C.CONS, lw=0.9)
    ax.text(lick, Y_LICK + 0.34, 'background\nlick', ha='center', va='bottom', fontsize=6.8,
            color=C_BGLICK, linespacing=0.95)
    ax.add_patch(FancyArrowPatch((lick, Y_LICK - 0.1), (lick + 0.02, Y_EPOCH + 0.26),
                                 arrowstyle='-|>', mutation_scale=7, color=C_BGLICK, lw=0.8,
                                 zorder=6))
    # landmarks
    _vline_label(ax, 0, 'cue on')
    ax.plot([sched0, sched0], [Y_EPOCH - 0.22, 3.0], ls=(0, (2, 2)), color='0.55',
            lw=0.8, zorder=3)
    ax.text(sched0, 3.03, 'cancelled cue off', ha='center', va='bottom', fontsize=6.3,
            color='0.5')
    _vline_label(ax, cue_off, 'cue off')
    _vline_label(ax, dec, 'decision lick')
    _vline_label(ax, nxt, 'next cue on')
    _bracket(ax, lick, cue_off, Y_EPOCH + 0.3, 'same bg_drawn')
    ax.text(lick - 0.06, Y_EPOCH + 0.42, 'restart', ha='right', va='center', fontsize=6.8,
            color=C_BGLICK)
    _bracket(ax, dec, nxt, Y_EPOCH + 0.3, '3 s')
    ax.annotate('no reward\n(omission)', xy=(dec + 0.05, Y_LICK + 0.3),
                xytext=(dec + 0.55, Y_CUE + 0.05), fontsize=6.8, color=C_OMIT, ha='left',
                va='center', linespacing=0.95,
                arrowprops=dict(arrowstyle='-|>', color=C_OMIT, lw=0.8,
                                shrinkA=1, shrinkB=1, mutation_scale=7))
    ax.text(nxt + 0.08, Y_LICK, 'cue off =\nlast background lick\n+ bg_drawn', ha='left',
            va='center', fontsize=6.5, color='0.3', linespacing=0.95)


def draw_window_logic(ax, N):
    """Time axis relative to cue off: the last lick (or cue on) is >= bg_drawn >= 0.8 s back."""
    ax.set_xlim(-1.45, 0.35)
    ax.set_ylim(-0.1, 2.3)
    ax.set_yticks([])
    for sp in ('left', 'top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.set_xticks([-1.2, -1.0, -0.8, -0.7, 0])
    ax.set_xticklabels(['-1.2', '-1.0', '-0.8', '-0.7', '0'])
    ax.set_xlabel('time from cue off (s)')
    # window
    ax.add_patch(Rectangle((-C.WINDOW, 0.0), C.WINDOW, 1.95, fc=C.WINDOW_SHADE, ec='none',
                           zorder=0.5))
    ax.text(-C.WINDOW / 2, 0.2, 'analysis window\n0.7 s', ha='center', va='bottom',
            fontsize=7, color='#8a6d1f', linespacing=0.95)
    # where the last lick / cue on can sit: bg_drawn in [0.8, 1.2] s before cue off
    ax.add_patch(Rectangle((-1.2, 1.2), 0.4, 0.45, fc=C.BAND, ec='0.4', lw=0.7, zorder=2))
    ax.text(-1.0, 1.425, 'last lick\nor cue on', ha='center', va='center', fontsize=6.5,
            color='0.15', linespacing=1.0, zorder=3)
    # lick-free stretch
    ax.annotate('', xy=(0, 1.0), xytext=(-0.8, 1.0),
                arrowprops=dict(arrowstyle='<->', color='0.2', lw=0.9, mutation_scale=7))
    ax.text(-0.4, 1.05, 'no lick for bg_drawn >= 0.8 s', ha='center', va='bottom', fontsize=6.8,
            color='0.15')
    ax.plot([0, 0], [0, 2.0], color=C.GRAND, lw=1.2)
    ax.text(0, 2.03, 'cue off', ha='center', va='bottom', fontsize=7.5)
    ax.plot([-0.8, -0.8], [0.0, 1.2], ls=(0, (2, 2)), color='0.45', lw=0.8)
    C.header(ax, f'trials with a lick in the window: {N["rec_win_k"]} / {N["rec_win_n"]:,} '
                 f'({C.N_REC_LABEL}); {N["coh_win_k"]} / {N["coh_win_n"]:,} '
                 f'({C.N_COH_LABEL}, late sessions)', y=1.08, size=6.5)


def _simple_row(ax, y, lick=None, labels=True):
    """One trial as a single bar: background | wait | consumption, the cue above it, a few
    lick ticks, the analysis window shaded. `lick` = time of one background lick (restart)."""
    bg, wait = 1.0, 1.6
    t0 = 0.0 if lick is None else lick
    cue_off = t0 + bg
    dec = cue_off + wait
    nxt = dec + C.T_C
    h = 0.13                                   # half-height of the epoch bar
    # analysis window
    ax.add_patch(Rectangle((cue_off - C.WINDOW, y - h - 0.05), C.WINDOW, 2 * h + 0.42,
                           fc=C.WINDOW_SHADE, ec='none', zorder=0.5))
    # epochs
    if lick is not None:
        ax.add_patch(Rectangle((0, y - h), lick, 2 * h, fc=C_BG, ec='0.45', lw=0.6,
                               hatch='////', zorder=2))
    for x0, x1, fc, lab in ((t0, cue_off, C_BG, 'background'), (cue_off, dec, C_WAIT, 'wait'),
                            (dec, nxt, C_CONS_FILL, 'consumption')):
        ax.add_patch(Rectangle((x0, y - h), x1 - x0, 2 * h, fc=fc, ec='0.45', lw=0.6, zorder=2))
        ax.text((x0 + x1) / 2, y, lab, ha='center', va='center', fontsize=7, color='0.15',
                zorder=5)
    # cue: on from cue on to cue off
    ax.plot([0, cue_off], [y + h + 0.09] * 2, color=C_CUE, lw=3.2, solid_capstyle='butt',
            zorder=3)
    # licks
    yl0, yl1 = y + h + 0.17, y + h + 0.37
    ax.plot([dec, dec], [yl0, yl1], color=C.GRAND, lw=2.0, solid_capstyle='butt', zorder=4)
    for x in dec + 0.14 + np.arange(0, 1.3, 0.16):
        ax.plot([x, x], [yl0, yl1 - 0.06], color=C.CONS, lw=0.9, solid_capstyle='butt', zorder=4)
    if lick is not None:
        ax.plot([lick, lick], [yl0, yl1], color=C_BGLICK, lw=2.0, solid_capstyle='butt', zorder=4)
    # labels above
    ytxt = yl1 + 0.05
    kw = dict(ha='center', va='bottom', fontsize=7.5, color='0.15')
    if labels:
        ax.text(0, ytxt, 'cue on', **kw)
        ax.text(dec, ytxt, 'decision lick', **kw)
        ax.text(dec + 1.56, (yl0 + yl1) / 2 - 0.03, 'consumption licks', ha='left', va='center',
                fontsize=6.8, color=C.CONS)
        ax.text(cue_off + 0.08, y + h + 0.09, 'cue', ha='left', va='center', fontsize=6.8,
                color='0.3')
    ax.text(cue_off, ytxt, 'cue off', **kw)
    if lick is not None:
        ax.text(lick, ytxt, 'background lick', **kw)
    # durations below the bar
    yb = y - h - 0.05
    def brace(x0, x1, text):
        ax.plot([x0, x0, x1, x1], [yb + 0.03, yb, yb, yb + 0.03], color='0.35', lw=0.7)
        ax.text((x0 + x1) / 2, yb - 0.03, text, ha='center', va='top', fontsize=6.8, color='0.3')
    brace(t0, cue_off, 'restarts: same bg_drawn' if lick is not None else '0.8–1.2 s')
    if labels:
        brace(dec, nxt, '3 s, then the next cue on')
    return cue_off


def plot(N):
    """sb1, simplified 2026-09-29: one panel, two trials on a shared time axis."""
    fig, ax = plt.subplots(figsize=(7.4, 2.7))
    c1 = _simple_row(ax, 1.25)
    c2 = _simple_row(ax, 0.0, lick=0.55, labels=False)
    ax.text(-0.25, 1.25, 'no background\nlick', ha='right', va='center', fontsize=7.5,
            color='0.3', linespacing=1.0)
    ax.text(-0.25, 0.0, 'background\nlick', ha='right', va='center', fontsize=7.5,
            color='0.3', linespacing=1.0)
    ax.text(c2 - C.WINDOW / 2, -0.36, 'analysis window\n(last 0.7 s before cue off)',
            ha='center', va='top', fontsize=6.8, color='#8a6d1f', linespacing=1.0)
    ax.set_xlim(-1.35, 7.3)
    ax.set_ylim(-0.62, 2.05)
    ax.set_yticks([])
    for sp in ('left', 'top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.set_xticks(np.arange(0, 7.01, 1))
    ax.spines['bottom'].set_bounds(0, 7)
    ax.set_xlabel('time from cue on (s)')
    # SVG for Rebekah to polish (D5); PNG via the shared saver. No PDF.
    svg = os.path.join(C.FIG_DIR, f'{NAME}.svg')
    fig.savefig(svg, bbox_inches='tight')
    print(f'  -> {svg}')
    C.save(fig, NAME)


def main(mode):
    if mode == 'run':
        coh = build_cohort_cache()
        rec = build_rec_cache()
    else:
        coh = pd.read_csv(COH_CACHE)
        rec = pd.read_csv(REC_CACHE)
    N = summarize(coh, rec)
    plot(N)
    print_numbers(N)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'plot')
