"""sb5 -- The recording sessions are trained behavior (Tier 3), Short BG only.

    python analysis/short_only/sb5_recording_sessions.py [run|plot]

For reward rate, miss rate, CV of wait, median wait and BG-violation rate: first 5 sessions and
last third of the behavior cohort (14 mice; sb4's per-mouse values, fig1 definitions) and the 26
recording sessions (9 mice), one point per mouse. The 8 recording mice that are in the cohort
are connected across all three columns; RZ049 (not in the cohort) appears only in the
recording column (open diamond).

Recording-session metrics are computed from the neural pickles' trial tables
(C.load_rec_trials, the trials the neural slides use), per session then per mouse (mean over
that mouse's recording sessions):
  reward rate  = 5 ul x rewarded trials / session duration, duration = event_end_time of the
                 last trial - event_start_time of the first trial (first trial start -> end of
                 the last trial's consumption). Same unit as sb4 (ul/s); compared against the
                 cohort definition (sessions_cleaned rewards / session_time) on the 11 recording
                 days that are also in trials_cleaned.
  miss rate    = mean(missed)
  median / CV  = on wait with misses at the 60 s cap (wait = 60 for missed trials), as sb4
  BG violation = mean num_bg_repeat per trial (the pickle's name for trials_cleaned bg_repeats)
Stats: exact paired Wilcoxon late (cohort) vs recording on the 8 shared mice (floor p = 0.0078).
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import so_common as C
import sb4_learning as S4

REC_SESSION_METRICS = os.path.join(C.RESULTS_DIR, 'sb5_rec_session_metrics.csv')
MOUSE_CSV = os.path.join(C.RESULTS_DIR, 'sb5_mouse_metrics.csv')
OVERLAP_CSV = os.path.join(C.RESULTS_DIR, 'sb5_overlap_check.csv')
STATS_CSV = os.path.join(C.RESULTS_DIR, 'sb5_stats.csv')

REWARD_UL = 5.0
METRICS = [
    ('reward_rate',  'reward rate (µl/s)'),
    ('miss_rate',    'miss rate'),
    ('cv_wait',      'CV of wait'),
    ('median_wait',  'median wait (s)'),
    ('bg_violation', 'BG restarts / trial'),
]
ALL_KEYS = [k for k, _ in METRICS] + ['frac_rewarded']
PHASES = ['early', 'late', 'rec']
X = {'early': 0, 'late': 1, 'rec': 2}


# ---- compute -----------------------------------------------------------------------------
def rec_session_metrics():
    r = C.load_rec_trials()
    assert r['session_id'].nunique() == 26 and r['mouse'].nunique() == 9
    rows = []
    for sid, t in r.groupby('session_id'):
        t = t.sort_values('trial_id')
        missed = t['missed'].astype(bool)
        assert t.loc[missed, 'wait'].isna().all() and t.loc[~missed, 'wait'].notna().all()
        w60 = t['wait'].where(~missed, C.MAX_WAIT).astype(float)
        dur = t['event_end_time'].iloc[-1] - t['event_start_time'].iloc[0]
        rows.append({'session_id': sid, 'mouse': t['mouse'].iloc[0], 'date': t['date'].iloc[0],
                     'n_trials': len(t), 'duration_s': dur,
                     'n_rewarded': int(t['rewarded'].sum()),
                     'reward_rate': REWARD_UL * t['rewarded'].sum() / dur,
                     'miss_rate': missed.mean(),
                     'cv_wait': S4._cv(w60), 'median_wait': float(np.median(w60)),
                     'bg_violation': t['num_bg_repeat'].mean(),
                     'frac_rewarded': t['rewarded'].astype(bool).mean()})
    return pd.DataFrame(rows)


def overlap_check(rs, sm):
    """The 11 recording days also in trials_cleaned: rec-table metrics vs the cohort's."""
    sess = pd.read_csv(C.SESSIONS_PATH)
    sess = sess[sess['group'] == C.GROUP][['mouse', 'date', 'session', 'dir', 'session_time',
                                           'rewards', 'num_trials']]
    m = rs.merge(sess, on=['mouse', 'date'], how='inner')
    m = m.merge(sm[['mouse', 'session'] + ALL_KEYS], on=['mouse', 'session'],
                suffixes=('_rec', '_coh'))
    m['duration_minus_session_time'] = m['duration_s'] - m['session_time']
    m['rewards_ul_rec'] = REWARD_UL * m['n_rewarded']
    return m


def run():
    print('=' * 78)
    print('sb5  run: recording-session behavior vs cohort early (first 5) / late (last third)')
    if not os.path.exists(S4.MOUSE_CSV):
        print('  sb4 cache missing -> running sb4 first')
        S4.run()
    rs = rec_session_metrics()
    sm = pd.read_csv(S4.SESSION_CSV)
    ov = overlap_check(rs, sm)
    mp = pd.read_csv(S4.MOUSE_CSV)
    coh = mp[['mouse', 'phase', 'n_sessions'] + ALL_KEYS]
    rec = (rs.groupby('mouse')[ALL_KEYS].mean()
           .assign(n_sessions=rs.groupby('mouse').size()).reset_index().assign(phase='rec'))
    mm = pd.concat([coh, rec[coh.columns]], ignore_index=True)

    rows = []
    for k in ALL_KEYS:
        w = mm.pivot(index='mouse', columns='phase', values=k)
        shared = w.dropna(subset=['late', 'rec']).index
        _, p_lr, n_lr = C.paired_wilcoxon(w.loc[shared, 'late'], w.loc[shared, 'rec'])
        _, p_er, _ = C.paired_wilcoxon(w.loc[shared, 'early'], w.loc[shared, 'rec'])
        rows.append({'metric': k, 'early_median_14': w['early'].median(),
                     'late_median_14': w['late'].median(),
                     'rec_median_9': w['rec'].median(),
                     'rec_session_median_26': rs[k].median(),
                     'late_median_8': w.loc[shared, 'late'].median(),
                     'rec_median_8': w.loc[shared, 'rec'].median(),
                     'n_shared': n_lr, 'wilcoxon_late_vs_rec_p': p_lr,
                     'wilcoxon_early_vs_rec_p': p_er,
                     'n_rec_gt_late': int((w.loc[shared, 'rec'] > w.loc[shared, 'late']).sum()),
                     'rec49': w.loc['RZ049', 'rec']})
    st = pd.DataFrame(rows)
    rs.to_csv(REC_SESSION_METRICS, index=False)
    mm.to_csv(MOUSE_CSV, index=False)
    ov.to_csv(OVERLAP_CSV, index=False)
    st.to_csv(STATS_CSV, index=False)
    print(f'  cached {REC_SESSION_METRICS}\n         {MOUSE_CSV}\n         {OVERLAP_CSV}\n'
          f'         {STATS_CSV}')
    return plot()


# ---- plot --------------------------------------------------------------------------------
def _panel(ax, mm, st, k, ylab, mice, cmap, rec_only, hero=False):
    w = mm.pivot(index='mouse', columns='phase', values=k)
    ms, lw = (4.8, 1.1) if hero else (3.2, 0.75)
    for m in mice:
        xs = [X[p] for p in PHASES if p in w.columns and np.isfinite(w.loc[m, p])]
        ys = [w.loc[m, p] for p in PHASES if p in w.columns and np.isfinite(w.loc[m, p])]
        if m in rec_only:
            ax.plot(xs, ys, 'D', ms=ms + 0.6, mfc='white', mec=cmap[m], mew=1.3, zorder=4)
            continue
        ax.plot(xs, ys, '-', color=cmap[m], lw=lw, alpha=0.8, zorder=2)
        ax.plot(xs, ys, 'o', ms=ms, mfc=cmap[m], mec='white', mew=0.4, zorder=3)
    meds = {p: np.nanmedian(w[p]) for p in PHASES}
    for p, v in meds.items():
        ax.plot([X[p] - 0.18, X[p] + 0.18], [v, v], color=C.GRAND, lw=2.6 if hero else 2.2,
                zorder=5, solid_capstyle='round')
    ax.set_xlim(-0.45, 2.45)
    ax.set_xticks([0, 1, 2])
    if hero:
        ax.set_xticklabels(['first 5 sessions\n14 mice', 'last third\n14 mice',
                            'recording\n26 sessions\n9 mice'])
    else:
        ax.set_xticklabels(['early', 'late', 'rec.'])
    ax.set_ylabel(ylab)
    if k in ('miss_rate', 'bg_violation'):
        ax.set_ylim(bottom=0)
    lo, _ = ax.get_ylim()
    top = np.nanmax(w.values)
    ax.set_ylim(lo, top + (top - lo) * 0.2)
    p = st.loc[k, 'wilcoxon_late_vs_rec_p']
    C.sig_bracket(ax, 1, 2, top + (top - lo) * 0.07, C.stars(p), fs=8.5 if hero else 7.5)
    if hero:
        C.header(ax, f'late vs recording, 8 shared mice: Wilcoxon {C.ptxt(p)}', y=1.03, size=7)
    else:
        C.header(ax, f'late vs rec., 8 mice: {C.ptxt(p)}', y=1.03, size=6.3)
    return w, meds


def plot():
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    mm = pd.read_csv(MOUSE_CSV)
    st = pd.read_csv(STATS_CSV).set_index('metric')
    mice = sorted(mm['mouse'].unique())
    cmap = C.mouse_colors(mice)
    rec_only = sorted(set(mm.loc[mm.phase == 'rec', 'mouse'])
                      - set(mm.loc[mm.phase == 'late', 'mouse']))

    fig = plt.figure(figsize=(9.6, 5.4))
    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.25, 2], wspace=0.22,
                     left=0.075, right=0.885, top=0.9, bottom=0.17)
    axa = fig.add_subplot(outer[0])
    k, ylab = METRICS[0]
    w, meds = _panel(axa, mm, st, k, ylab, mice, cmap, rec_only, hero=True)
    axa.text(2.24, meds['rec'], 'median', ha='left', va='center', fontsize=7, color=C.GRAND)
    for m in rec_only:
        yr = axa.get_ylim()[1] - axa.get_ylim()[0]
        axa.annotate(f'{m}\n(recording only)', xy=(2, w.loc[m, 'rec']),
                     xytext=(1.55, w.loc[m, 'rec'] - yr * 0.1),
                     ha='center', va='top', fontsize=6.5, color='0.3',
                     arrowprops=dict(arrowstyle='-', color='0.5', lw=0.6,
                                     shrinkA=0, shrinkB=3))
    C.panel(axa, 'a', offset=(-36, 14))

    right = GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[1], hspace=0.62, wspace=0.5)
    for i, ((k, ylab), letter) in enumerate(zip(METRICS[1:], 'bcde')):
        ax = fig.add_subplot(right[i // 2, i % 2])
        _panel(ax, mm, st, k, ylab, mice, cmap, rec_only)
        C.panel(ax, letter, offset=(-32, 12))

    extra = [plt.Line2D([], [], ls='', marker='D', ms=4.4, mfc='white', mec=cmap[rec_only[0]],
                        mew=1.2, label=f'{", ".join(rec_only)}')]
    C.mouse_legend(fig, cmap, [m for m in mice if m not in rec_only], loc=(0.893, 0.53),
                   extra=extra)
    fig.text(0.075, 0.015,
             'early / late: behavior cohort, each mouse\'s first 5 sessions / last third, '
             '14 mice (sb4). rec.: recording sessions, 26 sessions / 9 mice; one point per mouse '
             '= mean over its recording sessions.\nLines join a mouse across columns (8 recording '
             'mice are in the cohort; RZ049, open diamond, is not). Black bars = median across '
             'mice. Stars: exact paired Wilcoxon,\nlate vs recording, 8 shared mice. Wait metrics '
             'include misses at the 60 s cap. Recording reward rate = 5 \u00b5l x rewards / (first '
             'trial start to last trial end).',
             fontsize=6.1, color='0.3', va='bottom')
    C.save(fig, 'sb5_recording_sessions')
    return report(mm, st)


# ---- numbers -----------------------------------------------------------------------------
def report(mm, st):
    rs = pd.read_csv(REC_SESSION_METRICS)
    ov = pd.read_csv(OVERLAP_CSV)
    print('\n=== NUMBERS ===')
    print(f'sb5  cohort early/late: 14 mice (sb4 per-mouse means over phase sessions); recording: '
          f'{rs["session_id"].nunique()} sessions / {rs["mouse"].nunique()} mice, per mouse = mean '
          f'over its sessions ({rs.groupby("mouse").size().min()}-'
          f'{rs.groupby("mouse").size().max()} sessions)')
    print('  misses at the 60 s cap for median / CV (rec: wait = 60 for missed trials); '
          'reward rate in ul/s')
    print(f'  shared mice (late vs rec. Wilcoxon, exact, n = 8): '
          f'{sorted(set(mm.loc[mm.phase == "rec", "mouse"]) & set(mm.loc[mm.phase == "late", "mouse"]))}'
          f'; recording only: RZ049')
    print(f'  {"metric":14s} {"early(14)":>9s} {"late(14)":>9s} {"rec(9)":>9s} {"rec sess(26)":>12s}'
          f' {"late(8)":>8s} {"rec(8)":>8s} {"p late-rec":>10s} {"rec>late":>8s} '
          f'{"p early-rec":>11s} {"RZ049":>7s}')
    for k in ALL_KEYS:
        r = st.loc[k]
        f = (lambda v: f'{v:.4f}') if k == 'miss_rate' else (lambda v: f'{v:.3f}')
        print(f'  {k:14s} {f(r.early_median_14):>9s} {f(r.late_median_14):>9s} '
              f'{f(r.rec_median_9):>9s} {f(r.rec_session_median_26):>12s} '
              f'{f(r.late_median_8):>8s} {f(r.rec_median_8):>8s} {r.wilcoxon_late_vs_rec_p:10.4f} '
              f'{int(r.n_rec_gt_late):>6d}/8 {r.wilcoxon_early_vs_rec_p:11.4f} {f(r.rec49):>7s}')
    print('  (fraction rewarded is printed for context; not a panel)')
    print('  recording-session reward rate in rewards/min: median session '
          f'{rs["reward_rate"].median() / REWARD_UL * 60:.2f}; cohort late (14 mice) '
          f'{st.loc["reward_rate", "late_median_14"] / REWARD_UL * 60:.2f}')
    print(f'\n  definition check on the {len(ov)} recording days also in trials_cleaned '
          '(rec-table value vs cohort value, same day):')
    print(f'    trials: rec {ov["n_trials"].sum()} vs cohort num_trials '
          f'{int(ov["num_trials"].sum())}; rewards (ul) rec {ov["rewards_ul_rec"].sum():.0f} vs '
          f'sessions_cleaned {ov["rewards"].sum():.0f}')
    print(f'    duration (first start -> last end) - session_time: median '
          f'{ov["duration_minus_session_time"].median():+.1f} s '
          f'(range {ov["duration_minus_session_time"].min():+.1f} to '
          f'{ov["duration_minus_session_time"].max():+.1f})')
    for k in ALL_KEYS:
        d = ov[f'{k}_rec'] - ov[f'{k}_coh']
        rel = d / ov[f'{k}_coh'].replace(0, np.nan)
        print(f'    {k:14s} max |rec - cohort| {np.abs(d).max():.4g}  median rel. diff '
              f'{np.nanmedian(rel) * 100:+.2f} %')
    print('  per recording session:')
    for _, r in rs.iterrows():
        print(f'    {r.session_id:22s} n={r.n_trials:4d} dur={r.duration_s:7.1f}s '
              f'rr={r.reward_rate:.3f} miss={r.miss_rate:.4f} cv={r.cv_wait:.3f} '
              f'med={r.median_wait:.3f} bg={r.bg_violation:.3f}')
    # when were the recording days relative to the cohort's training window?
    tr = pd.read_csv(C.SESSIONS_PATH)
    tr = tr[tr['group'] == C.GROUP].groupby('mouse')['date'].max()
    gaps = []
    for m, d in rs.groupby('mouse'):
        if m in tr.index:
            g = (pd.to_datetime(d['date']) - pd.to_datetime(tr[m])).dt.days
            gaps.append(f'{m} {g.min():+d}..{g.max():+d} d')
    print('  recording day minus the mouse\'s last cohort session date: ' + ', '.join(gaps))
    return st


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'run'
    run() if mode == 'run' else plot()
