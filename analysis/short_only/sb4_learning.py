"""sb4 -- Mice learn the task (first 5 sessions vs late third), Short BG only.

    python analysis/short_only/sb4_learning.py [run|plot]

Panels
  Four columns (BG restarts, CV of wait, reward rate, miss rate), each pairing:
  a-d  (top) early = each mouse's first 5 sessions (fig1 task2 N_EARLY) vs late = its last
       third (C.late_sessions), one paired line per mouse (14), heavy black = group median;
       stars = exact paired Wilcoxon across mice;
  e-h  (bottom) the learning curve over training sessions: thin per-mouse lines + mean +/- SEM
       across mice, first 5 sessions shaded.
  Median wait and fraction rewarded are computed and printed, not drawn. No fit on the
       figure; the log(session) LMM (fig1 task2_stats fit_logsession) is printed as the
       window-free check ("you chose the windows").
2026-09-29: early changed from the first third (brief D3) to the first 5 sessions at Rebekah's
request, matching fig1's task2_early_vs_late_box. The thirds contrast is printed as a sensitivity
(it dilutes the contrast: most learning happens in the first sessions).

Definitions are copied verbatim from analysis/fig1/task2_learning_curves.py
(compute_session_metrics, add_reward_rate) and task2_stats.py (_fit, fit_logsession), and the
per-session table is asserted against fig1's cached task2_session_metrics.csv.
  - wait metrics (median, CV) include misses at the 60 s cap (time_waited = 60);
  - reward rate = sessions_cleaned `rewards` / `session_time`. NOTE `rewards` is reward VOLUME
    in ul (sum of the 5-ul `reward` column; asserted), so the unit is ul/s (fig1 labels it
    "rew/s"); divide by 5 for rewards/s;
  - BG-violation rate = mean bg_repeats per trial; CV = std(ddof=1)/mean.
Per mouse, a phase value = mean of that mouse's per-session values in the phase (as fig1's
early_late_table), exactly fig1's early / late definition.
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import statsmodels.formula.api as smf

import so_common as C

warnings.filterwarnings('ignore')

SESSION_CSV = os.path.join(C.RESULTS_DIR, 'sb4_session_metrics.csv')
MOUSE_CSV = os.path.join(C.RESULTS_DIR, 'sb4_mouse_phase.csv')
STATS_CSV = os.path.join(C.RESULTS_DIR, 'sb4_stats.csv')
FIG1_SESSION_CSV = os.path.join(C.C1.RESULTS_DIR, 'task2_session_metrics.csv')
FIG1_LMM_CSV = os.path.join(C.C1.RESULTS_DIR, 'task2_lmm_logsession.csv')

# (column, y label, fig1 METRICS title (key into the cached LMM csv), improvement direction)
METRICS = [
    ('reward_rate',   'reward rate (µl/s)', 'Reward rate',        +1),
    ('miss_rate',     'miss rate',               'Miss-trial rate',    -1),
    ('cv_wait',       'CV of wait',              'CV of time waited',  -1),
    ('bg_violation',  'BG restarts / trial',     'BG-violation rate',  -1),
    ('median_wait',   'median wait (s)',         'Median time waited', +1),
    ('frac_rewarded', 'fraction rewarded',       'Fraction rewarded',  +1),
]
CURVE_METRICS = METRICS[:4]
EXPECTED_LMM_P = {'reward_rate': 1e-3, 'miss_rate': 0.03, 'cv_wait': 3e-3, 'bg_violation': 0.09,
                  'median_wait': 'n.s.', 'frac_rewarded': 'n.s.'}


# ---- verbatim from analysis/fig1/task2_learning_curves.py --------------------------------
def _cv(x):
    x = np.asarray(x, dtype=float)
    m = np.nanmean(x)
    return np.nanstd(x, ddof=1) / m if m else np.nan


def compute_session_metrics(trials):
    """One row per (mouse, session) with the trial-derived Task 2 metrics."""
    trials = trials.copy()
    trials['miss_trial'] = trials['miss_trial'].astype(bool)
    # Wait-based metrics include miss trials at the 60 s cap (time_waited = 60.0).
    wait = (trials.groupby(['group', 'mouse', 'session'])['time_waited']
            .agg(median_wait='median', cv_wait=_cv))
    rates = trials.groupby(['group', 'mouse', 'session']).agg(
        n_trials=('time_waited', 'size'),
        frac_rewarded=('reward', lambda r: np.mean(np.asarray(r) > 0)),
        miss_rate=('miss_trial', 'mean'),
        bg_violation=('bg_repeats', 'mean'),
    )
    return rates.join(wait).reset_index()


def add_reward_rate(session_metrics, sessions_log):
    """Merge reward_rate = rewards / session_time (per mouse-session) from the log."""
    if 'reward_rate' in session_metrics.columns:
        return session_metrics
    s = sessions_log.copy()
    s['reward_rate'] = s['rewards'] / s['session_time']
    rr = s[['mouse', 'session', 'reward_rate']].drop_duplicates(['mouse', 'session'])
    return session_metrics.merge(rr, on=['mouse', 'session'], how='left')


# ---- verbatim from analysis/fig1/task2_stats.py ------------------------------------------
def _fit(formula, data, slope_term):
    """Random slope on `slope_term`; fall back to random intercept if degenerate."""
    try:
        r = smf.mixedlm(formula, data, groups=data['mouse'],
                        re_formula=f'~{slope_term}').fit(method='lbfgs')
        if np.isfinite(r.cov_re.values).all():
            return r
    except Exception:
        pass
    return smf.mixedlm(formula, data, groups=data['mouse']).fit(method='lbfgs')


def fit_logsession(d, key):
    """metric ~ log1p(session) for ONE group. Returns (intercept, log_slope, p)."""
    d = d.dropna(subset=[key]).copy()
    d['log_session'] = np.log1p(d['session'])
    r = _fit(f'{key} ~ log_session', d, 'log_session')
    return r.params['Intercept'], r.params['log_session'], r.pvalues['log_session']


def fit_phase(sm, key, col='phase'):
    """task2_stats.fit_phase: metric ~ late, RE intercept + slope (fig1's box-plot stars)."""
    sub = sm[sm[col].notna()].dropna(subset=[key]).copy()
    sub['phase'] = sub[col]
    sub['late'] = (sub['phase'] == 'late').astype(float)
    r = _fit(f'{key} ~ late', sub, 'late')
    return r.params.get('late', np.nan), r.pvalues.get('late', np.nan)


# ---- compute -----------------------------------------------------------------------------
N_EARLY = 5   # fig1 task2_learning_curves.N_EARLY


def tag_phases(sm, n_early=N_EARLY):
    """fig1 task2_stats.tag_phase: 'early' = first n_early sessions, 'late' = last ceil(n/3)."""
    out = []
    for _, d in sm.groupby('mouse'):
        d = d.sort_values('session').copy()
        k = int(np.ceil(len(d) / 3))
        ph = np.full(len(d), None, dtype=object)
        ph[:n_early] = 'early'
        ph[-k:] = 'late'
        out.append(d.assign(phase=ph))
    return pd.concat(out, ignore_index=True)

def session_metrics(verbose=True):
    """Per (mouse, session) fig1 metrics for the 14 Short mice, tagged early (first 5) / late."""
    trials = C.load_short_trials(['mouse', 'group', 'dir', 'session', 'time_waited', 'reward',
                                  'miss_trial', 'bg_repeats'], verbose=verbose)
    miss_w = trials.loc[trials['miss_trial'], 'time_waited']
    assert np.allclose(miss_w, C.MAX_WAIT), 'misses are not at the 60 s cap'
    sess = pd.read_csv(C.SESSIONS_PATH)
    sess = sess[sess['group'] == C.GROUP]
    vol = trials.groupby('dir')['reward'].sum()
    chk = sess.set_index('dir')['rewards'].reindex(vol.index)
    assert np.allclose(chk.values, vol.values), 'sessions_cleaned rewards != sum of reward (ul)'
    sm = add_reward_rate(compute_session_metrics(trials), sess)
    sm = tag_phases(sm)
    sm['phase_thirds'] = C.tag_thirds(sm[['mouse', 'session']])['phase'].values
    return sm, trials


def check_against_fig1(sm):
    """The per-session table must equal fig1's cached one (Short rows)."""
    if not os.path.exists(FIG1_SESSION_CSV):
        print('  [check] fig1 task2_session_metrics.csv not found; skipped')
        return np.nan
    f1 = pd.read_csv(FIG1_SESSION_CSV)
    f1 = f1[f1['group'] == C.GROUP]
    m = sm.merge(f1, on=['mouse', 'session'], suffixes=('', '_f1'))
    assert len(m) == len(sm) == len(f1), (len(m), len(sm), len(f1))
    dmax = max(np.nanmax(np.abs(m[k] - m[f'{k}_f1'])) for k, *_ in METRICS)
    print(f'  [check] per-session metrics vs fig1 cache: {len(m)} rows, max |diff| {dmax:.2e}')
    assert dmax < 1e-9
    return dmax


def mouse_phase_table(sm):
    rows = []
    for (mouse, ph), d in sm[sm['phase'].notna()].groupby(['mouse', 'phase']):
        rec = {'mouse': mouse, 'phase': ph, 'n_sessions': len(d)}
        for k, *_ in METRICS:
            rec[k] = d[k].mean()
        rows.append(rec)
    return pd.DataFrame(rows)


def thirds_table(sm, k):
    """Sensitivity: the brief's D3 early (first third) vs the late third."""
    w = sm[sm['phase_thirds'].notna()].groupby(['mouse', 'phase_thirds'])[k].mean().unstack()
    return w.reset_index().rename(columns={'early': 'early3'})


def stats_table(sm, mp):
    cached = pd.read_csv(FIG1_LMM_CSV) if os.path.exists(FIG1_LMM_CSV) else None
    rows = []
    for k, ylab, title, sign in METRICS:
        w = mp.pivot(index='mouse', columns='phase', values=k)
        e, l = w['early'].values, w['late'].values
        _, p, n = C.paired_wilcoxon(e, l)
        b0, b1, lp = fit_logsession(sm, k)
        pc, pp = fit_phase(sm, k)
        t3 = thirds_table(sm, k)
        _, p3, _ = C.paired_wilcoxon(t3['early3'], t3['late'])
        rec = {'metric': k, 'label': ylab, 'n_mice': n,
               'early_median': np.median(e), 'late_median': np.median(l),
               'late_minus_early_median': np.median(l - e),
               'wilcoxon_p': p, 'n_late_gt_early': int((l > e).sum()),
               'n_late_lt_early': int((l < e).sum()), 'improve_sign': sign,
               'n_improving': int((np.sign(l - e) == sign).sum()),
               'lmm_intercept': b0, 'lmm_log_slope': b1, 'lmm_p': lp,
               'phase_lmm_coef': pc, 'phase_lmm_p': pp,
               'early3_median': t3['early3'].median(), 'wilcoxon_p_thirds': p3,
               'n_improving_thirds': int((np.sign(t3['late'] - t3['early3']) == sign).sum())}
        if cached is not None:
            c = cached[(cached['metric'] == title) & (cached['group'] == 'Short BG')]
            rec['lmm_p_fig1_cache'] = float(c['p'].iloc[0]) if len(c) else np.nan
            rec['lmm_slope_fig1_cache'] = float(c['log_slope'].iloc[0]) if len(c) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def run():
    print('=' * 78)
    print('sb4  run: per-session fig1 metrics, first 5 vs late third, Wilcoxon (+ LMMs printed)')
    sm, _ = session_metrics()
    check_against_fig1(sm)
    mp = mouse_phase_table(sm)
    st = stats_table(sm, mp)
    sm.to_csv(SESSION_CSV, index=False)
    mp.to_csv(MOUSE_CSV, index=False)
    st.to_csv(STATS_CSV, index=False)
    print(f'  cached {SESSION_CSV}\n         {MOUSE_CSV}\n         {STATS_CSV}')
    return plot()


# ---- plot --------------------------------------------------------------------------------
def _fmt(v, k):
    if k == 'miss_rate':
        return f'{v:.4f}'
    return f'{v:.3f}'


PLOT_METRICS = ['bg_violation', 'cv_wait', 'reward_rate', 'miss_rate']   # figure order (columns)
COL_TITLE = {'bg_violation': 'BG restarts', 'cv_wait': 'CV of wait',
             'reward_rate': 'reward rate', 'miss_rate': 'miss rate'}
YLAB = {k: ylab for k, ylab, *_ in METRICS}


def _paired_panel(ax, mp, st, k, mice, cmap, sm=None):
    w = mp.pivot(index='mouse', columns='phase', values=k).loc[mice]
    if sm is not None:           # every early / late session behind the per-mouse means
        rng = np.random.default_rng(C.RANDOM_SEED)
        for x, ph in ((0, 'early'), (1, 'late')):
            d = sm[sm['phase'] == ph]
            xs = x + rng.uniform(-0.16, 0.16, len(d))
            ax.scatter(xs, d[k], s=5, c=[cmap[m] for m in d['mouse']], alpha=0.35,
                       linewidths=0, zorder=1)
    sa, sb = C.paired_lines(ax, w['early'].values, w['late'].values, mice, cmap, ms=3.6, lw=0.8)
    ax.set_xlim(-0.3, 1.3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['early', 'late'])
    ax.set_ylabel(YLAB[k])
    v = w.values
    if sm is not None:           # axis from the sessions, cropped at the 1st / 99th percentile
        sv = sm.loc[sm['phase'].notna(), k]
        v = np.r_[v.ravel(), np.nanpercentile(sv, [1, 99])]
    lo, top = np.nanmin(v), np.nanmax(v)
    pad = (top - lo) * 0.06
    lo = 0 if k == 'miss_rate' else lo - pad
    ax.set_ylim(lo, top + (top - lo) * 0.13)
    p = st.loc[k, 'wilcoxon_p']
    C.sig_bracket(ax, 0, 1, top + (top - lo) * 0.05, C.stars(p), fs=8)
    return sa, sb


def _curve_panel(ax, sm, k, mice, cmap, first=False, dots=False):
    if dots:                     # all sessions as dots, colored by mouse
        ax.scatter(sm['session'], sm[k], s=5, c=[cmap[m] for m in sm['mouse']], alpha=0.5,
                   linewidths=0, zorder=2)
    else:
        for m in mice:
            d = sm[sm['mouse'] == m].sort_values('session')
            ax.plot(d['session'], d[k], '-', color=cmap[m], lw=0.5, alpha=0.35, zorder=2)
    grid = np.arange(0, sm['session'].max() + 1)
    piv = sm.pivot(index='session', columns='mouse', values=k)
    nm = piv.notna().sum(1)
    mu = piv.mean(1).where(nm >= 5)
    se = (piv.std(1, ddof=1) / np.sqrt(nm)).where(nm >= 5)
    ax.axvspan(-0.5, N_EARLY - 0.5, color=C.BAND, lw=0, zorder=0)
    ax.fill_between(mu.index, mu - se, mu + se, color=C.GRAND, alpha=0.18, lw=0, zorder=4)
    ax.plot(mu.index, mu, color=C.GRAND, lw=1.6, zorder=5)
    ax.set_xlabel('training session')
    ax.set_ylabel(YLAB[k])
    ax.set_xlim(-0.5, grid[-1])
    # crop to where the data are (5th-95th percentile of session values, widened to keep the
    # whole mean +/- SEM band), not single spikes
    q_lo, q_hi = np.nanpercentile(sm[k], [5, 95])
    q_lo, q_hi = min(q_lo, np.nanmin(mu - se)), max(q_hi, np.nanmax(mu + se))
    lo = 0 if k in ('miss_rate', 'bg_violation') else q_lo
    ax.set_ylim(lo, q_hi)
    n_out = int((sm[k] > q_hi).sum())
    print(f'  [sb4 curve {k}] y-axis {lo:.3g}-{q_hi:.3g}; {n_out} session values above')


def plot(sessions=False):
    """Four metrics as columns; each column pairs the early-vs-late dots (top) with the learning
    curve (bottom). Median wait and fraction rewarded are printed, not drawn."""
    sm = pd.read_csv(SESSION_CSV)
    mp = pd.read_csv(MOUSE_CSV)
    st = pd.read_csv(STATS_CSV).set_index('metric')
    mice = sorted(sm['mouse'].unique())
    cmap = C.mouse_colors(mice)

    fig = plt.figure(figsize=(8.4, 4.3))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.0, 0.85], hspace=0.34, wspace=0.42,
                  left=0.07, right=0.99, top=0.93, bottom=0.1)
    for j, k in enumerate(PLOT_METRICS):
        axt = fig.add_subplot(gs[0, j])
        sa, sb = _paired_panel(axt, mp, st, k, mice, cmap, sm=sm if sessions else None)
        axt.set_title(COL_TITLE[k], fontsize=9, pad=6)
        C.panel(axt, 'abcd'[j], offset=(-34, 2))
        axb = fig.add_subplot(gs[1, j])
        _curve_panel(axb, sm, k, mice, cmap, first=(j == 0), dots=sessions)
        C.panel(axb, 'efgh'[j], offset=(-34, 2))

    C.save(fig, 'sb4_learning_sessions' if sessions else 'sb4_learning')
    return None if sessions else report(sm, mp, st)


# ---- numbers -----------------------------------------------------------------------------
def report(sm, mp, st):
    nsess = sm.groupby('mouse')['session'].nunique()
    ph = mp.pivot(index='mouse', columns='phase', values='n_sessions')
    print('\n=== NUMBERS ===')
    print(f'sb4  Short BG, {sm["mouse"].nunique()} mice, {len(sm)} sessions '
          f'(per mouse {nsess.min()}-{nsess.max()}, median {nsess.median():.0f}); '
          f'early (first 5) / late (last third): {int(ph["early"].sum())} / {int(ph["late"].sum())} '
          f'sessions (late {ph["late"].min()}-{ph["late"].max()} per mouse)')
    print('  misses at the 60 s cap in wait metrics; reward rate in ul/s (= rewards/s x 5)')
    print('  per metric: median across mice of per-mouse phase means; exact paired Wilcoxon (n=14);'
          '\n  k = mice moving in the improving direction; Short log(session) LMM (RE intercept + '
          'slope)')
    hdr = (f'  {"metric":14s} {"early":>8s} {"late":>8s} {"W p":>9s} {"late>early":>10s} '
           f'{"improve":>8s} {"LMM slope":>10s} {"LMM p":>9s} {"fig1 p":>9s} {"expect":>7s} '
           f'{"phaseLMM p":>10s}')
    print(hdr)
    for k, ylab, _t, sign in METRICS:
        r = st.loc[k]
        print(f'  {k:14s} {_fmt(r.early_median, k):>8s} {_fmt(r.late_median, k):>8s} '
              f'{r.wilcoxon_p:9.2e} {int(r.n_late_gt_early):>6d}/14 '
              f'{int(r.n_improving):>5d}/14 {r.lmm_log_slope:+10.4f} {r.lmm_p:9.2e} '
              f'{r.get("lmm_p_fig1_cache", np.nan):9.2e} {str(EXPECTED_LMM_P[k]):>7s} '
              f'{r.phase_lmm_p:10.2e}')
    print('  phaseLMM = fig1 task2_stats.fit_phase on these phases (the stars of fig1 '
          'task2_early_vs_late_box)')
    print('  sensitivity, brief D3 early (first third) vs late third:')
    for k, *_ in METRICS:
        r = st.loc[k]
        print(f'    {k:14s} early3 {_fmt(r.early3_median, k):>7s} -> late {_fmt(r.late_median, k):>7s}'
              f'  Wilcoxon p = {r.wilcoxon_p_thirds:.2e}  improving {int(r.n_improving_thirds)}/14')
    print('  improving direction: reward rate up, miss rate down, CV down, BG down, median wait up '
          '(toward the 3.86 s optimum), fraction rewarded up')
    bg = st.loc['bg_violation']
    print(f'  BG violations, both tests: Wilcoxon early vs late p = {bg.wilcoxon_p:.2e} '
          f'({int(bg.n_improving)}/14 decrease); log(session) LMM p = {bg.lmm_p:.3f} '
          f'(slope {bg.lmm_log_slope:+.4f} restarts/trial per log-session); '
          f'phase LMM (first 5 vs late) p = {bg.phase_lmm_p:.2e}')
    rr = st.loc['reward_rate']
    print(f'  reward rate in rewards/min: early {rr.early_median / 5 * 60:.2f}, '
          f'late {rr.late_median / 5 * 60:.2f}')
    # front-loading of BG violations: fraction of the fitted early->late drop by session 10
    grid = np.array([0, 5, 10, 20, sm['session'].max()])
    fit = bg.lmm_intercept + bg.lmm_log_slope * np.log1p(grid)
    print('  BG LMM fit at session ' + ', '.join(f'{g}: {v:.3f}' for g, v in zip(grid, fit)))
    print('  per-mouse early -> late (mean over phase sessions):')
    for k, *_ in METRICS:
        w = mp.pivot(index='mouse', columns='phase', values=k)
        print(f'    {k:14s} ' + '  '.join(f'{m[2:]} {_fmt(w.loc[m, "early"], k)}>'
                                            f'{_fmt(w.loc[m, "late"], k)}' for m in w.index))
    dev = []
    for k, *_ in METRICS:
        e = EXPECTED_LMM_P[k]
        p = st.loc[k, 'lmm_p']
        if e == 'n.s.':
            if p < 0.05:
                dev.append(f'{k}: LMM p = {p:.3g}, expected n.s.')
        elif not (0.5 * e <= p <= 2 * e if e < 0.01 else abs(p - e) < 0.01):
            dev.append(f'{k}: LMM p = {p:.3g}, expected ~{e}')
    print('  checks vs brief (LMM p): ' + ('all as expected' if not dev else '; '.join(dev)))
    return st


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'run'
    run() if mode == 'run' else plot()
    plot(sessions=True)
