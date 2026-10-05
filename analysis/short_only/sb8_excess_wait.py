"""sb8 -- Reward shortens the next wait, once regression to the mean is removed.

Port of cheerios/short_mc/smc_fig1_behavior.py (MC-only version) to the Short behavior cohort.
The excess wait and the per-session contrasts are computed exactly as cheerios does
(bn_reward_wait_r2m._behaviour_table + add_excess, ported verbatim into so_common):

    drop missed trials; wait(n), prev_rewarded(n) = rewarded(n-1) on the non-missed sequence
    excess(n) = wait(n) - median{wait(k) : |k - (n-1)| <= 50}    (centered 100-trial, min 20)
    per session: contrast = mean(x | after reward) - mean(x | after omission), x in
                 {wait, delta_tw = wait(n) - wait(n-1), excess}; sessions need >= 5 trials per arm
    analytic R2M expectation for delta_tw: E[w] - E[w | trial n-1 was o]
    circular-shift null for excess: outcome sequence rolled by k >= 20 trials, 200 draws
    across sessions: mouse random intercept (REML) estimate + mouse-clustered wild bootstrap CI/p

The brief also names the regression form (SMC_TALKING_POINTS section 0):
    excess(n) = c0 + c * R(n-1) + c_t * n        per session, OLS
which is what pt5 quotes (-0.75 s on its set). Both are printed on every session set so the talk
can reconcile -0.50 (mean contrast, 26 sessions) with -0.75.

Checks: on the 26 recording sessions (read from the neural pickles, as cheerios does) the port
must reproduce cheerios' cached per-session table and its headline (raw -0.20, delta_tw -2.87,
excess -0.50). Asserted.

Panels
  a  example session (D4): every wait in trial order, colored by the previous outcome, with the
     moving median that defines the excess wait
  b  the confound: wait of trial n-1 by its own outcome, with p(t) overlaid
  c  behavior cohort, late third: raw / delta_tw / excess, each beside its null
  d  per-session excess contrast grouped by mouse: behavior cohort (late third) | recording
     sessions, each with the mouse-clustered estimate and CI

    python analysis/short_only/sb8_excess_wait.py [run|plot]
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import statsmodels.formula.api as smf

import so_common as C

COHORT_CSV = os.path.join(C.RESULTS_DIR, 'sb8_cohort_sessions.csv')
REC_CSV = os.path.join(C.RESULTS_DIR, 'sb8_rec_sessions.csv')
EXAMPLE_CSV = os.path.join(C.RESULTS_DIR, 'sb8_example.csv')
CONFOUND_CSV = os.path.join(C.RESULTS_DIR, 'sb8_confound.csv')
AR_CSV = os.path.join(C.RESULTS_DIR, 'sb8_ar_per_mouse.csv')
QUART_CSV = os.path.join(C.RESULTS_DIR, 'sb8_prev_wait_quartiles.csv')
KERNEL_CSV = os.path.join(C.RESULTS_DIR, 'sbS1_kernel_cohort.csv')      # sbS1_history_kernel.py
N_Q = 4

MIN_TRIALS_PER_ARM = 5          # cheerios
N_SHIFT, MIN_SHIFT = 200, 20    # cheerios smc_r2m_window_sweep
KEYS = ('wait', 'dtw', 'excess')
KLAB = {'wait': 'raw wait', 'dtw': 'Δw = w(n) − w(n−1)', 'excess': 'excess wait'}
# cheerios LOG_short_mc.md / smc_fig1_behavior EXPECT (estimate, lo, hi) on the 26 sessions
EXPECT = {'wait': (-0.20, -0.76, +0.36), 'dtw': (-2.87, -3.46, -2.30),
          'excess': (-0.50, -0.84, -0.16)}
CONF_BINS = np.arange(0, 10.25, 0.25)


# ---------------------------------------------------------------- per session -------------
def shift_null(exc, rew, rng):
    """Mean circular-shift null of the excess contrast (smc_r2m_window_sweep.run)."""
    nulls = []
    ok_e = np.isfinite(exc)
    for _ in range(N_SHIFT):
        k = rng.integers(MIN_SHIFT, len(rew) - MIN_SHIFT)
        ps = np.r_[np.nan, np.roll(rew, k)[:-1]]
        m1, m0 = ok_e & (ps == 1), ok_e & (ps == 0)
        if min(m1.sum(), m0.sum()) < 5:
            continue
        nulls.append(exc[m1].mean() - exc[m0].mean())
    return float(np.mean(nulls)) if nulls else np.nan


def reg_c(tt):
    """Per-session OLS excess ~ prev_rewarded + trial_num (the SMC section-0 c)."""
    d = tt.dropna(subset=['excess', 'prev_rewarded'])
    X = np.column_stack([np.ones(len(d)), d['prev_rewarded'].values, d['trial_num'].values])
    beta = np.linalg.lstsq(X, d['excess'].values, rcond=None)[0]
    return float(beta[1])


def session_row(tt, rng):
    """smc_fig1_behavior.build_sessions, one session, plus the shift null and regression c."""
    tt = tt.copy()
    tt['delta_tw'] = tt['wait'].astype(float).diff()
    d = tt.dropna(subset=['prev_rewarded'])
    if min((d.prev_rewarded == 1).sum(), (d.prev_rewarded == 0).sum()) < MIN_TRIALS_PER_ARM:
        return None
    dd = tt.dropna(subset=['prev_rewarded', 'delta_tw'])
    de = tt.dropna(subset=['prev_rewarded', 'excess'])
    rew, omit = d.prev_rewarded == 1, d.prev_rewarded == 0
    row = {
        'n_trials': len(d),
        'wait_omit': d.loc[omit, 'wait'].mean(), 'wait_rew': d.loc[rew, 'wait'].mean(),
        'dtw_omit': dd.loc[dd.prev_rewarded == 0, 'delta_tw'].mean(),
        'dtw_rew': dd.loc[dd.prev_rewarded == 1, 'delta_tw'].mean(),
        'excess_omit': de.loc[de.prev_rewarded == 0, 'excess'].mean(),
        'excess_rew': de.loc[de.prev_rewarded == 1, 'excess'].mean(),
        'dtw_null_omit': d['wait'].mean() - d.loc[d.rewarded == 0, 'wait'].mean(),
        'dtw_null_rew': d['wait'].mean() - d.loc[d.rewarded == 1, 'wait'].mean(),
        'null_delta': shift_null(tt['excess'].values.astype(float),
                                 tt['rewarded'].values.astype(int), rng),
        'c_reg': reg_c(tt),
        'mean_wait_rewarded': d.loc[d.rewarded == 1, 'wait'].mean(),
        'mean_wait_omitted': d.loc[d.rewarded == 0, 'wait'].mean(),
    }
    for k in ('wait', 'dtw', 'excess', 'dtw_null'):
        row[f'{k}_delta'] = row[f'{k}_rew'] - row[f'{k}_omit']
    return row


def rec_table(t):
    """The cheerios _behaviour_table input from the pickles' trial table."""
    return C.behaviour_table(t[['trial_id', 'missed', 'wait', 'rewarded']])


def build_rec():
    T = C.load_rec_trials()
    rows = []
    for i, (sid, t) in enumerate(T.groupby('session_id', sort=True)):
        r = session_row(rec_table(t), np.random.default_rng([C.RANDOM_SEED, i]))
        if r is None:
            continue
        rows.append({'session_id': sid, 'mouse': sid.split('_')[0], 'date': sid.split('_')[1],
                     **r})
    df = pd.DataFrame(rows)
    df['decoder'] = df.session_id.isin(C.decoder_session_ids())
    df.to_csv(REC_CSV, index=False)
    print(f'  -> {REC_CSV} ({len(df)} sessions)')
    return df


def build_cohort():
    t = C.load_short_trials(['mouse', 'group', 'dir', 'session', 'date', 'session_trial_num',
                             'block_num', 'time_waited', 'reward', 'miss_trial'])
    assert not t.duplicated(['dir', 'session_trial_num']).any(), 'duplicate trial ids'
    t = C.tag_thirds(t)
    rows = []
    for i, (d, g) in enumerate(t.groupby('dir', sort=True)):
        r = session_row(C.cohort_behaviour_table(g[['session_trial_num', 'miss_trial',
                                                    'time_waited', 'reward']]),
                        np.random.default_rng([C.RANDOM_SEED, 10_000 + i]))
        if r is None:
            continue
        rows.append({'dir': d, 'mouse': g.mouse.iloc[0], 'date': g.date.iloc[0],
                     'session': int(g.session.iloc[0]), 'phase': g.phase.iloc[0],
                     'n_blocks': g.block_num.nunique(), **r})
    df = pd.DataFrame(rows)
    df.to_csv(COHORT_CSV, index=False)
    print(f'  -> {COHORT_CSV} ({len(df)} sessions, {df.mouse.nunique()} mice; '
          f'{(df.n_blocks > 1).sum()} sessions with 2 blocks, treated as one sequence as cheerios does)')
    return t, df


def build_example(t):
    sdir, mouse = C.example_session()
    g = t[t.dir == sdir]
    tt = C.cohort_behaviour_table(g[['session_trial_num', 'miss_trial', 'time_waited', 'reward']])
    w = tt['wait'].astype(float)
    tt['moving_med'] = w.rolling(C.R2M_WINDOW, center=True, min_periods=C.R2M_MIN).median()
    chk = (w - tt['moving_med'].shift(1)) - tt['excess']
    assert np.nanmax(np.abs(chk.values)) < 1e-9, 'moving-median trace does not reproduce excess'
    ex = tt[['trial_id', 'trial_num', 'wait', 'rewarded', 'prev_rewarded', 'moving_med',
             'excess']].copy()
    ex.insert(0, 'dir', sdir)
    ex.to_csv(EXAMPLE_CSV, index=False)
    print(f'  -> {EXAMPLE_CSV}')
    return ex


def build_confound(t):
    """Per mouse (late third, misses excluded): density of waits for rewarded and omitted
    trials and the empirical P(reward | wait bin)."""
    late = t[(t.phase == 'late') & ~t.miss_trial]
    rows = []
    for m, g in late.groupby('mouse'):
        w, r = g.time_waited.values, (g.reward.values > 0)
        hr, _ = np.histogram(w[r], CONF_BINS)
        ho, _ = np.histogram(w[~r], CONF_BINS)
        hall = hr + ho
        n, width = len(w), np.diff(CONF_BINS)
        for i in range(len(CONF_BINS) - 1):
            rows.append({'mouse': m, 'lo': CONF_BINS[i], 'hi': CONF_BINS[i + 1],
                         'dens_rew': hr[i] / n / width[i], 'dens_omit': ho[i] / n / width[i],
                         'n_bin': hall[i],
                         'p_rew': hr[i] / hall[i] if hall[i] >= 10 else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(CONFOUND_CSV, index=False)
    print(f'  -> {CONFOUND_CSV}')
    return df


def build_quartiles(t):
    """Is the reward effect only a long-trial effect? Per mouse (late third, non-missed trials in
    order, previous = previous non-missed trial of the same session), split trials by the quartile
    of the PREVIOUS trial's wait (the mouse's own quartiles, pooled over its late sessions) and
    compare the next wait after reward vs after omission within each quartile."""
    late = t[t.phase == 'late']
    rows = []
    for m, dm in late.groupby('mouse'):
        tabs = []
        for d, g in dm.groupby('dir'):
            tt = C.cohort_behaviour_table(g[['session_trial_num', 'miss_trial', 'time_waited',
                                             'reward']])
            tt['prev_wait'] = tt['wait'].shift(1)
            tabs.append(tt.dropna(subset=['prev_wait', 'prev_rewarded']))
        tt = pd.concat(tabs, ignore_index=True)
        edges = np.quantile(tt['prev_wait'], np.linspace(0, 1, N_Q + 1))
        tt['q'] = np.clip(np.searchsorted(edges, tt['prev_wait'], side='right') - 1, 0, N_Q - 1)
        for q, gq in tt.groupby('q'):
            for o, go in gq.groupby('prev_rewarded'):
                rows.append({'mouse': m, 'q': int(q), 'prev_rewarded': int(o), 'n': len(go),
                             'wait': go['wait'].mean(), 'log_wait': np.log10(go['wait'].clip(lower=0.01)).mean(),
                             'excess': go['excess'].mean(), 'prev_wait': go['prev_wait'].mean(),
                             'q_lo': edges[q], 'q_hi': edges[q + 1]})
    df = pd.DataFrame(rows)
    df.to_csv(QUART_CSV, index=False)
    print(f'  -> {QUART_CSV}')
    return df


def build_ar(t):
    """Convergent check: per mouse, all consecutive non-missed pairs (same session and block,
    adjacent session_trial_num), late third: w(n) = a + b w(n-1) + c_AR R(n-1)."""
    late = t[t.phase == 'late'].sort_values(['dir', 'session_trial_num'])
    g = late.groupby(['dir', 'block_num'], sort=False)
    late = late.assign(prev_w=g.time_waited.shift(1), prev_r=(g.reward.shift(1) > 0).astype(float),
                       prev_miss=g.miss_trial.shift(1), prev_tn=g.session_trial_num.shift(1))
    pairs = late[(late.session_trial_num - late.prev_tn == 1) & ~late.miss_trial
                 & (late.prev_miss == False)]  # noqa: E712
    rows = []
    for m, d in pairs.groupby('mouse'):
        fit = smf.ols('time_waited ~ prev_w + prev_r', data=d).fit()
        rows.append({'mouse': m, 'n_pairs': len(d), 'b': fit.params['prev_w'],
                     'c_ar': fit.params['prev_r'], 'p': fit.pvalues['prev_r']})
    df = pd.DataFrame(rows)
    df.to_csv(AR_CSV, index=False)
    print(f'  -> {AR_CSV} ({len(pairs):,} pairs)')
    return df


def run():
    build_rec()
    t, _ = build_cohort()
    build_example(t)
    build_confound(t)
    build_ar(t)
    build_quartiles(t)


# ---------------------------------------------------------------- statistics --------------
def check_rec(rec):
    """Assert the port reproduces cheerios' per-session cache and headline on the 26."""
    ref = pd.read_csv(C.REC_SESSION_CSV)
    ref = ref[ref.has_mc].set_index('session_id')
    assert set(ref.index) == set(rec.session_id), 'recording session sets differ'
    r = rec.set_index('session_id').loc[ref.index]
    for k in ('n_trials', 'wait_delta', 'dtw_delta', 'excess_delta', 'dtw_null_delta'):
        err = np.abs(r[k].values - ref[k].values).max()
        assert err < 1e-6, f'{k}: max |port - cheerios| = {err:.2e}'
    print(f'  port reproduces cheerios fig1_session_behaviour.csv on all {len(ref)} sessions '
          f'(n_trials, wait/dtw/excess/dtw_null deltas: max |diff| < 1e-6)')
    sw = pd.read_csv(os.path.join(C.SMC_OUT, 'r2m_window_sweep.csv'))
    sw = sw[sw.baseline == 'median_100'].set_index('session_id').loc[ref.index]
    print(f'  shift-null mean vs cheerios sweep (different random shifts): '
          f'mean {r.null_delta.mean():+.3f} vs {sw.null_delta.mean():+.3f}, '
          f'max |diff| {np.abs(r.null_delta.values - sw.null_delta.values).max():.3f}')
    recs = {}
    for k in KEYS + ('dtw_null',):
        recs[k] = C.headline(rec, f'{k}_delta', label=k)
    for k, (e, lo, hi) in EXPECT.items():
        q = recs[k]
        assert (abs(q['estimate'] - e) < 0.006 and abs(q['ci_lo'] - lo) < 0.006
                and abs(q['ci_hi'] - hi) < 0.006), f'{k}: {C.fmt_headline(q)} vs {e} [{lo}, {hi}]'
    print('  headline reproduces cheerios (raw -0.20, dtw -2.87, excess -0.50): OK')
    return recs


def headlines(df, label):
    out = {k: C.headline(df, f'{k}_delta', label=f'{label} {k}') for k in KEYS + ('dtw_null',)}
    out['null'] = C.headline(df, 'null_delta', label=f'{label} shift null')
    out['c_reg'] = C.headline(df, 'c_reg', label=f'{label} c_reg')
    out['resid'] = C.headline(df.assign(_r=df.excess_delta - df.null_delta), '_r',
                              label=f'{label} excess - null')
    return out


def print_set(name, df, h):
    nm = df.mouse.nunique()
    pm = df.groupby('mouse')[['wait_delta', 'dtw_delta', 'excess_delta', 'c_reg']].mean()
    print(f'\n  --- {name}: {len(df)} sessions / {nm} mice ---')
    for k in KEYS:
        print(f'    {KLAB[k]:<20} {C.fmt_headline(h[k])}   sessions<0 {int((df[f"{k}_delta"] < 0).sum())}/{len(df)}'
              f'   mice<0 {int((pm[f"{k}_delta"] < 0).sum())}/{nm}')
    print(f'    {"dtw R2M expectation":<20} {C.fmt_headline(h["dtw_null"])}  '
          f'(R2M share of dtw: LMM {h["dtw_null"]["estimate"] / h["dtw"]["estimate"]:.0%}; '
          f'ratio of session medians {df.dtw_null_delta.median() / df.dtw_delta.median():.0%})')
    print(f'    {"excess shift null":<20} {C.fmt_headline(h["null"])}')
    print(f'    {"excess - null":<20} {C.fmt_headline(h["resid"])}')
    print(f'    {"c (regression, +n)":<20} {C.fmt_headline(h["c_reg"])}   sessions<0 '
          f'{int((df.c_reg < 0).sum())}/{len(df)}   mice<0 {int((pm.c_reg < 0).sum())}/{nm}')
    s, p, n = C.one_sample_wilcoxon(pm.excess_delta)
    print(f'    per-mouse mean excess contrast: median {pm.excess_delta.median():+.3f} s, '
          f'exact Wilcoxon vs 0 p = {p:.2g} (n = {n} mice)')


# ---------------------------------------------------------------- figure ------------------
def hsum(ax, y, rec, h=0.28, color=None):
    color = color or C.GRAND
    ax.plot([rec['ci_lo'], rec['ci_hi']], [y, y], color=color, lw=1.4, zorder=5,
            solid_capstyle='round')
    ax.plot([rec['estimate']] * 2, [y - h, y + h], color=color, lw=2.6, zorder=6,
            solid_capstyle='round')


def ptxt(rec):
    return (f"p < {rec['p_floor']:.1e}" if rec['p_wild'] <= rec['p_floor']
            else f"p = {rec['p_wild']:.3f}" if rec['p_wild'] >= 0.001 else f"p = {rec['p_wild']:.1e}")


def draw(ex, conf, late, rec, h_late, h_rec, sdir):
    cmap = C.mouse_colors()
    fig = plt.figure(figsize=(10.0, 7.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.3], hspace=0.50,
                          left=0.07, right=0.90, top=0.95, bottom=0.08)
    top = gs[0].subgridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.32)
    bot = gs[1].subgridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.28)
    axA, axB = fig.add_subplot(top[0]), fig.add_subplot(top[1])
    axC = fig.add_subplot(bot[0])
    dgs = bot[1].subgridspec(1, 2, width_ratios=[14 + 1.5, 9 + 1.5], wspace=0.08)
    axD1 = fig.add_subplot(dgs[0])
    axD2 = fig.add_subplot(dgs[1], sharey=axD1)

    # ---- a: example session
    t, w, prev = ex.trial_num.values, ex.wait.values.astype(float), ex.prev_rewarded.values
    ymax = float(np.quantile(w, 0.95))
    n_clip = int((w > ymax).sum())
    m0 = np.isnan(prev)
    axA.plot(t[m0], np.minimum(w[m0], ymax), 'o', ms=2.2, mfc='0.8', mec='none')
    for c in (0, 1):
        m = (prev == c) & (w <= ymax)
        axA.plot(t[m], w[m], 'o', ms=2.2, mfc=C.OUTCOME[c], mec='none', alpha=0.75)
        m = (prev == c) & (w > ymax)
        axA.plot(t[m], np.full(m.sum(), ymax), '^', ms=3.2, mfc=C.OUTCOME[c], mec='none',
                 alpha=0.9, clip_on=False)
    axA.plot(t, ex.moving_med.values, color=C.GRAND, lw=1.8)
    axA.set_xlim(0, len(t))
    axA.set_ylim(0, ymax * 1.03)
    axA.set_xlabel('trial (non-missed, in order)')
    axA.set_ylabel('wait (s)')
    # direct labels instead of a legend
    lab_kw = dict(transform=axA.transAxes, ha='right', va='top', fontsize=7)
    axA.text(0.995, 0.93, C.OUTCOME_LAB[1], color=C.OUTCOME[1], **lab_kw)
    axA.text(0.995, 0.86, C.OUTCOME_LAB[0], color=C.OUTCOME[0], **lab_kw)
    mm_end = ex.moving_med.dropna().values[-1]
    axA.annotate('moving median', xy=(len(t) * 0.97, mm_end), xytext=(len(t) * 0.80, ymax * 0.62),
                 fontsize=7, color=C.GRAND, ha='center',
                 arrowprops=dict(arrowstyle='-', color=C.GRAND, lw=0.7))
    axA.text(1.0, 1.0, f'▲ > {ymax:.1f} s (95th pct, n = {n_clip})', transform=axA.transAxes,
             ha='right', va='bottom', fontsize=6, color='0.4')
    mouse, day = sdir.split('_')[-1], sdir[5:10]
    C.panel(axA, 'a')
    C.header(axA, f'{mouse} {day} · {len(t)} trials · {ex.rewarded.mean():.0%} rewarded · '
                  r'excess$(n)$ = wait$(n)$ − median$\{$wait$(k)$ : $|k-(n-1)| \leq 50\}$',
             y=1.06)

    # ---- b: the confound
    mids = (CONF_BINS[:-1] + CONF_BINS[1:]) / 2
    piv = {k: conf.pivot(index='mouse', columns='lo', values=k) for k in
           ('dens_rew', 'dens_omit', 'p_rew')}
    dr, do = piv['dens_rew'].mean().values, piv['dens_omit'].mean().values
    axB.fill_between(mids, 0, do, step='mid', color=C.OUTCOME[0], alpha=0.35, lw=0)
    axB.fill_between(mids, 0, dr, step='mid', color=C.OUTCOME[1], alpha=0.35, lw=0)
    axB.step(mids, do, where='mid', color=C.OUTCOME[0], lw=1.0, label='trial n−1 omitted')
    axB.step(mids, dr, where='mid', color=C.OUTCOME[1], lw=1.0, label='trial n−1 rewarded')
    mw_r = late.groupby('mouse').mean_wait_rewarded.mean()
    mw_o = late.groupby('mouse').mean_wait_omitted.mean()
    ytop = max(dr.max(), do.max()) * 1.12
    for c, v in ((0, mw_o.median()), (1, mw_r.median())):
        axB.plot([v, v], [0, ytop], color=C.OUTCOME[c], lw=1.0, ls='--')
    axB.set_xlim(0, 10)
    axB.set_ylim(0, ytop)
    axB.set_xlabel('wait on trial n−1 (s)')
    axB.set_ylabel('trials / s (fraction of all)')
    axB.xaxis.set_major_locator(MultipleLocator(2))
    ax2 = axB.twinx()
    tt = np.linspace(0, 10, 400)
    ax2.plot(tt, C.reward_prob(tt), color=C.GRAND, lw=1.4)
    pr = piv['p_rew']
    ax2.plot(mids, pr.mean().values, 'o', ms=2.2, mfc='white', mec=C.GRAND, mew=0.7)
    ax2.set_ylim(0, 1.0)
    ax2.set_ylabel('P(reward)')
    ax2.spines['right'].set_visible(True)
    ax2.text(9.9, float(C.reward_prob(9.9)) - 0.05, 'p(t): line\nobserved: dots', ha='right',
             va='top', fontsize=6.5, color=C.GRAND, linespacing=1.0)
    axB.text(1.6, ytop * 0.80, 'trial n−1\nomitted', color=C.OUTCOME[0], fontsize=7,
             ha='left', va='center', linespacing=1.0)
    axB.text(5.2, ytop * 0.20, 'trial n−1 rewarded', color=C.OUTCOME[1], fontsize=7,
             ha='left', va='bottom')
    for c, v in ((0, mw_o.median()), (1, mw_r.median())):
        axB.text(v, ytop, f'{v:.2f} s', color=C.OUTCOME[c], fontsize=6.5, ha='center',
                 va='bottom')
    s, p, n = C.paired_wilcoxon(mw_r, mw_o)
    C.panel(axB, 'b')
    C.header(axB, y=1.06, text=f'14 mice, late third, misses excluded\ndashed = median of mouse mean waits '
                  f'({int((mw_r > mw_o).sum())}/14 mice)', size=6.4)

    # ---- c: three contrasts, each beside its null (behavior cohort, late third)
    pm = late.groupby('mouse')[['wait_delta', 'dtw_delta', 'excess_delta', 'dtw_null_delta',
                                'null_delta']].mean()
    nullkey = {'wait': None, 'dtw': 'dtw_null', 'excess': 'null'}
    nullcol = {'wait': None, 'dtw': 'dtw_null_delta', 'excess': 'null_delta'}
    rng = np.random.default_rng(C.RANDOM_SEED)
    axC.axvline(0, color=C.NLIGHT, lw=0.8, zorder=0)
    for y, k in enumerate(KEYS):
        jit = rng.uniform(-0.12, 0.12, len(pm))
        for (m, r), j in zip(pm.iterrows(), jit):
            if nullcol[k]:
                axC.plot([r[nullcol[k]], r[f'{k}_delta']], [y + 0.16 + j * 0.5] * 2,
                         color=cmap[m], lw=0.6, alpha=0.6, zorder=1)
                axC.plot(r[nullcol[k]], y + 0.16 + j * 0.5, 'o', ms=2.6, mfc='white',
                         mec=C.NULLC, mew=0.6, zorder=2)
            axC.plot(r[f'{k}_delta'], y + 0.16 + j * 0.5, 'o', ms=3.4, mfc=cmap[m],
                     mec='white', mew=0.4, zorder=3)
        if nullkey[k]:
            q = h_late[nullkey[k]]
            axC.plot(q['estimate'], y - 0.2, 'o', ms=5, mfc='white', mec=C.GRAND, mew=1.1,
                     zorder=6)
        hsum(axC, y - 0.2, h_late[k], h=0.13)
        q = h_late[k]
        axC.text(1.02, y, f"{q['estimate']:+.2f} s\n[{q['ci_lo']:+.2f}, {q['ci_hi']:+.2f}]"
                                f"\n{ptxt(q)}", transform=axC.get_yaxis_transform(), ha='left',
                 va='center', fontsize=6.2, color=C.GRAND, linespacing=1.1)
    axC.set_yticks(range(3))
    axC.set_yticklabels([KLAB[k] for k in KEYS])
    axC.set_ylim(2.6, -0.6)
    axC.set_xlabel('after reward − after omission (s)')
    axC.xaxis.set_major_locator(MultipleLocator(1))
    n_s = len(late)
    C.panel(axC, 'c', offset=(-100, 26))
    C.header(axC, f'14 mice / {n_s} sessions, late third, misses excluded\n'
                  f'dots = mouse means · black = estimate ± 95% CI · open = null '
                  f'(Δw: R2M expectation; excess: circular shift)', size=6.2)

    # ---- d: per-session excess contrast grouped by mouse
    def strip(ax, df, h, title, x_order):
        ax.axhline(0, color=C.NLIGHT, lw=0.8, zorder=0)
        ax.axhspan(h['null']['ci_lo'], h['null']['ci_hi'], color=C.BAND, lw=0, zorder=0)
        r2 = np.random.default_rng(C.RANDOM_SEED)
        for i, m in enumerate(x_order):
            v = df.loc[df.mouse == m, 'excess_delta'].values
            ax.plot(i + r2.uniform(-0.22, 0.22, len(v)), v, 'o', ms=2.4, mfc=cmap[m],
                    mec='white', mew=0.3, alpha=0.9, zorder=2)
            ax.plot([i - 0.3, i + 0.3], [np.mean(v)] * 2, color=cmap[m], lw=2.0, zorder=3)
        xs = len(x_order) + 0.6
        ax.plot([xs - 0.3, xs + 0.3], [h['excess']['estimate']] * 2, color=C.GRAND, lw=2.6,
                zorder=5, solid_capstyle='round')
        ax.plot([xs, xs], [h['excess']['ci_lo'], h['excess']['ci_hi']], color=C.GRAND, lw=1.4,
                zorder=5)
        ax.set_xticks(list(range(len(x_order))) + [xs])
        ax.set_xticklabels(list(x_order) + ['all'], rotation=90, fontsize=6.3)
        ax.set_xlim(-0.7, xs + 0.7)
        e = h['excess']
        ax.text(0.5, 1.01, f"{title}\n{e['estimate']:+.2f} [{e['ci_lo']:+.2f}, {e['ci_hi']:+.2f}] s, "
                           f"{ptxt(e)}\nICC {e['icc']:.2f} · n$_{{eff}}$ {e['n_eff']:.0f} · "
                           f"{int((df.excess_delta < 0).sum())}/{len(df)} sessions < 0",
                transform=ax.transAxes, ha='center', va='bottom', fontsize=6.2, color='0.3')

    order_late = late.groupby('mouse').excess_delta.mean().sort_values().index
    strip(axD1, late, h_late, f'behavior cohort, late third\n14 mice / {len(late)} sessions',
          order_late)
    order_rec = [m for m in C.CANON if m in set(rec.mouse)]
    strip(axD2, rec, h_rec, f'recording sessions\n{C.N_REC_LABEL}', order_rec)
    lo = min(late.excess_delta.min(), rec.excess_delta.min())
    hi = max(late.excess_delta.max(), rec.excess_delta.max())
    axD1.set_ylim(lo - 0.3, hi + 0.3)
    axD1.set_ylabel('excess wait: after reward − after omission (s)')
    axD2.tick_params(labelleft=False)
    axD1.yaxis.set_major_locator(MultipleLocator(1))
    C.panel(axD1, 'd', offset=(-40, 44))
    fig.text(0.905, 0.10, 'dots = sessions\nbars = mouse mean\nblack = mouse-clustered\n'
                          'estimate ± 95% CI\ngray band = shift-null CI', fontsize=6.2,
             color='0.3', va='bottom')
    C.save(fig, 'sb8_excess_wait')


def holm(pvals):
    pv = np.asarray(pvals, float)
    adj, run_ = np.empty_like(pv), 0.0
    for rank, i in enumerate(np.argsort(pv)):
        run_ = max(run_, min(1.0, (len(pv) - rank) * pv[i]))
        adj[i] = run_
    return adj


def draw_v2(conf, late, kern, quart):
    """2026-09-30 layout (Rebekah): a the confound, b next wait by previous-wait quartile, c after
    omission vs after reward for raw wait / delta w / excess (per mouse, paired), d next wait by
    quartile of the previous wait. Stats: per mouse, exact paired Wilcoxon, Holm within panel."""
    cmap = C.mouse_colors()
    fig = plt.figure(figsize=(10.0, 6.1))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.05], hspace=0.38,
                          left=0.07, right=0.99, top=0.96, bottom=0.08)
    top = gs[0].subgridspec(1, 2, width_ratios=[1.25, 1], wspace=0.3)
    bot = gs[1].subgridspec(1, 4, width_ratios=[0.62, 0.62, 0.62, 1.35], wspace=0.62)
    # reading order (2026-09-30): a the confound, b next wait by previous-wait quartile (raw s),
    # c raw / delta / excess (defines excess), d the reward-history kernel (on excess)
    axB, axD = fig.add_subplot(top[0]), fig.add_subplot(top[1])
    axC = [fig.add_subplot(bot[i]) for i in range(3)]
    axA = fig.add_subplot(bot[3])

    # ---- a: reward-history kernel (per mouse lines, black median, Holm-corrected stars)
    pm = kern.groupby('mouse')[[f'c{k}' for k in range(1, 6)]].mean()
    lags = np.arange(1, 6)
    axA.axhline(0, color=C.NLIGHT, lw=0.8, zorder=0)
    for m, r in pm.iterrows():
        axA.plot(lags, r.values, '-o', color=cmap[m], lw=0.8, ms=2.6, mec='white', mew=0.3,
                 alpha=0.8, zorder=2)
    med = pm.median()
    axA.plot(lags, med.values, '-o', color=C.GRAND, lw=2.0, ms=5, zorder=5)
    pk = holm([C.one_sample_wilcoxon(pm[f'c{k}'])[1] for k in lags])
    ytop = float(pm.to_numpy().max())
    for k, pa in zip(lags, pk):
        axA.text(k, ytop + 0.08, C.stars(pa), ha='center', va='bottom', fontsize=7.5,
                 color=C.GRAND)
    axA.set_ylim(top=ytop + 0.3)
    axA.set_xticks(lags)
    axA.set_xticklabels([f'n−{k}' for k in lags])
    axA.set_xlabel('reward on trial')
    axA.set_ylabel('effect on excess wait (s)')
    C.panel(axA, 'd', offset=(-34, 14))
    print('  [sb8 d] kernel, per-mouse median by lag: ' + ', '.join(
        f'n-{k} {med.iloc[k - 1]:+.3f} s (Holm p {pk[k - 1]:.2g})' for k in lags))

    # ---- b: the confound (waits of trial n-1 by its own outcome, p(t) on the right axis)
    mids = (CONF_BINS[:-1] + CONF_BINS[1:]) / 2
    piv = {k: conf.pivot(index='mouse', columns='lo', values=k) for k in
           ('dens_rew', 'dens_omit', 'p_rew')}
    dr, do = piv['dens_rew'].mean().values, piv['dens_omit'].mean().values
    axB.fill_between(mids, 0, do, step='mid', color=C.OUTCOME[0], alpha=0.35, lw=0)
    axB.fill_between(mids, 0, dr, step='mid', color=C.OUTCOME[1], alpha=0.35, lw=0)
    axB.step(mids, do, where='mid', color=C.OUTCOME[0], lw=1.0)
    axB.step(mids, dr, where='mid', color=C.OUTCOME[1], lw=1.0)
    mw_r = late.groupby('mouse').mean_wait_rewarded.mean()
    mw_o = late.groupby('mouse').mean_wait_omitted.mean()
    ytopb = max(dr.max(), do.max()) * 1.12
    for c, v in ((0, mw_o.median()), (1, mw_r.median())):
        axB.plot([v, v], [0, ytopb], color=C.OUTCOME[c], lw=1.0, ls='--')
        axB.text(v, ytopb, f'{v:.2f} s', color=C.OUTCOME[c], fontsize=6.5, ha='center',
                 va='bottom')
    axB.set_xlim(0, 10)
    axB.set_ylim(0, ytopb)
    axB.set_xlabel('wait on trial n−1 (s)')
    axB.set_ylabel('fraction of trials / s')
    axB.xaxis.set_major_locator(MultipleLocator(2))
    axB.text(1.6, ytopb * 0.80, 'omitted', color=C.OUTCOME[0], fontsize=7, ha='left', va='center')
    axB.text(5.2, ytopb * 0.20, 'rewarded', color=C.OUTCOME[1], fontsize=7, ha='left',
             va='bottom')
    ax2 = axB.twinx()
    tt = np.linspace(0, 10, 400)
    ax2.plot(tt, C.reward_prob(tt), color=C.GRAND, lw=1.4)
    ax2.plot(mids, piv['p_rew'].mean().values, 'o', ms=2.2, mfc='white', mec=C.GRAND, mew=0.7)
    ax2.set_ylim(0, 1.0)
    ax2.set_ylabel('P(reward)')
    ax2.spines['right'].set_visible(True)
    ax2.text(9.9, float(C.reward_prob(9.9)) - 0.05, 'p(t)', ha='right', va='top', fontsize=7,
             color=C.GRAND)
    C.panel(axB, 'a', offset=(-34, 2))

    # ---- c: after omission vs after reward, per mouse, for raw wait / delta w / excess
    pmc = late.groupby('mouse')[['wait_omit', 'wait_rew', 'dtw_omit', 'dtw_rew', 'excess_omit',
                                 'excess_rew', 'dtw_null_omit', 'dtw_null_rew']].mean()
    mice = list(pmc.index)
    titles = {'wait': 'raw wait', 'dtw': 'Δ wait', 'excess': 'excess wait'}
    for ax, k in zip(axC, KEYS):
        a, b = pmc[f'{k}_omit'].values, pmc[f'{k}_rew'].values
        if k != 'wait':
            ax.axhline(0, color=C.NLIGHT, lw=0.8, zorder=0)
        na, nb = pmc['dtw_null_omit'].median(), pmc['dtw_null_rew'].median()   # printed only
        C.paired_lines(ax, a, b, mice, cmap, ms=3.2, lw=0.7)
        _, p, n = C.paired_wilcoxon(a, b)
        lo_, hi_ = min(a.min(), b.min()), max(a.max(), b.max())
        span = hi_ - lo_
        ax.set_ylim(lo_ - 0.08 * span, hi_ + 0.3 * span)
        C.sig_bracket(ax, 0, 1, hi_ + 0.1 * span, C.stars(p), fs=8)
        ax.set_xlim(-0.35, 1.35)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['after\nomission', 'after\nreward'])
        for lab, c in zip(ax.get_xticklabels(), (C.OUTCOME[0], C.OUTCOME[1])):
            lab.set_color(c)
        ax.set_title(titles[k], fontsize=8.5, pad=4)
        ax.set_ylabel('s' if k == 'wait' else None)
        print(f'  [sb8 c] {titles[k]}: after omission {np.median(a):+.3f} s, after reward '
              f'{np.median(b):+.3f} s (medians of 14 mice); reward < omission in '
              f'{int((b < a).sum())}/14, exact paired Wilcoxon p = {p:.2g}'
              + (f'; R2M expectation {na:+.3f} / {nb:+.3f} s' if k == 'dtw' else ''))
    C.panel(axC[0], 'c', offset=(-34, 14))

    # ---- d: next wait after omission vs after reward, by quartile of the previous wait
    qs = np.arange(N_Q)
    arm = {o: quart[quart.prev_rewarded == o].pivot(index='mouse', columns='q', values='wait')
           for o in (0, 1)}
    pq = []
    for q in qs:
        pq.append(C.paired_wilcoxon(arm[0][q], arm[1][q])[1])
    pq = holm(pq)
    for o in (0, 1):
        mu = arm[o].mean()
        se = arm[o].std(ddof=1) / np.sqrt(arm[o].notna().sum())
        axD.fill_between(qs, mu - se, mu + se, color=C.OUTCOME[o], alpha=0.2, lw=0)
        axD.plot(qs, mu, '-o', color=C.OUTCOME[o], lw=1.6, ms=4)
    top_d = float(max(arm[0].mean().max(), arm[1].mean().max()))
    for q, pa in zip(qs, pq):
        axD.text(q, top_d * 1.08, C.stars(pa), ha='center', va='bottom', fontsize=7.5,
                 color=C.GRAND)
    edges = quart.groupby('q')[['q_lo', 'q_hi']].median()
    axD.set_xticks(qs)
    axD.set_xticklabels([f'Q{q + 1}\n{edges.loc[q, "q_lo"]:.1f}–{edges.loc[q, "q_hi"]:.1f} s'
                         if q < N_Q - 1 else f'Q{q + 1}\n> {edges.loc[q, "q_lo"]:.1f} s'
                         for q in qs], fontsize=7)
    axD.set_xlim(-0.4, N_Q - 0.6)
    axD.set_ylim(0, top_d * 1.25)
    axD.set_xlabel('wait on trial n−1 (quartile)')
    axD.set_ylabel('wait on trial n (s)')
    axD.text(0.98, 0.17, C.OUTCOME_LAB[0], transform=axD.transAxes, color=C.OUTCOME[0],
             fontsize=7, ha='right', va='bottom')
    axD.text(0.98, 0.09, C.OUTCOME_LAB[1], transform=axD.transAxes, color=C.OUTCOME[1],
             fontsize=7, ha='right', va='bottom')
    C.panel(axD, 'b', offset=(-34, 2))
    pw = {o: quart[quart.prev_rewarded == o].pivot(index='mouse', columns='q', values='prev_wait')
          for o in (0, 1)}
    for q in qs:
        d_ = arm[1][q] - arm[0][q]
        print(f'  [sb8 b] Q{q + 1} (prev wait {edges.loc[q, "q_lo"]:.2f}-{edges.loc[q, "q_hi"]:.2f} s, '
              f'median edges): next wait after omission {arm[0][q].mean():.3f} s, after reward '
              f'{arm[1][q].mean():.3f} s (means of 14 mice); reward shorter in '
              f'{int((d_ < 0).sum())}/{int(d_.notna().sum())} mice, Holm p = {pq[q]:.2g}; '
              f'prev wait within quartile: omitted {pw[0][q].mean():.3f} vs rewarded '
              f'{pw[1][q].mean():.3f} s; n rewarded trials per mouse '
              f'{int(quart[(quart.q == q) & (quart.prev_rewarded == 1)].n.min())}-'
              f'{int(quart[(quart.q == q) & (quart.prev_rewarded == 1)].n.max())}')
    C.save(fig, 'sb8_excess_wait')


# ---------------------------------------------------------------- main --------------------
def plot():
    rec = pd.read_csv(REC_CSV)
    coh = pd.read_csv(COHORT_CSV)
    ex = pd.read_csv(EXAMPLE_CSV)
    conf = pd.read_csv(CONFOUND_CSV)
    ar = pd.read_csv(AR_CSV)
    sdir = ex.dir.iloc[0]

    print('\n=== check: the port on the 26 recording sessions ===')
    h_rec = check_rec(rec)
    h_rec.update(headlines(rec, 'rec26'))
    late = coh[coh.phase == 'late'].copy()
    h_late = headlines(late, 'late')
    h_all = headlines(coh, 'all')
    h_early = headlines(coh[coh.phase == 'early'], 'early')
    dec = rec[rec.decoder]
    h_dec = headlines(dec, 'dec16')

    # the 11 recording days that are also in trials_cleaned: same numbers from both sources?
    ov = coh.assign(key=coh.mouse + '_' + coh.date).merge(
        rec.assign(key=rec.mouse + '_' + rec.date), on='key', suffixes=('_coh', '_rec'))
    print(f'\n  overlap days in both sources: {len(ov)}; excess contrast max |cohort - pickle| = '
          f'{np.abs(ov.excess_delta_coh - ov.excess_delta_rec).max():.4f} s; n_trials '
          f'cohort {ov.n_trials_coh.sum()} vs pickle {ov.n_trials_rec.sum()}')

    if not os.path.exists(KERNEL_CSV):
        raise FileNotFoundError(f'{KERNEL_CSV}: run sbS1_history_kernel.py run first')
    kern = pd.read_csv(KERNEL_CSV)
    if os.path.exists(QUART_CSV):
        quart = pd.read_csv(QUART_CSV)
    else:
        t = C.tag_thirds(C.load_short_trials(['mouse', 'group', 'dir', 'session', 'date',
                                              'session_trial_num', 'block_num', 'time_waited',
                                              'reward', 'miss_trial']))
        quart = build_quartiles(t)
    draw_v2(conf, late, kern, quart)

    print('\n=== NUMBERS ===')
    print(f'example session (D4 fallback; RZ050 11-20 not in trials_cleaned): {sdir}, '
          f'{len(ex)} non-missed trials, {ex.rewarded.mean():.1%} rewarded, median wait '
          f'{ex.wait.median():.2f} s, 95th pct {ex.wait.quantile(0.95):.2f} s')
    mw_r = late.groupby('mouse').mean_wait_rewarded.mean()
    mw_o = late.groupby('mouse').mean_wait_omitted.mean()
    s, p, n = C.paired_wilcoxon(mw_r, mw_o)
    print(f'confound (late third, misses excluded): mean wait of rewarded trials, median of 14 mouse '
          f'means {mw_r.median():.2f} s vs omitted {mw_o.median():.2f} s; rewarded > omitted in '
          f'{int((mw_r > mw_o).sum())}/14 mice, exact paired Wilcoxon p = {p:.2g}')
    print_set('RECORDING, 26 per-unit sessions (pickles)', rec, h_rec)
    print_set('RECORDING, 16 decoder sessions (pickles)', dec, h_dec)
    print_set('BEHAVIOR COHORT, late third', late, h_late)
    print_set('BEHAVIOR COHORT, early third', coh[coh.phase == 'early'], h_early)
    print_set('BEHAVIOR COHORT, all sessions', coh, h_all)
    print('\n  reconcile -0.50 vs pt5 -0.75: pt5 fits c by OLS with trial number on its own session '
          'set; the mean contrast and c_reg above are the two definitions on each set.')
    c_ar = -ar.c_ar   # flip: coefficient on omission -> reward
    s, p, n = C.one_sample_wilcoxon(ar.c_ar)
    print(f'\nAR-controlled (late third, all consecutive non-missed pairs, same session and block; '
          f'{ar.n_pairs.sum():,} pairs): w(n) = a + b w(n-1) + c_AR R(n-1)')
    print(f'  c_AR (reward -> ) median {ar.c_ar.median() * 1000:+.0f} ms, mean {ar.c_ar.mean() * 1000:+.0f} ms; '
          f'{int((ar.c_ar < 0).sum())}/14 mice < 0; exact Wilcoxon vs 0 p = {p:.2g}; '
          f'sign-flipped (omission -> longer) mean {c_ar.mean() * 1000:+.0f} ms '
          f'(behavior_summary_v2: +665 ms, 12/14); median b {ar.b.median():.3f}')
    for _, r in ar.iterrows():
        print(f'    {r.mouse}: c_AR {r.c_ar * 1000:+6.0f} ms (p = {r.p:.2g}, b = {r.b:.3f}, '
              f'{r.n_pairs} pairs)')


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'plot'
    if mode == 'run':
        run()
    plot()
