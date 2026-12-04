"""bt6 -- The wait is broad and jumps from trial to trial, in both cohorts (sb6, Short + Long).

    python analysis/behavior_talk/bt6_wait_variability.py [run|plot]

Panels (sb6's layout, both groups; late sessions = each mouse's last third)
  a  wait distribution, log axis: per-mouse densities (thin, group tint) and their average (heavy,
     group color; each mouse weighs equally). Gaussian KDE on log10(max(wait, 0.01 s)), one fixed
     bandwidth (0.05 log10 units) for every mouse. Triangles = group mean wait (mean of the
     per-mouse means, completed trials), the same numbers as fig1 group_wait_difference
     (2.30 / 3.71 s).
  b  one example late session per group, every trial's wait against trial number, with the
     running median (centered 100-trial moving median, min 20). Color = previous outcome (blue
     after reward, red after omission); open ring = the trial had >= 1 background restart. Waits
     above the 97th percentile of that session sit on the top edge as triangles.
     Short = RZ070 2025-01-29 (the sb3 example-session slide; one run). Long = RZ081 2026-03-06,
     chosen 2026-11-17 among Long late sessions that are a single run (not stitched), 350-650
     trials, and whose running median rises once (Spearman with trial number >= 0.85, no drop
     > 25 % of its range, end/start >= 1.4): the one whose median wait (1.94 s) is closest to
     the Long median of mouse medians (1.84 s). sb6's rule (median mouse, session closest to its
     median) had picked RZ053 2024-09-06, a stitched session.
  c  autocorrelation of log10 wait, lags 1-20 trials: per run, log wait centered on the run mean,
     correlations pooled within runs (pairs never cross a run), per mouse -> mean +/- SEM across
     mice. Band = 2.5-97.5 % of the across-mouse mean after shuffling trial order within runs
     (200 shuffles).

Misses and task-program stall trials excluded throughout.
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from scipy.stats import gaussian_kde

import bt_common as C

DENS_CSV = os.path.join(C.RESULTS_DIR, 'bt6_wait_density.csv')
EX_CSV = os.path.join(C.RESULTS_DIR, 'bt6_examples.csv')
AC_CSV = os.path.join(C.RESULTS_DIR, 'bt6_autocorr.csv')
AC_NULL_CSV = os.path.join(C.RESULTS_DIR, 'bt6_autocorr_null.csv')
FRAC_CSV = os.path.join(C.RESULTS_DIR, 'bt6_fractions.csv')

EXAMPLES = {'s': '2025-01-29_11-16-20_RZ070',      # sb3's example session
            'l': '2026-03-06_10-58-53_RZ081'}      # single run, one rise (see docstring)
FLOOR = 0.01
BW_LOG10 = 0.05
GRID = np.linspace(np.log10(FLOOR), np.log10(C.MAX_WAIT), 700)
MAX_LAG = 20
N_SHUF = 200
BANDS = [('lt0.5', 0, 0.5), ('0.5-1.5', 0.5, 1.5), ('1.5-5', 1.5, 5), ('5-10', 5, 10),
         ('gt10', 10, np.inf)]


def kde_log10(w):
    x = np.log10(np.clip(np.asarray(w, float), FLOOR, None))
    return gaussian_kde(x, bw_method=BW_LOG10 / x.std(ddof=1))(GRID)


def _acf(seqs, max_lag=MAX_LAG):
    num, den = np.zeros(max_lag), 0.0
    for x in seqs:
        den += float(np.dot(x, x))
        for k in range(1, max_lag + 1):
            if len(x) > k:
                num[k - 1] += float(np.dot(x[:-k], x[k:]))
    return num / den


def run():
    t = C.load_trials(['bg_repeats'])
    late = C.late_sessions(t)
    w = late[~late.miss_trial & ~late.stall]

    # a: densities + band fractions
    dens = {'log10_wait': GRID}
    rows = []
    for (grp, m), d in w.groupby(['group', 'mouse']):
        dens[f'{grp}|{m}'] = kde_log10(d.time_waited)
        tw = d.time_waited.to_numpy()
        rows.append({'group': grp, 'mouse': m, 'n': len(tw), 'median': np.median(tw),
                     'mean': tw.mean(), 'cv': tw.std(ddof=1) / tw.mean(),
                     **{b: float(np.mean((tw >= lo) & (tw < hi))) for b, lo, hi in BANDS}})
    pd.DataFrame(dens).to_csv(DENS_CSV, index=False)
    pd.DataFrame(rows).to_csv(FRAC_CSV, index=False)

    # b: example sessions
    exs = []
    for grp in C.GROUPS:
        lw = w[w.group == grp]
        sdir = EXAMPLES[grp]
        assert sdir in set(lw.dir), f'{sdir} not among {grp} late sessions'
        assert late.loc[late.dir == sdir, 'block_num'].nunique() == 1, f'{sdir} is stitched'
        g = C.add_history(late[late.dir == sdir])
        g = g[~g.stall].copy()
        g['restart'] = g.bg_repeats > 0
        g['ex_group'] = grp
        exs.append(g[['ex_group', 'mouse', 'dir', 'session_trial_num', 'time_waited',
                      'prev_rewarded', 'restart']])
        print(f'  example {C.GROUP_NAME[grp]}: {sdir}: {len(g)} trials, median '
              f'{g.time_waited.median():.2f} s, {g.restart.mean():.0%} with a restart, '
              f'{g.prev_rewarded.mean():.0%} after reward')
    pd.concat(exs).to_csv(EX_CSV, index=False)

    # c: autocorrelation per mouse + shuffle null
    rng = np.random.default_rng(C.RANDOM_SEED)
    ac_rows, nulls = [], []
    for (grp, m), dm in w.groupby(['group', 'mouse']):
        seqs = []
        for _, d in dm.groupby(['dir', 'block_num']):
            lw_ = np.log10(np.clip(d.time_waited.to_numpy(float), FLOOR, None))
            if len(lw_) > MAX_LAG:
                seqs.append(lw_ - lw_.mean())
        ac = _acf(seqs)
        ac_rows += [{'group': grp, 'mouse': m, 'lag': k + 1, 'r': ac[k]} for k in range(MAX_LAG)]
        for i in range(N_SHUF):
            nulls.append(pd.DataFrame({'group': grp, 'mouse': m, 'shuffle': i,
                                       'lag': np.arange(1, MAX_LAG + 1),
                                       'r': _acf([rng.permutation(x) for x in seqs])}))
    pd.DataFrame(ac_rows).to_csv(AC_CSV, index=False)
    pd.concat(nulls, ignore_index=True).to_csv(AC_NULL_CSV, index=False)
    return plot()


def plot():
    dens, ex = pd.read_csv(DENS_CSV), pd.read_csv(EX_CSV)
    ac, nl = pd.read_csv(AC_CSV), pd.read_csv(AC_NULL_CSV)

    fig = plt.figure(figsize=(9.6, 4.6))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1, 2.3], wspace=0.2, hspace=0.32,
                  left=0.07, right=0.99, top=0.93, bottom=0.11)
    left = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[:, 0], height_ratios=[1.35, 1],
                                   hspace=0.5)

    # a: distributions
    ax = fig.add_subplot(left[0])
    x = 10 ** dens['log10_wait']
    ymax = 0
    for grp in C.GROUPS:
        cols = [c for c in dens.columns if c.startswith(grp + '|')]
        for c in cols:
            ax.plot(x, dens[c], color=C.tint(C.GROUP_COL[grp], 0.55), lw=0.6, zorder=2)
        ax.plot(x, dens[cols].mean(axis=1), color=C.GROUP_COL[grp], lw=2.4, zorder=5)
        ymax = max(ymax, float(dens[cols].to_numpy().max()))
    ax.set_xscale('log')
    ax.set_xlim(FLOOR, C.MAX_WAIT)
    ax.set_xticks([0.01, 0.1, 1, 10])
    ax.set_xticklabels(['0.01', '0.1', '1', '10'])
    ax.minorticks_off()
    # tick = each group's mean wait: mean across mice of the per-mouse mean (completed trials,
    # late third) -- the same number as fig1 group_wait_difference (2.30 / 3.71 s)
    fr = pd.read_csv(FRAC_CSV)
    for grp in C.GROUPS:
        mw = float(fr.loc[fr.group == grp, 'mean'].mean())
        ax.plot([mw], [1.07 * ymax], 'v', ms=6, color=C.GROUP_COL[grp], mec='none',
                clip_on=False, zorder=6)
        print(f'  [bt6 a] {C.GROUP_NAME[grp]} mean wait tick at {mw:.2f} s')
    ax.set_ylim(0, 1.1 * ymax)
    ax.set_yticks([v for v in np.arange(0, ymax + 1e-9, 0.2)])
    ax.set_xlabel('wait (s)')
    ax.set_ylabel('density')
    for i, grp in enumerate(C.GROUPS):
        ax.text(0.03, 0.95 - 0.12 * i, C.GROUP_NAME[grp], transform=ax.transAxes,
                color=C.GROUP_COL[grp], fontsize=8, ha='left', va='top', fontweight='bold')
    C.panel(ax, 'a', offset=(-34, 2))

    # c: autocorrelation
    axc = fig.add_subplot(left[1])
    axc.axhline(0, color=C.NLIGHT, lw=0.8, zorder=0)
    lo_all, hi_all = [], []
    for grp in C.GROUPS:
        piv = ac[ac.group == grp].pivot(index='lag', columns='mouse', values='r')
        mu, se = piv.mean(1), piv.std(1, ddof=1) / np.sqrt(piv.shape[1])
        nm = nl[nl.group == grp].groupby(['shuffle', 'lag'])['r'].mean().unstack()
        lo, hi = nm.quantile(0.025), nm.quantile(0.975)
        lo_all.append(lo.min()); hi_all.append((mu + se).max())
        axc.fill_between(lo.index, lo, hi, color=C.tint(C.GROUP_COL[grp], 0.75), lw=0, zorder=1)
        axc.fill_between(mu.index, mu - se, mu + se, color=C.GROUP_COL[grp], alpha=0.25, lw=0,
                         zorder=2)
        axc.plot(mu.index, mu, 'o-', color=C.GROUP_COL[grp], lw=1.4, ms=2.6, zorder=3)
    axc.text(MAX_LAG, min(lo_all) - 0.004, 'shuffled', ha='right', va='top',
             fontsize=6.8, color='0.45')
    axc.set_xlim(0.5, MAX_LAG + 0.5)
    axc.set_xticks([1, 5, 10, 15, 20])
    axc.set_ylim(min(-0.03, min(lo_all) - 0.02), max(hi_all) * 1.12)
    axc.set_xlabel('lag (trials)')
    axc.set_ylabel('autocorrelation\n(log wait)')
    C.panel(axc, 'c', offset=(-34, 2))

    # b: example sessions, one per group
    n_max = ex.session_trial_num.max()
    axes = []
    for i, grp in enumerate(C.GROUPS):
        g = ex[ex.ex_group == grp]
        axe = fig.add_subplot(gs[i, 1], sharex=axes[0] if axes else None)
        axes.append(axe)
        wv = g.time_waited.to_numpy(float)
        tn = g.session_trial_num.to_numpy()
        prev, rs = g.prev_rewarded.to_numpy(), g.restart.to_numpy(bool)
        ycap = float(np.ceil(np.nanpercentile(wv, 97)))
        clip = wv > ycap
        wc = np.minimum(wv, ycap)
        for o in (0, 1):
            m = (prev == o) & ~clip
            axe.plot(tn[m & ~rs], wc[m & ~rs], 'o', ms=2.6, mfc=C.OUTCOME[o], mec='none',
                     alpha=0.85, zorder=3)
            axe.plot(tn[m & rs], wc[m & rs], 'o', ms=3.0, mfc='white', mec=C.OUTCOME[o],
                     mew=0.8, alpha=0.9, zorder=3)
            m = (prev == o) & clip
            axe.plot(tn[m], wc[m], '^', ms=3.2, mfc=C.OUTCOME[o], mec='none', zorder=3,
                     clip_on=False)
        m0 = np.isnan(prev.astype(float))
        axe.plot(tn[m0], wc[m0], 'o', ms=2.6, mfc='0.7', mec='none', zorder=2)
        med = pd.Series(wv).rolling(C.R2M_WINDOW, center=True, min_periods=C.R2M_MIN).median()
        axe.plot(tn, med.to_numpy(), color=C.GRAND, lw=1.8, zorder=5)
        axe.set_ylim(0, ycap)
        axe.set_xlim(-5, n_max + 5)
        axe.text(0.012, 1.03, C.GROUP_NAME[grp], transform=axe.transAxes, ha='left',
                 va='bottom', fontsize=8, color=C.GROUP_COL[grp], fontweight='bold')
        axe.set_ylabel('wait (s)')
        if i == 0:
            axe.tick_params(labelbottom=False)
        print(f'  [bt6 b] {C.GROUP_NAME[grp]} {g.dir.iloc[0]}: y 0-{ycap:g} s, '
              f'{int(clip.sum())} of {len(g)} trials at the cap')
    axes[-1].set_xlabel('trial')
    C.panel(axes[0], 'b', offset=(-30, 2))
    kw = dict(transform=axes[0].transAxes, ha='right', va='bottom', fontsize=6.8)
    axes[0].text(1.0, 1.01, C.OUTCOME_LAB[1], color=C.OUTCOME[1], **kw)
    axes[0].text(0.875, 1.01, C.OUTCOME_LAB[0], color=C.OUTCOME[0], **kw)
    axes[0].text(0.725, 1.01, '○ bg restart', color='0.3', **kw)
    axes[0].text(0.60, 1.01, 'running median', color=C.GRAND, **kw)
    axes[0].text(0.445, 1.01, '▲ above axis', color='0.3', **kw)
    C.save(fig, 'bt6_wait_variability')
    report()


def report():
    fr = pd.read_csv(FRAC_CSV)
    ac, nl = pd.read_csv(AC_CSV), pd.read_csv(AC_NULL_CSV)
    print('\n=== NUMBERS (late third; misses + stall trials excluded) ===')
    for grp in C.GROUPS:
        f = fr[fr.group == grp]
        print(f'{C.GROUP_NAME[grp]} ({len(f)} mice, {int(f.n.sum()):,} trials): per-mouse median '
              f'wait {f["median"].median():.2f} s [{f["median"].min():.2f}-{f["median"].max():.2f}], '
              f'mean {f["mean"].median():.2f} s, CV {f.cv.median():.2f}; share of trials (median '
              f'of mice) ' + ', '.join(f'{b} {f[b].median():.1%}' for b, _, _ in BANDS))
        piv = ac[ac.group == grp].pivot(index='mouse', columns='lag', values='r')
        nmean = nl[nl.group == grp].groupby(['mouse', 'lag'])['r'].mean().unstack()
        hi = nl[nl.group == grp].groupby(['shuffle', 'lag'])['r'].mean().unstack().quantile(0.975)
        _, p1, n1 = C.paired_wilcoxon(piv[1], nmean[1].reindex(piv.index))
        above = [k for k in piv.columns if piv[k].mean() > hi[k]]
        print(f'   autocorrelation lag 1 {piv[1].mean():.3f} (> own shuffle in '
              f'{int((piv[1] > nmean[1].reindex(piv.index)).sum())}/{n1} mice, Wilcoxon '
              f'p = {p1:.2g}); lag 2 {piv[2].mean():.3f}, lag 5 {piv[5].mean():.3f}, lag 10 '
              f'{piv[10].mean():.3f}, lag 20 {piv[20].mean():.3f}; mean above the shuffle band at '
              f'{len(above)}/{MAX_LAG} lags')


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'run'
    run() if mode == 'run' else plot()
