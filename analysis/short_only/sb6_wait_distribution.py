"""sb6 -- The wait distribution, Short BG only.

    python analysis/short_only/sb6_wait_distribution.py [run|plot]

Panels (redesigned 2026-09-29 as the intro to the GLM-HMM states)
  a  late-session wait distribution (C.late_sessions, last third of each mouse's sessions), log
     axis: per-mouse densities (thin, mouse colors) and the average of the per-mouse densities
     (heavy black; each mouse weighs equally).
  b  three example late sessions, every trial's wait (s, linear; waits above the 97th percentile
     of the example waits drawn as triangles at the cap) against trial number, with the running
     median (the excess-wait baseline: centered 100-trial moving median, min 20); color =
     previous outcome (blue after reward, red after omission; previous = previous non-missed
     trial, the cheerios convention), open ring = this trial had >= 1 background restart,
     filled = none. Rule: the mice at the 25th / 50th / 75th percentile of late median wait
     (sorted index round(q * (n - 1)), n = 14; the median is the D4 example-session mouse), each
     in its late session whose median wait is closest to its late median.
  c  autocorrelation of log10 wait at lags 1-20 trials: per session, non-missed trials in order,
     log10(max(wait, 0.01 s)) centered on the session mean; per mouse, r(k) = pooled within-session
     sum of x(t) x(t+k) / pooled sum of x(t)^2 (pairs never cross sessions); black = mean +/- SEM
     across 14 mice. Gray band = 2.5-97.5 % of the across-mouse mean after shuffling trial order
     within every session (200 shuffles). Printed only: the same after detrending log wait with a
     centered 100-trial moving median (min 20), which removes slow within-session drift.
  The dip test, the recording-session distribution, band fractions and the tail variance share
  are still computed and printed (they back the talking points), not drawn.

Misses are EXCLUDED throughout (waits the mouse never made). Densities: Gaussian KDE on
log10(max(wait, 0.01 s)) with one fixed bandwidth for every mouse (BW_LOG10), density per
log10 unit (the dip test keeps task4's 0.05 s floor). No mixture
components, no trial classification.

Prints: fraction of trials < 0.5 s, 0.5-1.5 s, 1.5-5 s and > 5 s (per mouse -> median across
mice; recording sessions per mouse and per session), and the > 5 s trials' share of the
excess-wait variance (pt4b: "12 % of trials carrying 69 % of the variance in the median
recording session"). pt4b's number is from cheerios LOG_short_mc.md (2026-09-29 row): on the
16 DECODER sessions and the decoder's trial set (smc_pt4_wait_decode.py: trials with excess and
the behavior features, and neural data; cached as short_mc/wait_decode_trials.csv), "waits > 5 s
are 12 % of trials (median session; 14 % pooled) but 69 % of the variance of `excess`". Here:
share = sum over trials with wait > 5 s of (excess - session mean excess)^2 / the session's total;
the raw-wait version is printed too. Computed on (i) that exact decoder trial set, (ii) all
non-missed trials of the 16 decoder sessions and (iii) of all 26 recording sessions
(C.behaviour_table = cheerios' excess), and (iv) the cohort's late sessions for context.
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import gaussian_kde
import diptest

import so_common as C

DENS_CSV = os.path.join(C.RESULTS_DIR, 'sb6_wait_density.csv')
DIP_CSV = os.path.join(C.RESULTS_DIR, 'sb6_dip.csv')
FRAC_CSV = os.path.join(C.RESULTS_DIR, 'sb6_fractions.csv')
SHARE_CSV = os.path.join(C.RESULTS_DIR, 'sb6_tail_share.csv')
EX_CSV = os.path.join(C.RESULTS_DIR, 'sb6_examples.csv')
EX_Q = (0.25, 0.5, 0.75)
AC_CSV = os.path.join(C.RESULTS_DIR, 'sb6_autocorr.csv')
AC_NULL_CSV = os.path.join(C.RESULTS_DIR, 'sb6_autocorr_null.csv')
MAX_LAG = 20
N_SHUF = 200
PT4_TRIALS = os.path.join(C.SMC_OUT, 'wait_decode_trials.csv')

WAIT_FLOOR_S = 0.05          # task4 floor before log for the dip test (lick artifacts)
DISPLAY_FLOOR_S = 0.01       # density floor: the wait distribution runs smoothly down to ~0.01 s
                             # (0.38 % of late waits below it); a 0.05 s floor piles 3 % of trials
                             # into a spurious edge bump
DIP_ALPHA = 0.05
DIP_NMAX = 72000             # diptest table limit (test1_censored_cueoff)
BW_LOG10 = 0.05              # fixed KDE bandwidth, log10 units (~12 % in seconds)
GRID = np.linspace(np.log10(DISPLAY_FLOOR_S), np.log10(C.MAX_WAIT), 700)
CUTS = (1.5, 5.0)            # pt4b's cuts
BINS = [('lt0.5', -np.inf, 0.5), ('0.5-1.5', 0.5, 1.5), ('1.5-5', 1.5, 5.0), ('gt5', 5.0, np.inf)]
TAIL = 5.0


# ---- helpers -----------------------------------------------------------------------------
def kde_log10(w):
    x = np.log10(np.clip(np.asarray(w, float), DISPLAY_FLOOR_S, None))
    k = gaussian_kde(x, bw_method=BW_LOG10 / x.std(ddof=1))
    return k(GRID)


def dip(w, seed=C.RANDOM_SEED):
    lw = np.log(np.clip(np.asarray(w, float), WAIT_FLOOR_S, None))
    if lw.size > DIP_NMAX:
        lw = np.random.default_rng(seed).choice(lw, DIP_NMAX, replace=False)
    d, p = diptest.diptest(lw)
    return float(d), float(p), int(lw.size)


def fractions(w):
    w = np.asarray(w, float)
    return {name: float(np.mean((w >= lo) & (w < hi)) if np.isfinite(lo) else np.mean(w < hi))
            for name, lo, hi in BINS}


def tail_share(g, col):
    """Share of the session's sum of squared deviations (about the session mean of `col`)
    carried by trials with wait > 5 s, and the same about zero."""
    g = g.dropna(subset=[col, 'wait'])
    tail = (g['wait'] > TAIL).to_numpy()
    v = g[col].to_numpy(float)
    dev = (v - v.mean()) ** 2
    return {'n': len(g), 'frac_tail': tail.mean(), f'share_{col}': dev[tail].sum() / dev.sum(),
            f'share0_{col}': (v[tail] ** 2).sum() / (v ** 2).sum()}


# ---- compute -----------------------------------------------------------------------------
def load_cohort():
    t = C.load_short_trials(['mouse', 'group', 'dir', 'session', 'session_trial_num',
                             'time_waited', 'reward', 'miss_trial'])
    return t


def build_examples():
    """Per-trial table of the three example sessions (see module docstring for the rule)."""
    t = C.load_short_trials(['mouse', 'group', 'dir', 'session', 'session_trial_num',
                             'time_waited', 'reward', 'miss_trial', 'bg_repeats'], verbose=False)
    late = C.late_sessions(t)
    lw = late[~late['miss_trial']]
    mm = lw.groupby('mouse')['time_waited'].median().sort_values()
    rows = []
    for q in EX_Q:
        i = len(mm) // 2 - 1 if q == 0.5 else int(round(q * (len(mm) - 1)))   # q=.5: D4's rule
        mouse = mm.index[i]
        d = lw[lw['mouse'] == mouse]
        sm = d.groupby('dir')['time_waited'].median()
        sdir = (sm - mm[mouse]).abs().idxmin()
        g = late[late['dir'] == sdir].sort_values('session_trial_num')
        g = g[~g['miss_trial']].copy()
        g['prev_rewarded'] = (g['reward'] > 0).astype(int).shift(1)
        g['restart'] = g['bg_repeats'] > 0
        g['quantile'] = q
        g['rank'] = i + 1
        rows.append(g[['quantile', 'rank', 'mouse', 'dir', 'session_trial_num', 'time_waited',
                       'prev_rewarded', 'restart']])
        print(f'  example q={q}: {mouse} (rank {i + 1}/{len(mm)}, late median {mm[mouse]:.2f} s) '
              f'-> {sdir} ({len(g)} trials, median {g["time_waited"].median():.2f} s, '
              f'{g["restart"].mean():.0%} with a restart, '
              f'{g["prev_rewarded"].mean():.0%} after reward)')
    ex = pd.concat(rows, ignore_index=True)
    ex.to_csv(EX_CSV, index=False)
    return ex


def _acf(seqs, max_lag=MAX_LAG):
    """Pooled within-session autocorrelation of centered sequences, lags 1..max_lag."""
    num = np.zeros(max_lag)
    den = 0.0
    for x in seqs:
        den += float(np.dot(x, x))
        for k in range(1, max_lag + 1):
            if len(x) > k:
                num[k - 1] += float(np.dot(x[:-k], x[k:]))
    return num / den


def build_autocorr():
    t = C.load_short_trials(['mouse', 'group', 'dir', 'session', 'session_trial_num',
                             'time_waited', 'miss_trial', 'reward'], verbose=False)
    late = C.late_sessions(t)
    late = late[~late['miss_trial']].sort_values(['dir', 'session_trial_num'])
    rng = np.random.default_rng(C.RANDOM_SEED)
    rows, nulls = [], []
    for m, dm in late.groupby('mouse'):
        seqs, seqs_dt, seqs_po = [], [], []
        for _, d in dm.groupby('dir'):
            lw = np.log10(np.clip(d['time_waited'].to_numpy(float), DISPLAY_FLOOR_S, None))
            seqs.append(lw - lw.mean())
            # previous outcome removed: per session, residual of log wait ~ a + b * R(n-1)
            # (previous non-missed trial); the session's first trial has no R(n-1) and is dropped
            rw = (d['reward'].to_numpy() > 0).astype(float)
            X = np.column_stack([np.ones(len(lw) - 1), rw[:-1]])
            res = lw[1:] - X @ np.linalg.lstsq(X, lw[1:], rcond=None)[0]
            seqs_po.append(res - res.mean())
            med = pd.Series(lw).rolling(C.R2M_WINDOW, center=True, min_periods=C.R2M_MIN).median()
            r = lw - med.to_numpy()
            r = r[np.isfinite(r)]
            seqs_dt.append(r - r.mean())
        ac, ac_dt, ac_po = _acf(seqs), _acf(seqs_dt), _acf(seqs_po)
        for k in range(MAX_LAG):
            rows.append({'mouse': m, 'lag': k + 1, 'r': ac[k], 'r_detrended': ac_dt[k],
                         'r_prev_outcome_removed': ac_po[k]})
        for i in range(N_SHUF):
            acn = _acf([rng.permutation(x) for x in seqs])
            nulls.append(pd.DataFrame({'mouse': m, 'shuffle': i, 'lag': np.arange(1, MAX_LAG + 1),
                                       'r': acn}))
    ac = pd.DataFrame(rows)
    nl = pd.concat(nulls, ignore_index=True)
    ac.to_csv(AC_CSV, index=False)
    nl.to_csv(AC_NULL_CSV, index=False)
    return ac, nl


def run():
    print('=' * 78)
    print('sb6  run: wait distributions, dip tests, tail fractions and tail variance share')
    coh = load_cohort()
    late = C.late_sessions(coh)
    late_w = late[~late['miss_trial']]
    all_w = coh[~coh['miss_trial']]
    rec = C.load_rec_trials()
    rec_w = rec[~rec['missed'].astype(bool)]
    dec_ids = C.decoder_session_ids()

    # densities
    dens = {'log10_wait': GRID}
    for m, d in late_w.groupby('mouse'):
        dens[f'late|{m}'] = kde_log10(d['time_waited'])
    for m, d in rec_w.groupby('mouse'):
        dens[f'rec|{m}'] = kde_log10(d['wait'])
    dens = pd.DataFrame(dens)

    # dip tests
    rows = []
    for setname, df, col in (('late', late_w, 'time_waited'), ('all', all_w, 'time_waited'),
                             ('rec', rec_w, 'wait')):
        for m, d in df.groupby('mouse'):
            dd, p, n = dip(d[col])
            rows.append({'set': setname, 'mouse': m, 'n_trials': n, 'dip': dd, 'dip_p': p,
                         'nonunimodal': p < DIP_ALPHA})
    dips = pd.DataFrame(rows)

    # fractions of trials by wait band
    rows = []
    for m, d in late_w.groupby('mouse'):
        rows.append({'set': 'late_mouse', 'unit': m, 'mouse': m, 'n': len(d),
                     **fractions(d['time_waited'])})
    for m, d in rec_w.groupby('mouse'):
        rows.append({'set': 'rec_mouse', 'unit': m, 'mouse': m, 'n': len(d),
                     **fractions(d['wait'])})
    for s, d in rec_w.groupby('session_id'):
        rows.append({'set': 'rec_session', 'unit': s, 'mouse': d['mouse'].iloc[0], 'n': len(d),
                     'decoder': s in dec_ids, **fractions(d['wait'])})
    rows.append({'set': 'late_pooled', 'unit': 'all', 'n': len(late_w),
                 **fractions(late_w['time_waited']),
                 'lt_display_floor': float(np.mean(late_w['time_waited'] < DISPLAY_FLOOR_S)),
                 'lt_dip_floor': float(np.mean(late_w['time_waited'] < WAIT_FLOOR_S))})
    rows.append({'set': 'rec_pooled', 'unit': 'all', 'n': len(rec_w), **fractions(rec_w['wait']),
                 'lt_display_floor': float(np.mean(rec_w['wait'] < DISPLAY_FLOOR_S)),
                 'lt_dip_floor': float(np.mean(rec_w['wait'] < WAIT_FLOOR_S))})
    fr = pd.DataFrame(rows)

    # tail variance share
    rows = []
    bt = pd.concat([C.behaviour_table(g).reset_index(drop=True) for _, g in
                    rec.groupby('session_id')], ignore_index=True)
    for s, g in bt.groupby('session_id'):
        rows.append({'set': 'rec26_all_trials', 'session_id': s, 'mouse': g['mouse'].iloc[0],
                     'decoder': s in dec_ids, **tail_share(g, 'excess'),
                     **{k: v for k, v in tail_share(g, 'wait').items() if 'share' in k}})
    if os.path.exists(PT4_TRIALS):
        pt = pd.read_csv(PT4_TRIALS)
        key = bt.assign(sid=bt['session_id'].str.replace('_str', '', regex=False))
        m = pt.merge(key[['sid', 'trial_id', 'wait', 'excess', 'session_id', 'mouse']]
                     .rename(columns={'excess': 'excess_port'}),
                     left_on=['session_id', 'trial_id'], right_on=['sid', 'trial_id'],
                     how='left', suffixes=('_pt4', ''))
        assert m['wait'].notna().all(), 'pt4 trials missing from rec_trials'
        dmax = float(np.abs(m['excess'] - m['excess_port']).max())
        print(f'  [check] pt4 decoder trial set: {len(m)} trials, {m["sid"].nunique()} sessions; '
              f'max |excess(pt4) - excess(port)| = {dmax:.2e}')
        assert dmax < 1e-9
        for s, g in m.groupby('session_id'):
            rows.append({'set': 'pt4_decoder_trials', 'session_id': s, 'mouse': g['mouse'].iloc[0],
                         'decoder': True, **tail_share(g, 'excess'),
                         **{k: v for k, v in tail_share(g, 'wait').items() if 'share' in k}})
    else:
        print(f'  [check] {PT4_TRIALS} not found: pt4 trial-set reproduction skipped')
    for s, d in late.groupby('dir'):
        g = C.cohort_behaviour_table(d[['session_trial_num', 'miss_trial', 'time_waited',
                                        'reward', 'mouse']])
        rows.append({'set': 'cohort_late', 'session_id': s, 'mouse': d['mouse'].iloc[0],
                     'decoder': False, **tail_share(g, 'excess'),
                     **{k: v for k, v in tail_share(g, 'wait').items() if 'share' in k}})
    sh = pd.DataFrame(rows)

    dens.to_csv(DENS_CSV, index=False)
    dips.to_csv(DIP_CSV, index=False)
    fr.to_csv(FRAC_CSV, index=False)
    sh.to_csv(SHARE_CSV, index=False)
    build_examples()
    build_autocorr()
    print(f'  cached {DENS_CSV}\n         {DIP_CSV}\n         {FRAC_CSV}\n         {SHARE_CSV}\n'
          f'         {EX_CSV}')
    return plot()


# ---- plot --------------------------------------------------------------------------------
def _dens_panel(ax, dens, prefix, cmap):
    cols = [c for c in dens.columns if c.startswith(prefix + '|')]
    x = 10 ** dens['log10_wait']
    for c in cols:
        ax.plot(x, dens[c], color=cmap[c.split('|')[1]], lw=0.8, alpha=0.9, zorder=2)
    ax.plot(x, dens[cols].mean(axis=1), color=C.GRAND, lw=2.2, zorder=5)
    for v in CUTS:
        ax.axvline(v, color='0.35', lw=0.8, ls='--', zorder=1)
    ax.set_xscale('log')
    ax.set_xlim(DISPLAY_FLOOR_S, C.MAX_WAIT)
    ticks = [0.01, 0.03, 0.1, 0.5, 1.5, 5, 15, 60]   # 0.5 / 1.5 / 5 = the printed band edges
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'{t:g}' for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel('wait (s, log axis)')
    ax.set_ylabel('density (per log$_{10}$ s)')
    ax.set_ylim(bottom=0)
    return len(cols)


def _label_mean(ax, dens, prefix, text, x0=7.0, dx=2.2, dy=0.22):
    cols = [c for c in dens.columns if c.startswith(prefix + '|')]
    lx = dens['log10_wait'].to_numpy()
    y0 = float(np.interp(np.log10(x0), lx, dens[cols].mean(axis=1).to_numpy()))
    ymax = ax.get_ylim()[1]
    ax.annotate(text, xy=(x0, y0), xytext=(x0 * dx, y0 + dy * ymax), ha='left', va='bottom',
                fontsize=7, color=C.GRAND,
                arrowprops=dict(arrowstyle='-', color=C.GRAND, lw=0.7, shrinkA=1, shrinkB=1))


def plot():
    dens = pd.read_csv(DENS_CSV)
    ex = pd.read_csv(EX_CSV) if os.path.exists(EX_CSV) else build_examples()
    mice = sorted({c.split('|')[1] for c in dens.columns if '|' in c})
    cmap = C.mouse_colors(mice)

    if os.path.exists(AC_CSV):
        ac, nl = pd.read_csv(AC_CSV), pd.read_csv(AC_NULL_CSV)
    else:
        ac, nl = build_autocorr()
    fig = plt.figure(figsize=(9.6, 4.6))
    gs = GridSpec(3, 2, figure=fig, width_ratios=[1, 2.3], wspace=0.2, hspace=0.26,
                  left=0.07, right=0.99, top=0.93, bottom=0.11)
    from matplotlib.gridspec import GridSpecFromSubplotSpec
    left = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[:, 0], height_ratios=[1.35, 1],
                                   hspace=0.5)
    # a: overall distribution, late sessions
    ax = fig.add_subplot(left[0])
    cols = [c for c in dens.columns if c.startswith('late|')]
    x = 10 ** dens['log10_wait']
    for c in cols:
        ax.plot(x, dens[c], color=cmap[c.split('|')[1]], lw=0.8, alpha=0.8, zorder=2)
    ax.plot(x, dens[cols].mean(axis=1), color=C.GRAND, lw=2.2, zorder=5)
    ax.set_xscale('log')
    ax.set_xlim(DISPLAY_FLOOR_S, C.MAX_WAIT)
    ax.set_xticks([0.01, 0.1, 1, 10])
    ax.set_xticklabels(['0.01', '0.1', '1', '10'])
    ax.minorticks_off()
    ax.set_ylim(0, 1.03 * dens[cols].to_numpy().max())
    ax.set_xlabel('wait (s)')
    ax.set_ylabel('density')
    ax.legend(handles=[plt.Line2D([], [], color='0.6', lw=0.8, label='individual mice'),
                       plt.Line2D([], [], color=C.GRAND, lw=2.2, label='mean')],
              loc='upper left', fontsize=7, handlelength=1.8, borderaxespad=0.3)
    C.panel(ax, 'a', offset=(-34, 2))

    # c: autocorrelation of log wait vs a shuffled-order null
    axc = fig.add_subplot(left[1])
    piv = ac.pivot(index='lag', columns='mouse', values='r')
    mu, se = piv.mean(1), piv.std(1, ddof=1) / np.sqrt(piv.shape[1])
    nm = nl.groupby(['shuffle', 'lag'])['r'].mean().unstack()      # across-mouse mean per shuffle
    lo, hi = nm.quantile(0.025), nm.quantile(0.975)
    axc.fill_between(lo.index, lo, hi, color=C.BAND, lw=0, zorder=1)
    axc.axhline(0, color=C.NLIGHT, lw=0.8, zorder=0)
    axc.fill_between(mu.index, mu - se, mu + se, color=C.GRAND, alpha=0.2, lw=0, zorder=2)
    axc.plot(mu.index, mu, 'o-', color=C.GRAND, lw=1.4, ms=2.8, zorder=3)
    axc.text(MAX_LAG, hi.iloc[-1] + 0.012, 'shuffled', ha='right', va='bottom', fontsize=6.8,
             color='0.45')
    axc.set_xlim(0.5, MAX_LAG + 0.5)
    axc.set_xticks([1, 5, 10, 15, 20])
    axc.set_ylim(min(-0.03, float(lo.min()) - 0.01), float((mu + se).max()) * 1.1)
    axc.set_xlabel('lag (trials)')
    axc.set_ylabel('autocorrelation\n(log wait)')
    C.panel(axc, 'c', offset=(-34, 2))

    # b: three example sessions, linear seconds, with the running median (the excess-wait baseline:
    # centered 100-trial moving median, min 20, on the non-missed trials in order)
    n_max = ex.groupby('quantile')['session_trial_num'].max().max()
    ycap = float(np.ceil(np.nanpercentile(ex['time_waited'], 97)))
    axes = []
    for i, (q, g) in enumerate(ex.groupby('quantile')):
        axe = fig.add_subplot(gs[i, 1], sharex=axes[0] if axes else None,
                              sharey=axes[0] if axes else None)
        axes.append(axe)
        w = g['time_waited'].to_numpy(float)
        tn = g['session_trial_num'].to_numpy()
        prev, rs = g['prev_rewarded'].to_numpy(), g['restart'].to_numpy(bool)
        clip = w > ycap
        wc = np.minimum(w, ycap)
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
        med = pd.Series(w).rolling(C.R2M_WINDOW, center=True, min_periods=C.R2M_MIN).median()
        axe.plot(tn, med.to_numpy(), color=C.GRAND, lw=1.8, zorder=5)
        axe.set_ylim(0, ycap)
        axe.set_xlim(-5, n_max + 5)
        axe.text(0.012, 1.03, g['mouse'].iloc[0], transform=axe.transAxes, ha='left',
                 va='bottom', fontsize=6.5, color='0.45')
        if i < 2:
            axe.tick_params(labelbottom=False)
        if i == 1:
            axe.set_ylabel('wait (s)')
    axes[-1].set_xlabel('trial')
    C.panel(axes[0], 'b', offset=(-30, 2))
    # direct key above the top example
    kw = dict(transform=axes[0].transAxes, ha='right', va='bottom', fontsize=6.8)
    axes[0].text(1.0, 1.01, C.OUTCOME_LAB[1], color=C.OUTCOME[1], **kw)
    axes[0].text(0.875, 1.01, C.OUTCOME_LAB[0], color=C.OUTCOME[0], **kw)
    axes[0].text(0.725, 1.01, '\u25cb bg restart', color='0.3', **kw)
    axes[0].text(0.60, 1.01, 'running median', color=C.GRAND, **kw)
    axes[0].text(0.445, 1.01, f'\u25b2 > {ycap:g} s', color='0.3', **kw)
    print(f'  [sb6 b] y-axis 0-{ycap:g} s (97th pct of example waits); '
          f'{int((ex["time_waited"] > ycap).sum())} of {len(ex)} trials drawn at the cap')
    C.save(fig, 'sb6_wait_distribution')
    return report()


# ---- numbers -----------------------------------------------------------------------------
def _med_iqr(v):
    v = np.asarray(v, float)
    return f'{np.median(v) * 100:5.1f} % [{np.percentile(v, 25) * 100:4.1f}, {np.percentile(v, 75) * 100:4.1f}]'


def report():
    dips = pd.read_csv(DIP_CSV)
    fr = pd.read_csv(FRAC_CSV)
    sh = pd.read_csv(SHARE_CSV)
    print('\n=== NUMBERS ===')
    if os.path.exists(AC_CSV):
        ac, nl = pd.read_csv(AC_CSV), pd.read_csv(AC_NULL_CSV)
        nmean = nl.groupby(['mouse', 'lag'])['r'].mean().unstack()
        nm = nl.groupby(['shuffle', 'lag'])['r'].mean().unstack()
        hi = nm.quantile(0.975)
        for col, lab in (('r', 'raw'), ('r_detrended', 'detrended (100-trial moving median)'),
                         ('r_prev_outcome_removed', 'previous outcome removed (per-session OLS)')):
            piv = ac.pivot(index='mouse', columns='lag', values=col)
            r1 = piv[1]
            _, p1, n1 = C.paired_wilcoxon(r1, nmean[1].reindex(r1.index))
            above = [k for k in piv.columns if piv[k].mean() > hi[k]]
            last = max(k for k in range(1, MAX_LAG + 1) if all(j in above for j in range(1, k + 1))) \
                if 1 in above else 0
            print(f'sb6c autocorrelation of log wait, {lab}: lag 1 mean {r1.mean():.3f} '
                  f'(median {r1.median():.3f}, range {r1.min():.3f}-{r1.max():.3f}), > shuffle in '
                  f'{int((r1 > nmean[1].reindex(r1.index)).sum())}/{n1} mice, Wilcoxon vs shuffle '
                  f'p = {p1:.2g}; lag 5 {piv[5].mean():.3f}, lag 10 {piv[10].mean():.3f}, '
                  f'lag 20 {piv[20].mean():.3f}; mean above the shuffle band at lags 1-{last} '
                  f'(shuffle band upper at lag 1 {hi[1]:.3f})')
    print('sb6  misses EXCLUDED. Cohort = late sessions (last third), 14 mice; recording = '
          '26 sessions / 9 mice (rec_trials).')
    lm = fr[fr['set'] == 'late_mouse']
    rm = fr[fr['set'] == 'rec_mouse']
    rsn = fr[fr['set'] == 'rec_session']
    print(f'  trials: late {int(lm["n"].sum()):,} ({int(lm["n"].min())}-{int(lm["n"].max())} per mouse); '
          f'recording {int(rm["n"].sum()):,}')
    print('  fraction of trials by wait band -- median [IQR] across units:')
    print(f'    {"":26s} ' + '  '.join(f'{b[0]:>22s}' for b in BINS))
    for lab, d in (('cohort late, per mouse (14)', lm), ('recording, per mouse (9)', rm),
                   ('recording, per session (26)', rsn),
                   ('decoder sessions (16)', rsn[rsn['decoder'].astype(bool)])):
        print(f'    {lab:26s} ' + '  '.join(f'{_med_iqr(d[b[0]]):>22s}' for b in BINS))
    for lab, s in (('cohort late, pooled', 'late_pooled'), ('recording, pooled', 'rec_pooled')):
        d = fr[fr['set'] == s].iloc[0]
        print(f'    {lab:26s} ' + '  '.join(f'{d[b[0]] * 100:20.1f} %' for b in BINS)
              + f'   (< 0.01 s {d["lt_display_floor"] * 100:.2f} %, < 0.05 s '
                f'{d["lt_dip_floor"] * 100:.2f} %)')

    print('  Hartigan dip test on ln(max(wait, 0.05 s)), per mouse (N cap 72,000 not reached):')
    for s, lab in (('late', 'late sessions'), ('all', 'all sessions'), ('rec', 'recording')):
        d = dips[dips['set'] == s]
        print(f'    {lab:14s} non-unimodal (p < 0.05) {int(d["nonunimodal"].sum())}/{len(d)}; '
              f'dip median {d["dip"].median():.4f} [{d["dip"].min():.4f}, {d["dip"].max():.4f}]; '
              f'n.s.: ' + (', '.join(f'{r.mouse} (p = {r.dip_p:.3f}, n = {r.n_trials})'
                                     for r in d[~d['nonunimodal']].itertuples()) or 'none'))
    task4 = os.path.join(C.C1.RESULTS_DIR, 'task4_per_mouse.csv')
    if os.path.exists(task4):
        t4 = pd.read_csv(task4)
        t4 = t4[(t4['group'] == 's') & (t4['trial_filter'] == 'all_trials')]
        for ss, s in (('last_third', 'late'), ('all_sessions', 'all')):
            a = t4[t4['session_set'] == ss].set_index('mouse')
            b = dips[dips['set'] == s].set_index('mouse')
            print(f'    [check] vs fig2 task4 cache ({ss}): max |dip diff| '
                  f'{np.abs(a["dip"] - b["dip"]).max():.2e}, max |p diff| '
                  f'{np.abs(a["dip_p"] - b["dip_p"]).max():.2e}, '
                  f'cache non-unimodal {int(a["multimodal"].sum())}/{len(a)}')
    print('    per mouse (late): ' + ', '.join(
        f'{r.mouse} {r.dip:.4f}/p={r.dip_p:.2g}' for r in dips[dips['set'] == 'late'].itertuples()))

    print('  > 5 s trials: share of excess-wait variance (SS about the session mean), per session '
          '-> median session:')
    for s, lab in (('pt4_decoder_trials', 'pt4 decoder trial set (16)'),
                   ('rec26_all_trials', 'recording, all trials (26)'),
                   ('rec16_all_trials', 'decoder sessions, all trials (16)'),
                   ('cohort_late', 'cohort late sessions')):
        d = sh[sh['set'] == s] if s != 'rec16_all_trials' else \
            sh[(sh['set'] == 'rec26_all_trials') & sh['decoder'].astype(bool)]
        if d.empty:
            continue
        pooled = (d['frac_tail'] * d['n']).sum() / d['n'].sum()
        print(f'    {lab:34s} n={len(d):3d}: frac > 5 s {d["frac_tail"].median() * 100:5.1f} % '
              f'(pooled {pooled * 100:4.1f} %); excess share {d["share_excess"].median() * 100:5.2f} % '
              f'[about 0: {d["share0_excess"].median() * 100:5.1f} %]; raw-wait share '
              f'{d["share_wait"].median() * 100:5.1f} %')
    d = sh[sh['set'] == 'pt4_decoder_trials']
    if len(d):
        print('    pt4 decoder trial set, per session (frac > 5 s / excess share / raw-wait share):')
        for r in d.sort_values('share_excess').itertuples():
            print(f'      {r.session_id:22s} n={r.n:4d}  {r.frac_tail * 100:5.1f} %  '
                  f'{r.share_excess * 100:5.1f} %  {r.share_wait * 100:5.1f} %')
    d = sh[sh['set'] == 'rec26_all_trials']
    print('    recording, all non-missed trials, per session (frac > 5 s / excess share / raw-wait):')
    for r in d.sort_values('share_excess').itertuples():
        print(f'      {r.session_id:22s} n={r.n:4d}  {r.frac_tail * 100:5.1f} %  '
              f'{r.share_excess * 100:5.1f} %  {r.share_wait * 100:5.1f} %'
              + ('  D' if r.decoder else ''))
    print('    pt4b quote: 12 % of trials, 69 % of the excess variance (median of the 16 decoder '
          'sessions; LOG_short_mc.md says "variance of `excess`", 14 % pooled)')
    return sh


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'run'
    run() if mode == 'run' else plot()
