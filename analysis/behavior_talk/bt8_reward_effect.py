"""bt8 -- Reward shortens the next wait, causally, in both cohorts (sb8, Short + Long).

    python analysis/behavior_talk/bt8_reward_effect.py [run|plot]

One row per cohort (late sessions = each mouse's last third; misses dropped first, previous =
previous non-missed trial of the same run; stall trials kept as history, dropped as outcomes).

  a  the confound: waits of trial n-1 split by its own outcome (mean density across mice) with
     p(t) = 0.9(1 - e^(-t/3)) and the empirical P(reward | wait bin) (circles). Rewarded trials are
     long by construction, but given the wait the outcome is a coin flip with a known bias.
  b  the matched comparison: wait on trial n after omission vs after reward, within quartiles of
     the previous trial's wait (each mouse's own quartiles). Mean +/- SEM across mice; stars =
     exact paired Wilcoxon across mice, Holm over the four quartiles.
  c  reward-history kernel (one line, %): per mouse and lag k = 1..5 drawn (1..10 computed), a
     separate OLS with run fixed effects
          log w(n) = b_k R(n-k) + g_k log w(n-k) + h_k p(w(n-k)) + c trial + run FE,
     plotted as 100 (e^b - 1). Given w(n-k), R(n-k) is the designed coin flip, so b_k is the
     unbiased effect of that outcome through every route. Thin = mice, heavy = mean of the
     per-mouse %; stars = exact one-sample Wilcoxon across mice, Holm over the 5 lags (only
     p < 0.05 drawn). Placebo: a FUTURE outcome R(n+k), k = 1..5, gives ~0. Short: n-1 only.
     Long: n-1 -44 %, n-2 -13 %, then a small tail (-3 to -7 % at n-3..n-8) fading by ~n-10.
  d  the same comparison in seconds (two lines): panel b repeated for each lag k = 1..5. Per
     mouse, trials are binned by the mouse's deciles of the wait on trial n-k; within each
     decile the mean wait on trial n is taken separately for R(n-k) = 0 and 1; the two arms are
     then averaged over the deciles (equal weights; a decile needs >= 5 trials per arm). Mean
     +/- SEM across mice; the gap is the effect of the outcome k back at a matched wait. Stars =
     exact paired Wilcoxon across mice (reward vs omission), Holm over the 5 lags. Placebo
     printed (Long n+1 +0.14 s, p = 0.012 uncorrected: a small leftover imbalance from the
     binning, in the direction that shrinks the real effects).
  Not drawn: 'given_since', one OLS with all 5 lags of R, log w and p(w) (cheerios dr1 / tt2a
     design). It holds the in-between waits fixed; those share the mouse's slow drift with w(n),
     which biases every older lag upward. Simulated mice whose reward affects ONLY the next wait
     come out at +6 to +10 % at n-2..n-5 under it (bt8_kernel_sim.py, 2026-11-17), the size of
     Short's n-3 = +4 % (Holm p = 0.02; total effect +0.9 %, n.s.). Printed for reference.

Printed only: the AR(1) seconds-scale effect (w(n) = a + b w(n-1) + c R(n-1)) per mouse.
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

import bt_common as C

CONF_CSV = os.path.join(C.RESULTS_DIR, 'bt8_confound.csv')
QUART_CSV = os.path.join(C.RESULTS_DIR, 'bt8_prev_wait_quartiles.csv')
KERN_CSV = os.path.join(C.RESULTS_DIR, 'bt8_kernel.csv')
SPLIT_CSV = os.path.join(C.RESULTS_DIR, 'bt8_lag_split.csv')
AR_CSV = os.path.join(C.RESULTS_DIR, 'bt8_ar.csv')

N_Q = 4
N_BINS = 10                 # 'split': deciles of the wait on trial n-k, per mouse
MIN_PER_ARM = 5             # 'split': a decile is used only with >= 5 trials in each arm
N_LAG = 10                  # total-effect lags computed
N_PLOT = 5                  # total-effect lags drawn (Holm over these)
N_JOINT = 5                 # given_since lags
N_PLACEBO = 5
LOG_FLOOR = 0.05            # s, before log (task4 / clock_speed convention)
CONF_BINS = np.arange(0, 12.25, 0.25)
XMAX = 12


def build_confound(t):
    rows = []
    for (grp, m), g in t.groupby(['group', 'mouse']):
        w, r = g.time_waited.values, g.rewarded.values.astype(bool)
        hr, _ = np.histogram(w[r], CONF_BINS)
        ho, _ = np.histogram(w[~r], CONF_BINS)
        n, width = len(w), np.diff(CONF_BINS)
        for i in range(len(CONF_BINS) - 1):
            nb = hr[i] + ho[i]
            rows.append({'group': grp, 'mouse': m, 'lo': CONF_BINS[i],
                         'dens_rew': hr[i] / n / width[i], 'dens_omit': ho[i] / n / width[i],
                         'p_rew': hr[i] / nb if nb >= 10 else np.nan,
                         'mean_rew': w[r].mean(), 'mean_omit': w[~r].mean()})
    df = pd.DataFrame(rows)
    df.to_csv(CONF_CSV, index=False)
    return df


def build_quartiles(t):
    d = t.dropna(subset=['prev_wait', 'prev_rewarded'])
    rows = []
    for (grp, m), g in d.groupby(['group', 'mouse']):
        edges = np.quantile(g.prev_wait, np.linspace(0, 1, N_Q + 1))
        q = np.clip(np.searchsorted(edges, g.prev_wait, side='right') - 1, 0, N_Q - 1)
        for (qq, o), go in g.groupby([q, g.prev_rewarded.astype(int)]):
            rows.append({'group': grp, 'mouse': m, 'q': int(qq), 'prev_rewarded': int(o),
                         'n': len(go), 'wait': go.time_waited.mean(),
                         'prev_wait': go.prev_wait.mean(), 'q_lo': edges[qq],
                         'q_hi': edges[qq + 1]})
    df = pd.DataFrame(rows)
    df.to_csv(QUART_CSV, index=False)
    return df


def build_kernel(h):
    """h: add_history output with the extra wait lags; targets already restricted."""
    def fe_ols(g, xcols):
        g = g.dropna(subset=xcols + ['ly'])
        run = g['dir'] + '|' + g['block_num'].astype(str)
        X = g[xcols].astype(float)
        X = X - X.groupby(run).transform('mean')
        y = g['ly'] - g['ly'].groupby(run).transform('mean')
        return np.linalg.lstsq(X.to_numpy(), y.to_numpy(), rcond=None)[0]

    rows = []
    lags = list(range(1, N_LAG + 1)) + [-k for k in range(1, N_PLACEBO + 1)]
    jl = range(1, N_JOINT + 1)
    jcols = ([f'R{k}' for k in jl] + [f'lw{k}' for k in jl] + [f'pw{k}' for k in jl]
             + ['trial_num'])
    for (grp, m), gm in h.groupby(['group', 'mouse']):
        r = {'group': grp, 'mouse': m}
        for k in lags:                                   # total effect, one lag at a time
            r[f'b{k}'] = fe_ols(gm, [f'R{k}', f'lw{k}', f'pw{k}', 'trial_num'])[0]
        bj = fe_ols(gm, jcols)                           # given the trials since (joint)
        for k in jl:
            r[f'j{k}'] = bj[k - 1]
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(KERN_CSV, index=False)
    return df


def build_lag_split(h):
    """Per mouse and lag: mean wait on trial n after reward vs after omission k trials back,
    matched on the mouse's deciles of the wait on trial n-k (k < 0: future trial, placebo)."""
    rows = []
    for (grp, m), gm in h.groupby(['group', 'mouse']):
        for k in list(range(1, N_PLOT + 1)) + [-j for j in range(1, N_PLACEBO + 1)]:
            g = gm.dropna(subset=[f'R{k}', f'lw{k}'])
            wk = g[f'lw{k}'].to_numpy()
            edges = np.quantile(wk, np.linspace(0, 1, N_BINS + 1))
            b = np.clip(np.searchsorted(edges, wk, side='right') - 1, 0, N_BINS - 1)
            tab = (g.groupby([b, g[f'R{k}'].astype(int).to_numpy()])['time_waited']
                   .agg(['mean', 'size']).unstack())
            size = tab['size'].reindex(columns=[0, 1]).fillna(0)
            ok = (size >= MIN_PER_ARM).all(axis=1)
            mean = tab['mean'].reindex(columns=[0, 1])[ok]
            rows.append({'group': grp, 'mouse': m, 'k': k, 'wait_omit': mean[0].mean(),
                         'wait_rew': mean[1].mean(), 'n_bins': int(ok.sum())})
    df = pd.DataFrame(rows)
    df.to_csv(SPLIT_CSV, index=False)
    return df


def build_ar(t):
    d = t.dropna(subset=['prev_wait', 'prev_rewarded'])
    rows = []
    for (grp, m), g in d.groupby(['group', 'mouse']):
        X = np.column_stack([np.ones(len(g)), g.prev_wait, g.prev_rewarded])
        beta = np.linalg.lstsq(X, g.time_waited.to_numpy(), rcond=None)[0]
        rows.append({'group': grp, 'mouse': m, 'n': len(g), 'b_prev_wait': beta[1],
                     'c_reward_s': beta[2]})
    df = pd.DataFrame(rows)
    df.to_csv(AR_CSV, index=False)
    return df


def run():
    t = C.late_sessions(C.load_trials())
    h = C.add_history(t, n_lag=1)
    G = [h.dir, h.block_num]
    lw = np.log(h.time_waited.clip(lower=LOG_FLOOR))
    pw = pd.Series(C.reward_prob(h.time_waited.to_numpy()), index=h.index)
    for k in list(range(1, N_LAG + 1)) + [-k for k in range(1, N_PLACEBO + 1)]:
        h[f'R{k}'] = h.rewarded.groupby(G).shift(k)      # k < 0: a future trial (placebo)
        h[f'lw{k}'] = lw.groupby(G).shift(k)
        h[f'pw{k}'] = pw.groupby(G).shift(k)
    h['ly'] = lw
    tgt = h[~h.stall]
    print(f'  targets: {len(tgt):,} non-missed, non-stall late trials')
    build_confound(tgt)
    build_quartiles(tgt)
    build_kernel(tgt)
    build_lag_split(tgt)
    build_ar(tgt)
    plot()


def plot():
    conf, quart = pd.read_csv(CONF_CSV), pd.read_csv(QUART_CSV)
    kern, ar = pd.read_csv(KERN_CSV), pd.read_csv(AR_CSV)
    split = pd.read_csv(SPLIT_CSV)
    fig = plt.figure(figsize=(12.6, 6.2))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.3, 1, 0.85, 0.85], wspace=0.45, hspace=0.55,
                          left=0.06, right=0.99, top=0.93, bottom=0.09)
    mids = (CONF_BINS[:-1] + CONF_BINS[1:]) / 2
    print('\n=== NUMBERS (late third) ===')
    for row, grp in enumerate(C.GROUPS):
        name = C.GROUP_NAME[grp]
        axA, axB, axR, axS = (fig.add_subplot(gs[row, i]) for i in range(4))

        # ---- a: the confound
        cf = conf[conf.group == grp]
        piv = {k: cf.pivot(index='mouse', columns='lo', values=k)
               for k in ('dens_rew', 'dens_omit', 'p_rew')}
        dr, do = piv['dens_rew'].mean().values, piv['dens_omit'].mean().values
        for dens, o in ((do, 0), (dr, 1)):
            axA.fill_between(mids, 0, dens, step='mid', color=C.OUTCOME[o], alpha=0.35, lw=0)
            axA.step(mids, dens, where='mid', color=C.OUTCOME[o], lw=1.0)
        pm = cf.groupby('mouse')[['mean_rew', 'mean_omit']].first()
        ytop = max(dr.max(), do.max()) * 1.12
        for o, v in ((0, pm.mean_omit.median()), (1, pm.mean_rew.median())):
            axA.plot([v, v], [0, ytop], color=C.OUTCOME[o], lw=1.0, ls='--')
            axA.text(v, ytop, f'{v:.1f} s', color=C.OUTCOME[o], fontsize=6.5, ha='center',
                     va='bottom')
        axA.set_xlim(0, XMAX)
        axA.set_ylim(0, ytop)
        axA.xaxis.set_major_locator(MultipleLocator(2))
        axA.set_xlabel('wait on trial n−1 (s)')
        axA.set_ylabel('fraction of trials / s')
        ax2 = axA.twinx()
        tt = np.linspace(0, XMAX, 400)
        ax2.plot(tt, C.reward_prob(tt), color=C.GRAND, lw=1.4)
        ax2.plot(mids, piv['p_rew'].mean().values, 'o', ms=2.0, mfc='white', mec=C.GRAND,
                 mew=0.6)
        ax2.set_ylim(0, 1.0)
        ax2.set_ylabel('P(reward)')
        ax2.spines['right'].set_visible(True)
        if row == 0:
            axA.text(0.55, 0.62, 'omitted', transform=axA.transAxes, color=C.OUTCOME[0],
                     fontsize=7)
            axA.text(0.55, 0.12, 'rewarded', transform=axA.transAxes, color=C.OUTCOME[1],
                     fontsize=7)
        axA.text(0.0, 1.13, name, transform=axA.transAxes, fontsize=9, fontweight='bold',
                 color=C.GROUP_COL[grp], ha='left', va='bottom')
        _, p, n = C.paired_wilcoxon(pm.mean_rew, pm.mean_omit)
        print(f'{name} a: mean wait of rewarded trials {pm.mean_rew.median():.2f} s vs omitted '
              f'{pm.mean_omit.median():.2f} s (median of {n} mice), rewarded longer in '
              f'{int((pm.mean_rew > pm.mean_omit).sum())}/{n}, p = {p:.2g}')

        # ---- b: matched on the previous wait
        qd = quart[quart.group == grp]
        arm = {o: qd[qd.prev_rewarded == o].pivot(index='mouse', columns='q', values='wait')
               for o in (0, 1)}
        qs = np.arange(N_Q)
        pq = C.holm([C.paired_wilcoxon(arm[0][q], arm[1][q])[1] for q in qs])
        for o in (0, 1):
            mu = arm[o].mean()
            se = arm[o].std(ddof=1) / np.sqrt(arm[o].notna().sum())
            axB.fill_between(qs, mu - se, mu + se, color=C.OUTCOME[o], alpha=0.2, lw=0)
            axB.plot(qs, mu, '-o', color=C.OUTCOME[o], lw=1.6, ms=4)
        topb = float(max(arm[0].mean().max(), arm[1].mean().max()))
        for q, pa in zip(qs, pq):
            axB.text(q, topb * 1.1, C.stars(pa), ha='center', va='bottom', fontsize=7.5)
        edges = qd.groupby('q')[['q_lo', 'q_hi']].median()
        axB.set_xticks(qs)
        axB.set_xticklabels([f'Q{q + 1}\n{edges.loc[q, "q_lo"]:.1f}–{edges.loc[q, "q_hi"]:.1f} s'
                             if q < N_Q - 1 else f'Q{q + 1}\n> {edges.loc[q, "q_lo"]:.1f} s'
                             for q in qs], fontsize=6.8)
        axB.set_xlim(-0.4, N_Q - 0.6)
        axB.set_ylim(0, topb * 1.3)
        axB.set_xlabel('wait on trial n−1 (quartile)')
        axB.set_ylabel('wait on trial n (s)')
        if row == 0:
            axB.text(0.98, 0.17, C.OUTCOME_LAB[0], transform=axB.transAxes, color=C.OUTCOME[0],
                     fontsize=7, ha='right')
            axB.text(0.98, 0.07, C.OUTCOME_LAB[1], transform=axB.transAxes, color=C.OUTCOME[1],
                     fontsize=7, ha='right')
        for q in qs:
            dlt = arm[1][q] - arm[0][q]
            print(f'{name} b Q{q + 1} (prev {edges.loc[q, "q_lo"]:.2f}-{edges.loc[q, "q_hi"]:.2f} s):'
                  f' after omission {arm[0][q].mean():.2f} s, after reward {arm[1][q].mean():.2f} s;'
                  f' shorter after reward in {int((dlt < 0).sum())}/{int(dlt.notna().sum())} mice,'
                  f' Holm p = {pq[q]:.2g}')

        # ---- d: the wait after reward vs omission k back, matched on the wait on n-k (deciles)
        lags = np.arange(1, N_PLOT + 1)
        sp = split[split.group == grp]
        arm = {0: sp.pivot(index='mouse', columns='k', values='wait_omit'),
               1: sp.pivot(index='mouse', columns='k', values='wait_rew')}
        for o in (0, 1):
            mu = arm[o][lags].mean()
            se = arm[o][lags].std(ddof=1) / np.sqrt(arm[o][lags].notna().sum())
            axS.fill_between(lags, mu - se, mu + se, color=C.OUTCOME[o], alpha=0.2, lw=0)
            axS.plot(lags, mu, '-o', color=C.OUTCOME[o], lw=1.6, ms=4)
        pc = C.holm([C.paired_wilcoxon(arm[0][k], arm[1][k])[1] for k in lags])
        topc = float(max(arm[0][lags].mean().max(), arm[1][lags].mean().max()))
        for k, pa in zip(lags, pc):
            if pa < 0.05:
                axS.text(k, topc * 1.1, C.stars(pa), ha='center', va='bottom', fontsize=7.5)
        axS.set_ylim(0, topc * 1.3)
        axS.set_xlabel('outcome on trial')
        axS.set_ylabel('wait on trial n (s)')
        if row == 0:
            axS.text(0.98, 0.17, 'omission', transform=axS.transAxes, color=C.OUTCOME[0],
                     fontsize=7, ha='right')
            axS.text(0.98, 0.07, 'reward', transform=axS.transAxes, color=C.OUTCOME[1],
                     fontsize=7, ha='right')
        for k, pa in zip(lags, pc):
            d_ = arm[1][k] - arm[0][k]
            print(f'{name} d n-{k}: after omission {arm[0][k].mean():.2f} s, after reward '
                  f'{arm[1][k].mean():.2f} s, gap {d_.mean():+.2f} s '
                  f'({100 * (arm[1][k] / arm[0][k] - 1).mean():+.1f} %), reward shorter in '
                  f'{int((d_ < 0).sum())}/{int(d_.notna().sum())} mice, Holm p = {pa:.2g}')
        pl = [C.paired_wilcoxon(arm[0][-k], arm[1][-k])[1] for k in range(1, N_PLACEBO + 1)]
        print(f'{name} d placebo (future outcome): ' + ', '.join(
            f'n+{k} gap {(arm[1][-k] - arm[0][-k]).mean():+.2f} s (p = {p_:.2g})'
            for k, p_ in zip(range(1, N_PLACEBO + 1), pl)))

        # ---- c: regression per lag (total effect), % change of the wait
        kd = kern[kern.group == grp].set_index('mouse')
        pct = 100 * (np.exp(kd[[f'b{k}' for k in lags]]) - 1)
        pct.columns = lags
        axR.axhline(0, color=C.NLIGHT, lw=0.8, zorder=0)
        for _, r in pct.iterrows():
            axR.plot(lags, r.values, '-', color=C.tint(C.GROUP_COL[grp], 0.5), lw=0.7, zorder=2)
        axR.plot(lags, pct.mean().values, '-o', color=C.GROUP_COL[grp], lw=2.0, ms=4.5, zorder=5)
        pd_ = C.holm([C.one_sample_wilcoxon(kd[f'b{k}'])[1] for k in lags])
        ytk = float(pct.to_numpy().max())
        for k, pa in zip(lags, pd_):
            if pa < 0.05:
                axR.text(k, ytk + 4, C.stars(pa), ha='center', va='bottom', fontsize=7.5)
        axR.set_ylim(top=ytk + 16)
        axR.set_xlabel('reward on trial')
        axR.set_ylabel('change in wait (%)')
        for ax in (axS, axR):
            ax.set_xticks(lags)
            ax.set_xticklabels([f'n−{k}' for k in lags])
            ax.set_xlim(0.5, N_PLOT + 0.5)
        for lab, pr, n_ in (('c regression per lag (total, plotted)', 'b', N_LAG),
                            ('[not drawn] joint model, given the trials since', 'j', N_JOINT)):
            ph = C.holm([C.one_sample_wilcoxon(kd[f'{pr}{k}'])[1] for k in range(1, n_ + 1)])
            print(f'{name} {lab}: ' + '; '.join(
                f'n-{k} {(100 * (np.exp(kd[f"{pr}{k}"]) - 1)).mean():+.1f} % '   # = plotted mean
                f'({int((kd[f"{pr}{k}"] < 0).sum())}/{len(kd)} < 0, Holm p = {ph[k - 1]:.2g})'
                for k in range(1, n_ + 1)))
        pp = [C.one_sample_wilcoxon(kd[f'b{-k}'])[1] for k in range(1, N_PLACEBO + 1)]
        print(f'{name} c placebo (future outcome): ' + ', '.join(
            f'n+{k} {(100 * (np.exp(kd[f"b{-k}"]) - 1)).mean():+.1f} % (p = {p_:.2g})'
            for k, p_ in zip(range(1, N_PLACEBO + 1), pp)))
        if row == 0:
            for ax, L in ((axA, 'a'), (axB, 'b'), (axR, 'c'), (axS, 'd')):
                C.panel(ax, L, offset=(-34, 14))

        a = ar[ar.group == grp]
        _, p, n = C.one_sample_wilcoxon(a.c_reward_s)
        print(f'{name} AR(1): omission lengthens the next wait by {-a.c_reward_s.mean() * 1000:+.0f} ms'
              f' (mean; median {-a.c_reward_s.median() * 1000:+.0f}), reward shorter in '
              f'{int((a.c_reward_s < 0).sum())}/{n} mice, p = {p:.2g}; '
              + ', '.join(f'{r.mouse} {-r.c_reward_s * 1000:+.0f}' for r in a.itertuples()))
    C.save(fig, 'bt8_reward_effect')


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'run'
    run() if mode == 'run' else plot()
