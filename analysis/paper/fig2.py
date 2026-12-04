#!/usr/bin/env python3
"""Figure 2 | The wait varies from trial to trial, and the last outcome shortens the next one.

Built in Rebekah's talk order: the wait varies trial to trial (bt6), and the last outcome shortens the next wait
(B2, bt8). B3 (scalar timing) was dropped on 2026-12-02: a slope near 1 does not separate timing from a memoryless
lick at a varying rate, and its cells rest on the GLM-HMM states, which the paper does not use.
Late sessions = each mouse's last third; misses and task-program stall
trials excluded (stall trials stay in the history, as in bt_common). 33 mice (15 Short, 18 Long).

Row 1  a  one late session per cohort, every trial's wait against trial number; color = previous outcome, open
          ring = >= 1 background restart, triangles = above the axis (97th percentile of the session); line =
          centered 100-trial running median (bt6 b; same example sessions).
Row 2  b  wait distribution, log axis: per-mouse densities (thin) and their average (heavy); triangles = cohort
          mean wait (mean of per-mouse means, = Fig 1h) (bt6 a).
       c  autocorrelation of log wait within runs, lags 1-20, mean +- SEM across mice; band = 2.5-97.5 % of the
          across-mouse mean after shuffling trial order within runs (bt6 c).
Rows 3-4  d-g Short, h-k Long (bt8 a-d):
       d/h  the confound: waits of trial n-1 split by its own outcome (mean density across mice), with p(t) and
            the empirical P(reward | wait bin) (circles); dashed = median across mice of the per-mouse mean.
       e/i  wait on trial n after omission vs after reward, within quartiles of the previous wait (each mouse's
            own quartiles); mean +- SEM across mice; stars = paired Wilcoxon across mice, Holm over quartiles.
       f/j  change in the wait after a reward k trials back (per-mouse OLS with run fixed effects, given the wait
            on n-k and its p(w)); thin = mice, heavy = mean; stars = one-sample Wilcoxon, Holm over 5 lags.
       g/k  the same in seconds: wait on trial n after omission vs reward k back, matched on deciles of the
            wait on n-k; mean +- SEM across mice; stars = paired Wilcoxon, Holm over 5 lags.

Numbers come from the caches written by analysis/behavior_talk/bt6_wait_variability.py and bt8_reward_effect.py
(rerun those first when the data change). Source data -> <data>/paper/source_data/.

Run:  python analysis/paper/fig2.py     -> <data>/paper/figures/fig2.png   (<data>/paper = paper_style.OUT, shared with cheerios)
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import paper_style as S
from paper_style import C

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "behavior_talk"))
import bt_common as B                    # noqa: E402  (stats helpers, outcome colors)
import bt6_wait_variability as B6        # noqa: E402  (cache paths and constants)
import bt8_reward_effect as B8           # noqa: E402

H_MM = 208.0
OUT_COL = S.OUTCOME
OUT_LAB = {0: "after omission", 1: "after reward"}


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
def axmm(fig, x, y, w, h):
    return fig.add_axes([x / 183.0, y / H_MM, w / 183.0, h / H_MM])


def letter_mm(fig, s, x, y):
    fig.text(x / 183.0, y / H_MM, s, fontsize=8, fontweight="bold", ha="left", va="top")


def tint(color, f):
    r, g, b = plt.matplotlib.colors.to_rgb(color)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def star_text(ax, x, y, p, **kw):
    s = C.stars(p)
    ax.text(x, y, s, ha="center", va="bottom", fontsize=S.STAR_PT, color=S.INK, **kw)


def lag_axis(ax, lags):
    ax.set_xticks(lags)
    ax.set_xticklabels([f"n−{k}" for k in lags])
    ax.set_xlim(0.5, lags[-1] + 0.5)


# --------------------------------------------------------------------------------------------
# a: example sessions
# --------------------------------------------------------------------------------------------
def example_panel(ax, g, ex):
    d = ex[ex["ex_group"] == g]
    wv = d["time_waited"].to_numpy(float)
    tn = d["session_trial_num"].to_numpy()
    prev, rs = d["prev_rewarded"].to_numpy(), d["restart"].to_numpy(bool)
    ycap = float(np.ceil(np.nanpercentile(wv, 97)))
    clip = wv > ycap
    wc = np.minimum(wv, ycap)
    for o in (0, 1):
        m = (prev == o) & ~clip
        ax.plot(tn[m & ~rs], wc[m & ~rs], "o", ms=1.7, mfc=OUT_COL[o], mec="none", alpha=0.85, zorder=3)
        ax.plot(tn[m & rs], wc[m & rs], "o", ms=2.0, mfc="white", mec=OUT_COL[o], mew=0.5, alpha=0.9, zorder=3)
        m = (prev == o) & clip
        ax.plot(tn[m], wc[m], "^", ms=2.2, mfc=OUT_COL[o], mec="none", zorder=3, clip_on=False)
    m0 = np.isnan(prev.astype(float))
    ax.plot(tn[m0], wc[m0], "o", ms=1.7, mfc=S.LIGHT, mec="none", zorder=2)
    med = pd.Series(wv).rolling(B.R2M_WINDOW, center=True, min_periods=B.R2M_MIN).median()
    ax.plot(tn, med.to_numpy(), color=S.INK, lw=S.SUMMARY_LW, zorder=5)
    ax.set_ylim(0, ycap)
    ax.set_xlim(-5, tn.max() + 5)
    ax.xaxis.set_major_locator(plt.MultipleLocator(100))
    ax.set_xlabel("trial")
    ax.text(0.0, 1.03, S.GROUP_NAME[g], transform=ax.transAxes, ha="left", va="bottom", fontsize=7,
            fontweight="bold", color=S.GROUP[g])
    return d.assign(running_median=med.to_numpy())


def example_legend(fig, y):
    h = [Line2D([], [], ls="none", marker="o", ms=2.6, mfc=OUT_COL[1], mec="none"),
         Line2D([], [], ls="none", marker="o", ms=2.6, mfc=OUT_COL[0], mec="none"),
         Line2D([], [], ls="none", marker="o", ms=2.8, mfc="white", mec=S.GRAY, mew=0.6),
         Line2D([], [], ls="none", marker="^", ms=2.8, mfc=S.GRAY, mec="none"),
         Line2D([], [], color=S.INK, lw=S.SUMMARY_LW)]
    lab = ["after reward", "after omission", "background restart", "above the axis", "running median"]
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, y / H_MM), ncol=5, frameon=False, fontsize=6,
               handlelength=1.4, handletextpad=0.4, columnspacing=1.6, borderaxespad=0)


# --------------------------------------------------------------------------------------------
# b, c: distribution and autocorrelation
# --------------------------------------------------------------------------------------------
def density_panel(ax, dens, fr):
    x = 10 ** dens["log10_wait"]
    ymax = 0
    for g in C.GROUP_ORDER:
        cols = [c for c in dens.columns if c.startswith(g + "|")]
        for c in cols:
            ax.plot(x, dens[c], color=tint(S.GROUP[g], 0.6), lw=0.4, zorder=2)
        ax.plot(x, dens[cols].mean(axis=1), color=S.GROUP[g], lw=S.SUMMARY_LW, zorder=5)
        ymax = max(ymax, float(dens[cols].to_numpy().max()))
    for g in C.GROUP_ORDER:
        mw = float(fr.loc[fr["group"] == g, "mean"].mean())
        ax.plot([mw], [1.07 * ymax], "v", ms=3.4, color=S.GROUP[g], mec=S.INK, mew=0.4, clip_on=False, zorder=6)
    ax.set_xscale("log")
    ax.set_xlim(B6.FLOOR, B.MAX_WAIT)
    ax.set_xticks([0.01, 0.1, 1, 10])
    ax.set_xticklabels(["0.01", "0.1", "1", "10"])
    ax.minorticks_off()
    ax.set_ylim(0, 1.12 * ymax)
    ax.set_yticks(np.arange(0, ymax + 1e-9, 0.4))
    ax.set_xlabel("wait (s)")
    ax.set_ylabel("density")
    for i, g in enumerate(C.GROUP_ORDER):
        ax.text(0.03, 0.97 - 0.11 * i, S.GROUP_NAME[g], transform=ax.transAxes, color=S.GROUP[g], fontsize=6,
                ha="left", va="top", fontweight="bold")


def autocorr_panel(ax, ac, nl):
    ax.axhline(0, color=S.LIGHT, lw=0.6, zorder=0)
    lo_all, hi_all, rows = [], [], []
    for g in C.GROUP_ORDER:
        piv = ac[ac["group"] == g].pivot(index="lag", columns="mouse", values="r")
        mu, se = piv.mean(1), piv.std(1, ddof=1) / np.sqrt(piv.shape[1])
        nm = nl[nl["group"] == g].groupby(["shuffle", "lag"])["r"].mean().unstack()
        lo, hi = nm.quantile(0.025), nm.quantile(0.975)
        lo_all.append(lo.min())
        hi_all.append((mu + se).max())
        ax.fill_between(lo.index, lo, hi, color=tint(S.GROUP[g], 0.8), lw=0, zorder=1)
        ax.fill_between(mu.index, mu - se, mu + se, color=S.GROUP[g], alpha=0.25, lw=0, zorder=2)
        ax.plot(mu.index, mu, "-", color=S.GROUP[g], lw=S.SUMMARY_LW, zorder=3)          # 20 lags: no dots
        rows.append(pd.DataFrame(dict(group=g, lag=mu.index, mean=mu.values, sem=se.values,
                                      shuffle_lo=lo.reindex(mu.index).values, shuffle_hi=hi.reindex(mu.index).values)))
    ax.text(B6.MAX_LAG, min(lo_all) - 0.004, "shuffled", ha="right", va="top", fontsize=5.6, color=S.GRAY)
    ax.set_xlim(0.5, B6.MAX_LAG + 0.5)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_ylim(min(-0.03, min(lo_all) - 0.025), max(hi_all) * 1.12)
    ax.set_xlabel("lag (trials)")
    ax.set_ylabel("autocorrelation of log wait")
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------------------------
# d-k: the last outcome shortens the next wait (bt8 a-d)
# --------------------------------------------------------------------------------------------
def confound_panel(ax, g, conf, labels):
    mids = (B8.CONF_BINS[:-1] + B8.CONF_BINS[1:]) / 2
    cf = conf[conf["group"] == g]
    piv = {k: cf.pivot(index="mouse", columns="lo", values=k) for k in ("dens_rew", "dens_omit", "p_rew")}
    dr, do = piv["dens_rew"].mean().values, piv["dens_omit"].mean().values
    for dens, o in ((do, 0), (dr, 1)):
        ax.fill_between(mids, 0, dens, step="mid", color=OUT_COL[o], alpha=0.3, lw=0)
        ax.step(mids, dens, where="mid", color=OUT_COL[o], lw=0.7)
    pm = cf.groupby("mouse")[["mean_rew", "mean_omit"]].first()
    ytop = max(dr.max(), do.max()) * 1.12
    for o, v in ((0, pm["mean_omit"].median()), (1, pm["mean_rew"].median())):
        ax.plot([v, v], [0, ytop], color=OUT_COL[o], lw=0.7, ls=(0, (3, 2)))
        ax.text(v, ytop, f"{v:.1f} s", color=OUT_COL[o], fontsize=5.6, ha="center", va="bottom")
    ax.set_xlim(0, B8.XMAX)
    ax.set_xticks([0, 4, 8, 12])
    ax.set_ylim(0, ytop)
    ax.yaxis.set_major_locator(plt.MaxNLocator(3))
    ax.set_xlabel("wait on trial n−1 (s)")
    ax.set_ylabel("fraction of trials / s")
    ax2 = ax.twinx()
    tt = np.linspace(0, B8.XMAX, 400)
    ax2.plot(tt, C.reward_prob(tt), color=S.INK, lw=1.0)
    ax2.plot(mids, piv["p_rew"].mean().values, "o", ms=1.4, mfc="white", mec=S.INK, mew=0.4)
    ax2.set_ylim(0, 1.0)
    ax2.set_yticks([0, 0.5, 1])
    ax2.set_yticklabels(["0", "0.5", "1"])
    ax2.set_ylabel("P(reward)")
    ax2.spines["right"].set_visible(True)
    if labels:
        ax.text(0.5, 0.6, "omitted", transform=ax.transAxes, color=OUT_COL[0], fontsize=6)
        ax.text(0.5, 0.13, "rewarded", transform=ax.transAxes, color=OUT_COL[1], fontsize=6)
    return pd.DataFrame(dict(group=g, wait_bin_mid=mids, dens_omitted=do, dens_rewarded=dr,
                             p_reward_empirical=piv["p_rew"].mean().values))


def quartile_panel(ax, g, quart, labels):
    qd = quart[quart["group"] == g]
    arm = {o: qd[qd["prev_rewarded"] == o].pivot(index="mouse", columns="q", values="wait") for o in (0, 1)}
    qs = np.arange(B8.N_Q)
    pq = B.holm([B.paired_wilcoxon(arm[0][q], arm[1][q])[1] for q in qs])
    for o in (0, 1):
        mu = arm[o].mean()
        se = arm[o].std(ddof=1) / np.sqrt(arm[o].notna().sum())
        ax.fill_between(qs, mu - se, mu + se, color=OUT_COL[o], alpha=0.2, lw=0)
        ax.plot(qs, mu, "-o", color=OUT_COL[o], lw=S.SUMMARY_LW, **S.DOT)
    top = float(max(arm[0].mean().max(), arm[1].mean().max()))
    for q, pa in zip(qs, pq):
        star_text(ax, q, top * 1.12, pa)
    edges = qd.groupby("q")[["q_lo", "q_hi"]].median()
    ax.set_xticks(qs)
    ax.set_xticklabels([f"{edges.loc[q, 'q_lo']:.1f}–{edges.loc[q, 'q_hi']:.1f}" if q < B8.N_Q - 1
                        else f"> {edges.loc[q, 'q_lo']:.1f}" for q in qs], fontsize=5.4)
    ax.set_xlim(-0.4, B8.N_Q - 0.6)
    ax.set_ylim(0, top * 1.32)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4, steps=[1, 2, 4, 5, 10]))
    ax.set_xlabel("wait on trial n−1 (s, quartile)")
    ax.set_ylabel("wait on trial n (s)")
    if labels:
        ax.text(0.98, 0.2, OUT_LAB[0], transform=ax.transAxes, color=OUT_COL[0], fontsize=6, ha="right")
        ax.text(0.98, 0.08, OUT_LAB[1], transform=ax.transAxes, color=OUT_COL[1], fontsize=6, ha="right")
    return pd.DataFrame(dict(group=g, quartile=qs + 1, after_omission=arm[0].mean().values,
                             after_reward=arm[1].mean().values, holm_p=pq))


def kernel_panel(ax, g, kern):
    lags = np.arange(1, B8.N_PLOT + 1)
    kd = kern[kern["group"] == g].set_index("mouse")
    pct = 100 * (np.exp(kd[[f"b{k}" for k in lags]]) - 1)
    pct.columns = lags
    ax.axhline(0, color=S.LIGHT, lw=0.6, zorder=0)
    for _, r in pct.iterrows():
        ax.plot(lags, r.values, "-", color=tint(S.GROUP[g], 0.5), lw=0.45, zorder=2)
    ax.plot(lags, pct.mean().values, "-o", color=S.GROUP[g], lw=S.SUMMARY_LW, zorder=5, **S.DOT)
    pk = B.holm([B.one_sample_wilcoxon(kd[f"b{k}"])[1] for k in lags])
    ytk = float(pct.to_numpy().max())
    for k, pa in zip(lags, pk):
        if pa < 0.05:
            star_text(ax, k, ytk + 4, pa)
    ax.set_ylim(top=ytk + 16)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4, steps=[1, 2, 4, 5, 10]))
    lag_axis(ax, lags)
    ax.set_xlabel("reward on trial")
    ax.set_ylabel("change in wait (%)")
    return pd.DataFrame(dict(group=g, lag=lags, mean_pct=pct.mean().values, holm_p=pk))


def split_panel(ax, g, split, labels):
    lags = np.arange(1, B8.N_PLOT + 1)
    sp = split[split["group"] == g]
    arm = {0: sp.pivot(index="mouse", columns="k", values="wait_omit"),
           1: sp.pivot(index="mouse", columns="k", values="wait_rew")}
    for o in (0, 1):
        mu = arm[o][lags].mean()
        se = arm[o][lags].std(ddof=1) / np.sqrt(arm[o][lags].notna().sum())
        ax.fill_between(lags, mu - se, mu + se, color=OUT_COL[o], alpha=0.2, lw=0)
        ax.plot(lags, mu, "-o", color=OUT_COL[o], lw=S.SUMMARY_LW, **S.DOT)
    pc = B.holm([B.paired_wilcoxon(arm[0][k], arm[1][k])[1] for k in lags])
    top = float(max(arm[0][lags].mean().max(), arm[1][lags].mean().max()))
    for k, pa in zip(lags, pc):
        if pa < 0.05:
            star_text(ax, k, top * 1.12, pa)
    ax.set_ylim(0, top * 1.32)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4, steps=[1, 2, 4, 5, 10]))
    lag_axis(ax, lags)
    ax.set_xlabel("outcome on trial")
    ax.set_ylabel("wait on trial n (s)")
    if labels:
        ax.text(0.98, 0.2, "omission", transform=ax.transAxes, color=OUT_COL[0], fontsize=6, ha="right")
        ax.text(0.98, 0.08, "reward", transform=ax.transAxes, color=OUT_COL[1], fontsize=6, ha="right")
    return pd.DataFrame(dict(group=g, lag=lags, after_omission=arm[0][lags].mean().values,
                             after_reward=arm[1][lags].mean().values, holm_p=pc))


# --------------------------------------------------------------------------------------------
def main():
    S.use()
    ex, dens, fr = pd.read_csv(B6.EX_CSV), pd.read_csv(B6.DENS_CSV), pd.read_csv(B6.FRAC_CSV)
    ac, nl = pd.read_csv(B6.AC_CSV), pd.read_csv(B6.AC_NULL_CSV)
    conf, quart = pd.read_csv(B8.CONF_CSV), pd.read_csv(B8.QUART_CSV)
    kern, split = pd.read_csv(B8.KERN_CSV), pd.read_csv(B8.SPLIT_CSV)
    print(f"mice: {kern.groupby('group')['mouse'].nunique().to_dict()} (bt8)")

    fig = plt.figure(figsize=(S.W_IN, H_MM / 25.4))
    top = H_MM - 2

    # row 1: example sessions, with one key above
    example_legend(fig, top)
    y1, h1 = top - 39, 30
    src_a = []
    for i, (g, x, w) in enumerate((("s", 13, 80), ("l", 102, 79))):
        ax = axmm(fig, x, y1, w, h1)
        src_a.append(example_panel(ax, g, ex))
        if i == 0:
            ax.set_ylabel("wait (s)")
    letter_mm(fig, "a", 1, y1 + h1 + 6)

    # row 2: distribution, autocorrelation
    y2, h2 = y1 - 50, 36
    density_panel(axmm(fig, 13, y2, 62, h2), dens, fr)
    src_c = autocorr_panel(axmm(fig, 101, y2, 80, h2), ac, nl)
    for s, x in (("b", 1), ("c", 89)):
        letter_mm(fig, s, x, y2 + h2 + 4)

    # rows 3-4: the last outcome (Short d-g, Long h-k)
    h3 = 33
    xs = [(13, 34), (71, 31), (115, 28), (156, 25)]
    src_e = {k: [] for k in "defg"}
    for r, g in enumerate(C.GROUP_ORDER):
        y = y2 - 54 - r * 55
        axes = [axmm(fig, x, y, w, h3) for x, w in xs]
        first = (r == 0)
        src_e["d"].append(confound_panel(axes[0], g, conf, first))
        src_e["e"].append(quartile_panel(axes[1], g, quart, first))
        src_e["f"].append(kernel_panel(axes[2], g, kern))
        src_e["g"].append(split_panel(axes[3], g, split, first))
        axes[0].text(-0.3, 1.2, S.GROUP_NAME[g], transform=axes[0].transAxes, ha="left", va="bottom", fontsize=7,
                     fontweight="bold", color=S.GROUP[g])
        for s, (x, _) in zip("defg" if first else "hijk", xs):
            letter_mm(fig, s, x - 12, y + h3 + 4)
    S.save(fig, "fig2")

    S.source("fig2_a_example_sessions", pd.concat(src_a, ignore_index=True))
    S.source("fig2_b_wait_density", dens)
    S.source("fig2_c_autocorr", src_c)
    for k, name in zip("defg", ("confound", "prev_wait_quartiles", "reward_kernel", "lag_split")):
        S.source(f"fig2_{k}{chr(ord(k) + 4)}_{name}", pd.concat(src_e[k], ignore_index=True))


if __name__ == "__main__":
    main()
