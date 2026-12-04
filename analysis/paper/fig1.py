#!/usr/bin/env python3
"""Figure 1 | Mice learn the task, and a longer background makes them wait longer, as reward-rate
maximizing predicts.

Row 1  a  the rig: Rebekah's drawing, placed from <data>/paper/assets/fig1_rig.png (an empty slot until it exists)
       b  one trial per cohort, to scale (fig1_task.panel_trial)
       c  top: P(reward) vs wait, the same for both cohorts (fig1_task.panel_prob); bottom: the reward rate
          it gives at each cohort's drawn background, peak marked (fig1_task.panel_rate)
Row 2  d-g  learning: background restarts per trial, reward rate, CV of the wait (completed trials), misses.
            top: per mouse, mean over the first 5 sessions ("early") vs the last third ("late"). Thin lines =
            mice; black cross beside each column = mean +- 95% CI across mice. Stars: per-group LMM,
            metric ~ phase, mouse random intercept + slope (analysis/fig1/task2_stats.py).
            bottom: across training, each mouse's 5-session centered rolling mean, then mean +- SEM across
            mice, at sessions with >= 5 mice (as task2_learning_curves.py); gray = the first 5 sessions.
Row 3  h  wait per mouse, last third of sessions, completed trials (misses excluded); Short vs Long.
          Half-violin = KDE of the per-mouse values; dots = mice; black cross = mean +- 95% CI; Mann-Whitney U.
       i  the same per-mouse wait in each fifth of each mouse's own sessions; mean +- SEM across mice;
          Mann-Whitney per fifth.
       j  reward rate vs wait at each mouse's experienced background (late third, restarts included),
          one curve per mouse; open circle = the mouse's mean wait on its own curve; triangle = mean over
          mice of each mouse's rate-maximizing wait.

Numbers come from the analysis caches in results/ (task2_session_metrics.csv, task2_lmm_phase_pergroup.csv,
group_wait_*.csv), written by analysis/fig1/task2_learning_curves.py, task2_stats.py and
group_difference.py: rerun those first when the data change. Source data per panel -> <data>/paper/source_data/.

Run:  python analysis/paper/fig1.py     -> <data>/paper/figures/fig1.png   (<data>/paper = paper_style.OUT, shared with cheerios)
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy import stats

import paper_style as S
from paper_style import C
import fig1_task as T
from task2_learning_curves import MIN_MICE_CURVE, N_EARLY, PER_SESSION_CSV, early_late_table, smoothed_by_mouse
from group_difference import experienced_bg

RIG_PNG = os.path.join(S.OUT, "assets", "fig1_rig.png")
H_MM = 180.0

# (session-metric column, y label, scale, row name in task2_lmm_phase_pergroup.csv)
LEARN = [("bg_violation", "background restarts per trial", 1, "BG-violation rate"),
         ("reward_rate", "reward rate (µl/s)", 1, "Reward rate"),
         ("cv_wait", "CV of the wait", 1, "CV of time waited"),
         ("miss_rate", "misses (% of trials)", 100, "Miss-trial rate")]
POS = {"s": (0.0, 1.0), "l": (2.0, 3.0)}      # early / late x positions per cohort


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
def axmm(fig, x, y, w, h):
    """Axes from millimetres (left, bottom, width, height) on the 183 mm page."""
    return fig.add_axes([x / 183.0, y / H_MM, w / 183.0, h / H_MM])


def letter_mm(fig, s, x, y):
    """Bold panel letter, top-left corner at (x, y) mm."""
    fig.text(x / 183.0, y / H_MM, s, fontsize=8, fontweight="bold", ha="left", va="top")


def shared_ylabel(fig, axes, text, pad=0.012):
    """One y label for a column of stacked axes: left of their widest tick labels, centered on the column."""
    r = fig.canvas.get_renderer()
    x0 = min(ax.yaxis.get_tightbbox(r).x0 for ax in axes)
    inv = fig.transFigure.inverted()
    x = inv.transform((x0, 0))[0] - pad
    y = (axes[0].get_position().y1 + axes[-1].get_position().y0) / 2
    fig.text(x, y, text, rotation=90, ha="right", va="center", fontsize=6.5)


def tint(color, f):
    r, g, b = plt.matplotlib.colors.to_rgb(color)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def ci95(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def bracket(ax, x0, x1, y, p, tick):
    """Flat bracket + stars (S.bracket); asterisks sit high in their line, so they are pulled down onto it."""
    s = C.stars(p)
    S.bracket(ax, x0, x1, y, s, dy=0.15 * tick if s == "n.s." else -0.45 * tick)


def cohort_ticks(ax, positions, y=-0.2):
    for g, (a, b) in positions.items():
        ax.text((a + b) / 2, y, S.GROUP_NAME[g], transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=6.5, color=S.GROUP[g], fontweight="bold")


def late_keys(sm):
    """(mouse, session) of each mouse's last third of sessions, as C.late_sessions picks them."""
    rows = []
    for m, d in sm.groupby("mouse"):
        sess = np.sort(d["session"].unique())
        rows += [(m, s) for s in sess[-int(np.ceil(len(sess) / 3)):]]
    return pd.DataFrame(rows, columns=["mouse", "session"])


# --------------------------------------------------------------------------------------------
# a: the rig drawing
# --------------------------------------------------------------------------------------------
def rig_slot(ax):
    ax.axis("off")
    if os.path.exists(RIG_PNG):
        ax.imshow(plt.imread(RIG_PNG))
        ax.set_aspect("equal", anchor="C")
        return
    ax.add_patch(FancyBboxPatch((0.04, 0.04), 0.92, 0.92, boxstyle="round,pad=0,rounding_size=0.04",
                                transform=ax.transAxes, fc="none", ec=S.LIGHT, lw=0.8, ls=(0, (3, 2))))
    ax.text(0.5, 0.5, "rig drawing", transform=ax.transAxes, ha="center", va="center", fontsize=6.5,
            color=S.GRAY)


# --------------------------------------------------------------------------------------------
# d-g: learning
# --------------------------------------------------------------------------------------------
def learning_panel(ax, sm, key, scale, pvals):
    el = early_late_table(sm, key)
    el[["early", "late"]] *= scale
    top = np.nanmax(el[["early", "late"]].values)
    for g in C.GROUP_ORDER:
        sub = el[el["group"] == g].dropna(subset=["early", "late"])
        pe, pl = POS[g]
        col = S.GROUP[g]
        for e, l in zip(sub["early"], sub["late"]):
            ax.plot([pe, pl], [e, l], color=tint(col, 0.55), lw=0.45, zorder=1)
        ax.plot([pe] * len(sub), sub["early"], "o", ms=2.0, mfc=col, mec="white", mew=0.2, zorder=2)
        ax.plot([pl] * len(sub), sub["late"], "o", ms=2.0, mfc=col, mec="white", mew=0.2, zorder=2)
        # mean +- 95% CI across mice: a black cross outside each column, as in Figure 5m
        for x, v in ((pe - 0.2, sub["early"]), (pl + 0.2, sub["late"])):
            m, h = ci95(v)
            S.cross(ax, x, m, m - h, m + h)
        bracket(ax, pe, pl, top * 1.1, pvals[g], top * 0.035)
    ax.set_xlim(-0.45, 3.45)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["early", "late"] * 2)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.spines["bottom"].set_visible(False)
    cohort_ticks(ax, POS, y=-0.13)
    lo = 0 if key in ("bg_violation", "miss_rate") else None
    ax.set_ylim(bottom=lo, top=top * 1.22)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4, steps=[1, 2, 4, 5, 10]))
    return el.assign(metric=key)


def curve_panel(ax, sm, key, scale, xmax, label):
    """Each mouse's SMOOTH-session rolling mean, then mean +- SEM across mice (sessions with >= MIN_MICE_CURVE
    mice); first N_EARLY sessions shaded. Sessions are counted from 1."""
    ax.axvspan(0.5, N_EARLY + 0.5, color="0.92", lw=0, zorder=0)
    rows = []
    for g in C.GROUP_ORDER:
        piv = smoothed_by_mouse(sm[sm["group"] == g], key) * scale
        n = piv.notna().sum(1)
        mu = piv.mean(1).where(n >= MIN_MICE_CURVE)
        se = (piv.std(1, ddof=1) / np.sqrt(n)).where(n >= MIN_MICE_CURVE)
        x = mu.index + 1
        ax.fill_between(x, mu - se, mu + se, color=S.GROUP[g], alpha=0.25, lw=0, zorder=1)
        ax.plot(x, mu, color=S.GROUP[g], lw=S.SUMMARY_LW, zorder=2)
        rows.append(pd.DataFrame(dict(metric=key, group=g, session=x, mean=mu.values, sem=se.values,
                                      n_mice=n.values)))
    if label:
        for g, y in (("l", 0.92), ("s", 0.76)):
            ax.text(0.97, y, S.GROUP_NAME[g], transform=ax.transAxes, ha="right", va="center", fontsize=6,
                    color=S.GROUP[g], fontweight="bold")
    ax.set_xlim(0.5, xmax + 1.5)
    ax.set_xticks([1, 20, 40, 60])
    ax.set_xlabel("session")
    ax.yaxis.set_major_locator(plt.MaxNLocator(4, steps=[1, 2, 4, 5, 10]))
    if key in ("bg_violation", "miss_rate"):
        ax.set_ylim(bottom=0)
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------------------------
# h-j: the two cohorts' waits
# --------------------------------------------------------------------------------------------
def wait_late_panel(ax, pm, p, rng):
    """Raincloud: half-violin (KDE of the per-mouse values, cut at their range) left, mean +- 95% CI on its
    flat side, mice right."""
    top = pm["mean_wait"].max()
    for i, g in enumerate(C.GROUP_ORDER):
        v = pm.loc[pm["group"] == g, "mean_wait"].to_numpy()
        col = S.GROUP[g]
        grid = np.linspace(v.min(), v.max(), 200)
        dens = stats.gaussian_kde(v)(grid)
        dens = dens / dens.max() * 0.3
        ax.fill_betweenx(grid, i - 0.04 - dens, i - 0.04, color=tint(col, 0.45), lw=0, zorder=1)
        ax.plot(i - 0.04 - dens, grid, color=col, lw=0.7, zorder=1.5)
        ax.scatter(i + 0.2 + rng.uniform(-0.06, 0.06, len(v)), v, s=8, color=col, edgecolors="white",
                   linewidths=0.4, zorder=2)
        m, h = ci95(v)
        S.cross(ax, i + 0.04, m, m - h, m + h)
    bracket(ax, 0, 1, top * 1.08, p, top * 0.035)
    ax.set_xlim(-0.45, 1.4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([S.GROUP_NAME[g] for g in C.GROUP_ORDER], fontweight="bold")
    for lab, g in zip(ax.get_xticklabels(), C.GROUP_ORDER):
        lab.set_color(S.GROUP[g])
    ax.tick_params(axis="x", length=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_ylim(0, top * 1.2)
    ax.set_ylabel("wait per mouse (s)")


def stage_panel(ax, ps, st):
    top = 0
    for g in C.GROUP_ORDER:
        a = ps[ps["group"] == g].groupby("stage")["mean_wait"].agg(["mean", C.sem])
        ax.fill_between(a.index, a["mean"] - a["sem"], a["mean"] + a["sem"], color=S.GROUP[g], alpha=0.22, lw=0,
                        zorder=1)
        ax.plot(a.index, a["mean"], color=S.GROUP[g], lw=S.SUMMARY_LW, marker="o", mfc=S.GROUP[g], zorder=2, **S.DOT)
        ax.text(a.index[-1] + 0.18, a["mean"].iloc[-1], S.GROUP_NAME[g], ha="left", va="center", fontsize=6,
                color=S.GROUP[g], fontweight="bold")
        top = max(top, (a["mean"] + a["sem"]).max())
    for _, r in st.iterrows():
        s = C.stars(r["mannwhitney_p"])
        ax.text(r["stage"], top * 1.08, s, ha="center", va="bottom", fontsize=S.STAR_PT, color=S.INK)
    ax.set_xlim(-0.3, 4.3)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["1", "2", "3", "4", "5"])
    ax.set_xlabel("fifth of each mouse's training")
    ax.set_ylim(0, top * 1.25)
    ax.set_ylabel("wait (s)")


def rate_panel(ax, pm, bg_mouse):
    t = np.linspace(0.01, 12, 600)
    rows = []
    for g in C.GROUP_ORDER:
        col = S.GROUP[g]
        for m, w in pm.loc[pm["group"] == g, ["mouse", "mean_wait"]].itertuples(index=False):
            tbg = bg_mouse.loc[(g, m)]
            ax.plot(t, C.reward_rate(t, tbg), color=tint(col, 0.5), lw=0.5, zorder=1)
            ax.plot(w, C.reward_rate(w, tbg), "o", ms=3.0, mfc="white", mec=col, mew=0.8, zorder=3)
            t_opt, r_max = C.optimal_wait(tbg)
            rows.append(dict(group=g, mouse=m, experienced_bg_s=tbg, mean_wait_s=w,
                             rate_at_mean_wait=float(C.reward_rate(w, tbg)), optimal_wait_s=t_opt, rate_max=r_max))
        d = pd.DataFrame([r for r in rows if r["group"] == g])
        t_opt, y_top = d["optimal_wait_s"].mean(), d["rate_max"].max()
        ax.plot(t_opt, y_top + 0.02, "v", ms=3.6, color=col, mec=S.INK, mew=0.4, zorder=4)
        ax.text(t_opt, y_top + 0.036, f"{t_opt:.1f} s", ha="center", va="bottom", fontsize=6, color=col,
                fontweight="bold")
        ax.text(12.2, float(np.median(C.reward_rate(12, d["experienced_bg_s"]))), S.GROUP_NAME[g], ha="left",
                va="center", fontsize=6, color=col, fontweight="bold")
    ax.set_xlim(0, 12)
    ax.set_xticks([0, 4, 8, 12])
    ax.set_ylim(0, 0.48)
    ax.set_yticks([0, 0.2, 0.4])
    ax.set_yticklabels(["0", "0.2", "0.4"])
    ax.set_xlabel("wait (s)")
    ax.set_ylabel("reward rate (µl/s)")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
def main():
    S.use()
    res = C.RESULTS_DIR
    sm = pd.read_csv(PER_SESSION_CSV)
    phase = pd.read_csv(os.path.join(res, "task2_lmm_phase_pergroup.csv")).set_index("metric")
    pm = pd.read_csv(os.path.join(res, "group_wait_per_mouse_late.csv"))
    gst = pd.read_csv(os.path.join(res, "group_wait_stats.csv"))
    p_late = float(gst.loc[gst["window"].str.startswith("late"), "mannwhitney_p"].iloc[0])
    ps = pd.read_csv(os.path.join(res, "group_wait_per_mouse_stage.csv"))
    st = pd.read_csv(os.path.join(res, "group_wait_stage_stats.csv"))
    bg = experienced_bg(late_keys(sm))
    print(f"mice: {sm.groupby('group')['mouse'].nunique().to_dict()} (learning), "
          f"{pm.groupby('group')['mouse'].nunique().to_dict()} (waits)")

    fig = plt.figure(figsize=(S.W_IN, H_MM / 25.4))
    top = H_MM - 2
    # row 1: the task
    ax_a = axmm(fig, 3, top - 44, 37, 43)
    ax_b = axmm(fig, 42, top - 43, 102, 43)
    ax_c1 = axmm(fig, 157, top - 19, 24, 16)
    ax_c2 = axmm(fig, 157, top - 40, 24, 17.5)
    rig_slot(ax_a)
    T.panel_trial(ax_b)
    T.panel_prob(ax_c1, xlabel=False)
    T.panel_rate(ax_c2)
    for s, x in (("a", 1), ("b", 41), ("c", 145)):
        letter_mm(fig, s, x, top)

    # row 2: learning, early vs late (top) and across training (bottom)
    y2, h2 = top - 84, 30          # early / late
    yc, hc = top - 113, 18         # learning curve
    w2, xs2 = 31, [14, 60, 106, 151]
    xmax = int(sm["session"].max())
    learn, curves, cols = [], [], []
    for k, (x, (key, ylabel, scale, row)) in enumerate(zip(xs2, LEARN)):
        ax = axmm(fig, x, y2, w2, h2)
        pv = {"s": phase.loc[row, "s_p"], "l": phase.loc[row, "l_p"]}
        learn.append(learning_panel(ax, sm, key, scale, pv))
        axc = axmm(fig, x, yc, w2, hc)
        curves.append(curve_panel(axc, sm, key, scale, xmax, label=(k == 0)))
        cols.append(((ax, axc), ylabel))
        letter_mm(fig, "defg"[k], x - 13, y2 + h2 + 3)

    # row 3: the two cohorts' waits
    y3, h3 = 9, 41
    rng = np.random.default_rng(C.RANDOM_SEED)
    wait_late_panel(axmm(fig, 13, y3, 26, h3), pm, p_late, rng)
    stage_panel(axmm(fig, 55, y3, 50, h3), ps, st)
    rate_src = rate_panel(axmm(fig, 128, y3, 44, h3), pm, bg)
    for s, x in (("h", 1), ("i", 43), ("j", 116)):
        letter_mm(fig, s, x, y3 + h3 + 3)

    fig.canvas.draw()
    for axes, ylabel in cols:
        shared_ylabel(fig, axes, ylabel)
    S.save(fig, "fig1")

    S.source("fig1_d-g_learning_early_late", pd.concat(learn, ignore_index=True))
    S.source("fig1_d-g_learning_curves", pd.concat(curves, ignore_index=True))
    S.source("fig1_h_wait_late", pm)
    S.source("fig1_i_wait_by_fifth", ps)
    S.source("fig1_j_rate_curves", rate_src)


if __name__ == "__main__":
    main()
