"""Figure 1 — Task 2 statistics (consolidated; mouse as random effect, never pooled).

Three models, each with a clear purpose. All per-mouse-respecting (mouse random
effects); none pool trials.

  1. PRIMARY — per-group log(session) LMM:
        metric ~ log1p(session),  per group, RE: intercept + slope
     Tests "did each group learn?" (slope vs flat), using all sessions, with a
     monotonic rise-then-plateau shape (log) instead of a straight line (which the
     plateau dilutes) or a non-monotonic quadratic. -> figure + task2_lmm_logsession.csv

  2. PER-GROUP PHASE LMM (supports the box-plot figure):
        metric ~ phase(early/late),  per group, RE
     The early-vs-late contrast shown by task2_early_vs_late_box.png. Each group its
     own variance. -> task2_lmm_phase_pergroup.csv (and fit_phase used by the box plot)

  3. COMBINED group x phase LMM (group comparison only):
        metric ~ group * phase,  RE
     Use ONLY for the group difference and the group x phase interaction ("do the
     groups learn different amounts"). Its pooled variance distorts per-group learning
     when group variances differ, so do NOT read per-group learning from it.
     -> task2_lmm_group_phase.csv

Input:  results/task2_session_metrics.csv  (run task2 first; includes reward_rate)
Run:  python analysis/fig1/task2_stats.py
"""

import os
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import common as C
from task2_learning_curves import METRICS, N_EARLY, PER_SESSION_CSV, aggregate_across_mice

warnings.filterwarnings('ignore')

stars = C.stars   # shared significance-star helper


def tag_phase(df):
    """Add a `phase` column: 'early' (first N_EARLY sessions), 'late' (last 1/3)."""
    out = []
    for _, d in df.groupby(['group', 'mouse']):
        d = d.sort_values('session').copy()
        n = len(d)
        n_late = int(np.ceil(n / 3))
        d['phase'] = np.nan
        col = d.columns.get_loc('phase')
        d.iloc[:N_EARLY, col] = 'early'
        d.iloc[-n_late:, col] = 'late'   # no overlap: min sessions/mouse ~23
        out.append(d)
    return pd.concat(out)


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


# ---------------------------------------------------------------------------
# 2. Per-group phase LMM (used by the box-plot figure; signature kept stable)
# ---------------------------------------------------------------------------

def fit_phase(sub, key):
    """metric ~ phase(late) for ONE group's rows. Returns (coef, p)."""
    sub = sub.copy()
    sub['late'] = (sub['phase'] == 'late').astype(float)
    r = _fit(f'{key} ~ late', sub, 'late')
    return r.params.get('late', np.nan), r.pvalues.get('late', np.nan)


def run_phase_pergroup(m):
    tagged = tag_phase(m)
    rows = []
    print("\n=== Per-group phase LMM (early vs late) — box-plot stars ===")
    for key, _yl, title in METRICS:
        rec = {'metric': title}
        for g in C.GROUP_ORDER:
            sub = tagged[(tagged['group'] == g) & (tagged['phase'].notna())].dropna(subset=[key])
            coef, p = fit_phase(sub, key)
            rec[f'{g}_coef'] = coef
            rec[f'{g}_p'] = p
        rows.append(rec)
        print(f"  {title:20s} Short {stars(rec['s_p']):4s} (p={rec['s_p']:.3g})   "
              f"Long {stars(rec['l_p']):4s} (p={rec['l_p']:.3g})")
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(C.RESULTS_DIR, 'task2_lmm_phase_pergroup.csv'), index=False)
    return res


# ---------------------------------------------------------------------------
# 1. PRIMARY — per-group log(session) LMM + figure
# ---------------------------------------------------------------------------

def fit_logsession(d, key):
    """metric ~ log1p(session) for ONE group. Returns (intercept, log_slope, p)."""
    d = d.dropna(subset=[key]).copy()
    d['log_session'] = np.log1p(d['session'])
    r = _fit(f'{key} ~ log_session', d, 'log_session')
    return r.params['Intercept'], r.params['log_session'], r.pvalues['log_session']


def run_logsession(m, make_figure=True):
    smax = int(m['session'].max())
    grid = np.arange(0, smax + 1)
    rows = []
    if make_figure:
        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        axes = axes.ravel()
    print("\n=== PRIMARY: per-group log(session) LMM (random intercept + slope) ===")
    for i, (key, ylabel, title) in enumerate(METRICS):
        line = f"  {title:20s}"
        for g in C.GROUP_ORDER:
            b0, b1, p = fit_logsession(m[m['group'] == g], key)
            rows.append({'metric': title, 'group': C.GROUP_LABELS[g],
                         'intercept': b0, 'log_slope': b1, 'p': p, 'sig': stars(p)})
            line += f"   {C.GROUP_LABELS[g]} {stars(p):4s} (p={p:.3g})"
            if make_figure:
                ax = axes[i]
                d = aggregate_across_mice(m, key)
                d = d[d['group'] == g]
                ax.plot(d['session'], d['mean'], marker=C.MARKERS[g], ms=2, lw=0,
                        color=C.PALETTE[g], alpha=0.35)
                ax.fill_between(d['session'], d['mean'] - d['sem'], d['mean'] + d['sem'],
                                color=C.PALETTE[g], alpha=0.12)
                ax.plot(grid, b0 + b1 * np.log1p(grid), color=C.PALETTE[g], lw=2.5,
                        label=f"{C.GROUP_LABELS[g]}: {stars(p)}")
        print(line)
        if make_figure:
            axes[i].set_title(title)
            axes[i].set_xlabel('Training session')
            axes[i].set_ylabel(ylabel)
            axes[i].legend(frameon=False, fontsize=9, title='log(session) LMM')
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(C.RESULTS_DIR, 'task2_lmm_logsession.csv'), index=False)
    if make_figure:
        fig.suptitle('Task 2 — per-group log(session) LMM fits (random intercept + slope)\n'
                     'data = per-session mean ± SEM; curve = fitted model; '
                     '*** p<.001, ** p<.01, * p<.05', fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        out = os.path.join(C.FIG_DIR, 'task2_logsession_fits.png')
        fig.savefig(out, dpi=300)
        plt.close(fig)
        print(f"  Saved {out}")
    return res


# ---------------------------------------------------------------------------
# 3. COMBINED group x phase LMM (group difference + interaction ONLY)
# ---------------------------------------------------------------------------

def run_group_phase(m):
    tagged = tag_phase(m)
    d = tagged[tagged['phase'].notna()].copy()
    d['late'] = (d['phase'] == 'late').astype(float)
    d['group_long'] = (d['group'] == 'l').astype(float)
    d['group_short'] = (d['group'] == 's').astype(float)
    rows = []
    print("\n=== Combined group x phase LMM (group difference + interaction ONLY) ===")
    for key, _yl, title in METRICS:
        sub = d.dropna(subset=[key])
        r1 = _fit(f'{key} ~ group_long*late', sub, 'late')   # Short reference
        group_p = r1.pvalues.get('group_long', np.nan)
        inter_p = r1.pvalues.get('group_long:late', np.nan)
        rows.append({'metric': title, 'group_diff_p': group_p, 'group_x_phase_p': inter_p})
        print(f"  {title:20s} group diff {stars(group_p):4s} (p={group_p:.3g})   "
              f"group×phase {stars(inter_p):4s} (p={inter_p:.3g})")
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(C.RESULTS_DIR, 'task2_lmm_group_phase.csv'), index=False)
    return res


def main():
    m = pd.read_csv(PER_SESSION_CSV)
    run_logsession(m)          # primary + figure
    run_phase_pergroup(m)      # box-plot stars
    run_group_phase(m)         # group difference + interaction
    print("\nSaved task2_lmm_logsession.csv, task2_lmm_phase_pergroup.csv, "
          "task2_lmm_group_phase.csv")


if __name__ == '__main__':
    main()
