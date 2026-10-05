"""sbS1 (backup) -- Reward-history kernel.

Per session (non-missed trials in order, cheerios excess wait from so_common):
    excess(n) = c0 + sum_{k=1..5} c_k R(n-k) + c_t n          OLS
R(n-k) is the outcome k non-missed trials back (the same sequence prev_rewarded is built on).
Per session -> per mouse (mean over its sessions) -> exact Wilcoxon across mice at each lag;
the session-level mouse-clustered headline is printed beside it. Behavior cohort, late third
(14 mice); the 26 recording sessions are printed as a check.

    python analysis/short_only/sbS1_history_kernel.py [run|plot]
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import so_common as C

N_LAG = 5
COHORT_CSV = os.path.join(C.RESULTS_DIR, 'sbS1_kernel_cohort.csv')
REC_CSV = os.path.join(C.RESULTS_DIR, 'sbS1_kernel_rec.csv')


def kernel(tt):
    """OLS of excess on R(n-1..n-5) and trial number for one session's behaviour_table."""
    r = tt['rewarded'].astype(float).values
    X = [np.ones(len(tt))]
    for k in range(1, N_LAG + 1):
        X.append(np.r_[np.full(k, np.nan), r[:-k]])
    X.append(tt['trial_num'].values.astype(float))
    X = np.column_stack(X)
    y = tt['excess'].values.astype(float)
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    if ok.sum() < 50:
        return None
    beta = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
    return {f'c{k}': beta[k] for k in range(1, N_LAG + 1)} | {'n': int(ok.sum())}


def run():
    t = C.late_sessions(C.load_short_trials(['mouse', 'group', 'dir', 'session',
                                             'session_trial_num', 'time_waited', 'reward',
                                             'miss_trial']))
    rows = []
    for d, g in t.groupby('dir'):
        k = kernel(C.cohort_behaviour_table(g[['session_trial_num', 'miss_trial', 'time_waited',
                                               'reward']]))
        if k:
            rows.append({'dir': d, 'mouse': g.mouse.iloc[0], **k})
    pd.DataFrame(rows).to_csv(COHORT_CSV, index=False)
    T = C.load_rec_trials()
    rows = []
    for sid, g in T.groupby('session_id'):
        k = kernel(C.behaviour_table(g[['trial_id', 'missed', 'wait', 'rewarded']]))
        if k:
            rows.append({'session_id': sid, 'mouse': sid.split('_')[0], **k})
    pd.DataFrame(rows).to_csv(REC_CSV, index=False)
    print(f'  -> {COHORT_CSV}\n  -> {REC_CSV}')


def summarize(df, label):
    pm = df.groupby('mouse')[[f'c{k}' for k in range(1, N_LAG + 1)]].mean()
    out = []
    print(f'\n  {label}: {len(df)} sessions / {df.mouse.nunique()} mice')
    for k in range(1, N_LAG + 1):
        h = C.headline(df, f'c{k}')
        s, p, n = C.one_sample_wilcoxon(pm[f'c{k}'])
        out.append(dict(lag=k, mouse_median=pm[f'c{k}'].median(), p_mouse=p,
                        k_neg=int((pm[f'c{k}'] < 0).sum()), **h))
        print(f'    lag {k}: mouse median {pm[f"c{k}"].median():+.3f} s, {int((pm[f"c{k}"] < 0).sum())}/{n} '
              f'mice < 0, exact Wilcoxon p = {p:.2g} | session-level {C.fmt_headline(h)}')
    return pm, pd.DataFrame(out)


def plot():
    coh, rec = pd.read_csv(COHORT_CSV), pd.read_csv(REC_CSV)
    print('=== NUMBERS ===')
    pm, sc = summarize(coh, 'behavior cohort, late third')
    _, sr = summarize(rec, 'recording sessions')
    cmap = C.mouse_colors()
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    lags = np.arange(1, N_LAG + 1)
    ax.axhline(0, color=C.NLIGHT, lw=0.8, zorder=0)
    for m, r in pm.iterrows():
        ax.plot(lags, r.values, '-o', color=cmap[m], lw=0.8, ms=2.6, mec='white', mew=0.3,
                alpha=0.8, zorder=2)
    ax.errorbar(lags, sc.estimate, yerr=[sc.estimate - sc.ci_lo, sc.ci_hi - sc.estimate],
                fmt='o-', color=C.GRAND, lw=1.8, ms=5, capsize=0, zorder=5)
    for _, r in sc.iterrows():
        ax.text(r.lag, r.ci_hi + 0.06, C.stars(r.p_wild), ha='center', va='bottom',
                fontsize=7, color=C.GRAND)
    ax.set_xticks(lags)
    ax.set_xticklabels([f'n−{k}' for k in lags])
    ax.set_xlabel('outcome on trial')
    ax.set_ylabel('effect of reward on excess wait (s)')
    C.header(ax, f'14 mice / {len(coh)} sessions, late third, misses excluded\n'
                 'thin = mouse means · black = mouse-clustered estimate ± 95% CI', size=6.4)
    C.save(fig, 'sbS1_history_kernel')


if __name__ == '__main__':
    if (sys.argv[1] if len(sys.argv) > 1 else 'plot') == 'run':
        run()
    plot()
