"""Figure 2 — Task 6: choosing K by STABILITY, not just likelihood.

CV log-likelihood barely distinguished K=2 from K=3, and we never tested K>3. The
decisive criterion for "how many clusters" is reproducibility: for K = 2..5, refit each
mouse from several random inits and measure the mean pairwise Adjusted Rand Index. The
best K is the largest one whose partition still reproduces — once K exceeds the true
number of regimes, the model splits noise differently each refit and ARI COLLAPSES even
as CV-LL keeps creeping up. We report both curves so the divergence is visible.

Run:  python analysis/fig2/task6_k_selection.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import common as C
import task5_history_dependence as t5
import task6_glmhmm_modes as t6
from glmhmm import BernoulliGLMHMM, GaussianGLMHMM

KS_SWEEP = [2, 3, 4, 5]
N_SEEDS = 3
TARGETS = ['short_long', 'logwait']
CV_KW = dict(n_restarts=1, max_iter=50, tol=1e-3)
ARI_KW = dict(n_restarts=1, max_iter=70, tol=1e-3)


def _make_y(mdf, target):
    if target == 'short_long':
        return (mdf['time_waited'].values > mdf['time_waited'].median()).astype(float)
    if target == 'logwait':
        lw = mdf['log_wait'].values
        return (lw - lw.mean()) / (lw.std() + 1e-8)
    return mdf['direction'].values.astype(float)


def _cv_loglik(model_cls, X, y, seq_ids, cv_groups, K):
    gkf = GroupKFold(n_splits=t6.CV_FOLDS)
    tot, n = 0.0, 0
    for tr, te in gkf.split(X, y, groups=cv_groups):
        tr, te = np.sort(tr), np.sort(te)
        m = model_cls(K=K, seed=0, **CV_KW).fit(X[tr], y[tr], seq_ids[tr])
        tot += m.loglik(X[te], y[te], seq_ids[te]); n += len(te)
    return tot / n


def _mean_ari(model_cls, X, y, seq_ids, K):
    labels = []
    for s in range(N_SEEDS):
        m = model_cls(K=K, seed=1000 * s + 7, **ARI_KW).fit(X, y, seq_ids)
        _, vit = m.predict_states(X, y, seq_ids); labels.append(vit)
    return float(np.mean([adjusted_rand_score(labels[i], labels[j])
                          for i in range(N_SEEDS) for j in range(i + 1, N_SEEDS)]))


def ksel_mouse(mouse, mdf):
    grp = mdf['group'].iloc[0]
    X = StandardScaler().fit_transform(mdf[t6.INPUTS].values)
    seq = mdf.groupby(list(t6.SEQ_KEYS), sort=False).ngroup().values
    cvg = mdf['dir'].astype('category').cat.codes.values
    if len(np.unique(cvg)) < t6.CV_FOLDS or len(mdf) < t6.MIN_TRIALS:
        return []
    rows = []
    for target in TARGETS:
        model_cls = GaussianGLMHMM if target == 'logwait' else BernoulliGLMHMM
        y = _make_y(mdf, target)
        for K in KS_SWEEP:
            rows.append({'mouse': mouse, 'group': grp, 'target': target, 'K': K,
                         'cvll': _cv_loglik(model_cls, X, y, seq, cvg, K),
                         'ari': _mean_ari(model_cls, X, y, seq, K)})
    return rows


def plot_k_selection(df):
    fig, axes = plt.subplots(2, len(TARGETS), figsize=(6 * len(TARGETS), 9))
    for col, target in enumerate(TARGETS):
        for row, (metric, lab, hl) in enumerate(
                [('ari', 'mean ARI across refits (stability)', True),
                 ('cvll', 'CV log-lik / trial (predictive)', False)]):
            ax = axes[row, col]
            for g in C.GROUP_ORDER:
                sub = df[(df['target'] == target) & (df['group'] == g)]
                m = sub.groupby('K')[metric].mean()
                se = sub.groupby('K')[metric].sem()
                ax.errorbar(m.index, m.values, yerr=se.values, marker='o',
                            color=C.PALETTE[g], capsize=4, label=C.GROUP_LABELS[g])
            ax.set_xticks(KS_SWEEP); ax.set_xlabel('K (number of states)')
            ax.set_ylabel(lab)
            if hl:
                ax.axhline(0.6, color='gray', ls=':', lw=1)
            if row == 0:
                ax.set_title(f'target = {target}')
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle('Choosing K: stability (top, the decisive curve) vs predictive fit (bottom)',
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = os.path.join(C.FIG_DIR, 'task6_k_selection.png')
    fig.savefig(out, dpi=200); plt.close(fig); print(f"  saved {out}")


def main():
    trials = C.load_trials(cols=t5.PREDICTORS_PART2_COLS + t6.EXTRA_COLS, verify_scale=False,
                           drop_stall=False)   # build_design shifts: keep every trial
    df, _ = t5.build_design(trials, seq_keys=t6.SEQ_KEYS)
    mice = list(df.groupby('mouse'))
    n_jobs = max(1, (os.cpu_count() or 4) - 2)
    print(f"K-selection sweep K={KS_SWEEP}, {N_SEEDS} seeds, targets={TARGETS}, "
          f"{len(mice)} mice...")
    res = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(ksel_mouse)(m, mdf) for m, mdf in mice)
    out = pd.DataFrame([r for rows in res for r in rows])
    path = os.path.join(C.RESULTS_DIR, 'task6_k_selection.csv')
    out.to_csv(path, index=False); print(f"\nSaved {path}")

    for target in TARGETS:
        print(f"\n=== {target}: mean ARI (stability) and CV-LL by K ===")
        for g in C.GROUP_ORDER:
            sub = out[(out['target'] == target) & (out['group'] == g)]
            ari = sub.groupby('K')['ari'].mean()
            cvll = sub.groupby('K')['cvll'].mean()
            # most-stable K per mouse, then mode
            best = sub.loc[sub.groupby('mouse')['ari'].idxmax()]['K'].value_counts().to_dict()
            print(f"  {C.GROUP_LABELS[g]}: ARI " +
                  ", ".join(f"K{k}={ari[k]:.2f}" for k in KS_SWEEP) +
                  " | CV-LL " + ", ".join(f"K{k}={cvll[k]:.3f}" for k in KS_SWEEP) +
                  f" | most-stable-K per mouse {best}")
    plot_k_selection(out)


if __name__ == '__main__':
    main()
