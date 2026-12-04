"""Figure 2 — Task 6 stability / cluster-reproducibility test (refit + ARI).

The decisive cluster-validity check (per Ferran): is the per-mouse state partition
REPRODUCIBLE, or fit to noise? For each mouse we refit the GLM-HMM at K=3 from several
random initialisations (different seeds), Viterbi-decode each, and compute the
**Adjusted Rand Index** between every pair of runs. ARI is permutation-invariant, so it
needs no label matching; it measures partition agreement corrected for chance.

  ARI ~1.0  : identical clustering every refit (stable / real)
  ARI ~0.0  : no better than random agreement (artifact)

Matches the deployed procedure (n_restarts=2, same EM budget) so the number reflects
what we actually ship. Runs for both reporting targets (short_long, logwait).

Run:  python analysis/fig2/task6_stability.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

import common as C
import task5_history_dependence as t5
import task6_glmhmm_modes as t6
from glmhmm import BernoulliGLMHMM, GaussianGLMHMM

N_SEEDS = 4
K_FIX = 3
KW = dict(n_restarts=2, max_iter=80, tol=1e-4)   # mirrors deployment FINAL_KW
TARGETS = ['short_long', 'logwait']


def _make_y(mdf, target):
    if target == 'short_long':
        return (mdf['time_waited'].values > mdf['time_waited'].median()).astype(float)
    if target == 'logwait':
        lw = mdf['log_wait'].values
        return (lw - lw.mean()) / (lw.std() + 1e-8)
    return mdf['direction'].values.astype(float)


def stability_mouse(mouse, mdf, target, model_cls):
    grp = mdf['group'].iloc[0]
    X = StandardScaler().fit_transform(mdf[t6.INPUTS].values)
    y = _make_y(mdf, target)
    seq = mdf.groupby(list(t6.SEQ_KEYS), sort=False).ngroup().values
    if len(np.unique(seq)) < t6.CV_FOLDS or len(mdf) < t6.MIN_TRIALS:
        return None
    labels = []
    for s in range(N_SEEDS):
        m = model_cls(K=K_FIX, seed=1000 * s + 7, **KW).fit(X, y, seq)
        _, vit = m.predict_states(X, y, seq)
        labels.append(vit)
    aris = [adjusted_rand_score(labels[i], labels[j])
            for i in range(N_SEEDS) for j in range(i + 1, N_SEEDS)]
    # per-trial consensus: fraction of trials where all seeds agree (after aligning
    # each seed's labels to seed 0 by best overlap)
    ref = labels[0]
    aligned = [ref]
    for lab in labels[1:]:
        # map each label of `lab` to the ref label it most overlaps
        mapping = {}
        for k in range(K_FIX):
            mask = lab == k
            mapping[k] = np.bincount(ref[mask], minlength=K_FIX).argmax() if mask.any() else k
        aligned.append(np.array([mapping[v] for v in lab]))
    agree = np.mean([all(a[t] == aligned[0][t] for a in aligned) for t in range(len(ref))])
    return {'mouse': mouse, 'group': grp, 'n_trials': len(mdf),
            'mean_ari': float(np.mean(aris)), 'min_ari': float(np.min(aris)),
            'max_ari': float(np.max(aris)), 'consensus_frac': float(agree)}


def plot_stability(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    rng = np.random.default_rng(C.RANDOM_SEED)
    targets = df['target'].unique()
    xpos = {t: i for i, t in enumerate(targets)}
    for g in C.GROUP_ORDER:
        for t in targets:
            sub = df[(df['group'] == g) & (df['target'] == t)]
            x = xpos[t] + (0.18 if g == 'l' else -0.18) + (rng.random(len(sub)) - 0.5) * 0.12
            ax.scatter(x, sub['mean_ari'], color=C.PALETTE[g], s=30, alpha=0.7,
                       edgecolor='none', label=C.GROUP_LABELS[g] if t == targets[0] else None)
            ax.errorbar(xpos[t] + (0.18 if g == 'l' else -0.18), sub['mean_ari'].mean(),
                        yerr=C.sem(sub['mean_ari'].values), fmt='o', color='k', ms=8,
                        capsize=4, markerfacecolor=C.PALETTE[g])
    for thr, lab in [(0.9, 'very stable'), (0.7, 'good'), (0.5, 'moderate')]:
        ax.axhline(thr, color='gray', ls=':', lw=1)
        ax.text(len(targets) - 0.5, thr + 0.005, lab, fontsize=7, color='gray', ha='right')
    ax.set_xticks(list(xpos.values())); ax.set_xticklabels(list(xpos.keys()))
    ax.set_ylabel(f'mean pairwise ARI across {N_SEEDS} refits (K={K_FIX})')
    ax.set_ylim(0, 1.02); ax.set_title('Cluster stability: do states reproduce across random inits?')
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    out = os.path.join(C.FIG_DIR, 'task6_stability_ari.png')
    fig.savefig(out, dpi=200); plt.close(fig); print(f"  saved {out}")


def main():
    trials = C.load_trials(cols=t5.PREDICTORS_PART2_COLS + t6.EXTRA_COLS, verify_scale=False,
                           drop_stall=False)   # build_design shifts: keep every trial
    df, _ = t5.build_design(trials, seq_keys=t6.SEQ_KEYS)
    mice = list(df.groupby('mouse'))
    n_jobs = max(1, (os.cpu_count() or 4) - 2)

    all_rows = []
    for target in TARGETS:
        model_cls = GaussianGLMHMM if target == 'logwait' else BernoulliGLMHMM
        print(f"\n=== stability: target={target}, {N_SEEDS} seeds, K={K_FIX} ===")
        res = Parallel(n_jobs=n_jobs, verbose=5)(
            delayed(stability_mouse)(m, mdf, target, model_cls) for m, mdf in mice)
        res = [r for r in res if r is not None]
        for r in res:
            r['target'] = target
        all_rows.extend(res)
        sdf = pd.DataFrame(res)
        for g in C.GROUP_ORDER:
            s = sdf[sdf['group'] == g]
            print(f"  {C.GROUP_LABELS[g]}: mean ARI {s['mean_ari'].mean():.3f} "
                  f"(min-pair {s['min_ari'].mean():.3f}) | consensus {s['consensus_frac'].mean():.3f} "
                  f"| ARI>0.8 in {(s['mean_ari']>0.8).sum()}/{len(s)}, "
                  f">0.6 in {(s['mean_ari']>0.6).sum()}/{len(s)}")

    out = pd.DataFrame(all_rows)
    path = os.path.join(C.RESULTS_DIR, 'task6_stability.csv')
    out.to_csv(path, index=False)
    print(f"\nSaved {path}")
    plot_stability(out)


if __name__ == '__main__':
    main()
