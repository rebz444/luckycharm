"""Figure 2 — Task 6, focused: K=2 logwait clustering (per Ferran).

Decisions: drop short_long (poorly-behaved emission); use the continuous logwait
(Gaussian) GLM-HMM; K=2 (the stability-supported count for both groups). For each mouse:
  1. fit K=2, order the two states by mean wait (state 0 = short, state 1 = long),
  2. characterise them with EXTERNAL behaviour the model never saw (wait, bg licks,
     consumption licks, reward, session position, next-trial miss),
  3. test reproducibility: refit from N_SEEDS genuinely-random inits and report the mean
     pairwise Adjusted Rand Index + per-trial consensus.

Run:  python analysis/fig2/task6_k2_logwait.py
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
from glmhmm import GaussianGLMHMM

K = 2
N_SEEDS = 5
KW = dict(n_restarts=1, max_iter=90, tol=1e-4)     # single init per seed = strict ARI


def fit_k2(mouse, mdf):
    grp = mdf['group'].iloc[0]
    mdf = mdf.copy()
    mdf['_pos'] = mdf.groupby(list(t6.SEQ_KEYS))['session_trial_num'].transform(
        lambda s: s.rank(pct=True))
    X = StandardScaler().fit_transform(mdf[t6.INPUTS].values)
    lw = mdf['log_wait'].values
    y = (lw - lw.mean()) / (lw.std() + 1e-8)
    seq = mdf.groupby(list(t6.SEQ_KEYS), sort=False).ngroup().values
    if len(np.unique(seq)) < t6.CV_FOLDS or len(mdf) < t6.MIN_TRIALS:
        return None

    # refits from random inits → ARI + pick best-LL fit for characterisation
    fits = [GaussianGLMHMM(K=K, seed=1000 * s + 7, **KW).fit(X, y, seq) for s in range(N_SEEDS)]
    labels = [m.predict_states(X, y, seq)[1] for m in fits]
    aris = [adjusted_rand_score(labels[i], labels[j])
            for i in range(N_SEEDS) for j in range(i + 1, N_SEEDS)]
    # consensus vs the modal partition (align each to labels[0] by overlap)
    ref = labels[0]; aligned = [ref]
    for lab in labels[1:]:
        mp = {k: (np.bincount(ref[lab == k], minlength=K).argmax() if (lab == k).any() else k)
              for k in range(K)}
        aligned.append(np.array([mp[v] for v in lab]))
    consensus = float(np.mean([len(set(a[t] for a in aligned)) == 1 for t in range(len(ref))]))

    best = max(fits, key=lambda m: m.train_loglik_)
    _, vit = best.predict_states(X, y, seq)
    order = np.argsort([mdf['time_waited'].values[vit == k].mean() for k in range(K)])
    relabel = {old: new for new, old in enumerate(order)}     # 0=short, 1=long
    vit2 = np.array([relabel[v] for v in vit])

    rows = []
    for k in range(K):
        m = vit2 == k
        rows.append({'mouse': mouse, 'group': grp, 'state': k,
                     'occupancy': float(m.mean()),
                     'mean_wait': float(mdf['time_waited'].values[m].mean()),
                     'mean_bg_licks': float(mdf['num_bg_licks'].values[m].mean()),
                     'mean_cons_licks': float(mdf['num_consumption_lick'].values[m].mean()),
                     'reward_rate': float(mdf['rew_bin'].values[m].mean()),
                     'mean_pos': float(mdf['_pos'].values[m].mean()),
                     'next_miss_rate': float(np.nanmean(mdf['next_miss'].values[m]))})
    sel = {'mouse': mouse, 'group': grp, 'n_trials': len(mdf),
           'mean_ari': float(np.mean(aris)), 'min_ari': float(np.min(aris)),
           'consensus_frac': consensus}
    return {'behav': rows, 'sel': sel}


def plot_profile(behav, sel):
    measures = [('mean_wait', 'mean wait (s)'), ('mean_bg_licks', 'bg licks'),
                ('reward_rate', 'reward fraction'), ('mean_pos', 'session position'),
                ('next_miss_rate', 'next-trial miss rate')]
    fig, axes = plt.subplots(1, len(measures), figsize=(4 * len(measures), 4.2))
    names = ['short\n(reactive)', 'long\n(timed)']
    for ax, (col, lab) in zip(axes, measures):
        for g in C.GROUP_ORDER:
            b = behav[behav['group'] == g]
            mean = [b[b['state'] == k][col].mean() for k in range(K)]
            sem = [C.sem(b[b['state'] == k][col].values) for k in range(K)]
            ax.errorbar(range(K), mean, yerr=sem, marker='o', color=C.PALETTE[g],
                        capsize=4, label=C.GROUP_LABELS[g])
        ax.set_xticks(range(K)); ax.set_xticklabels(names, fontsize=8); ax.set_title(lab, fontsize=10)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle('K=2 logwait clusters — external behavioural profile (mean±SEM across mice)',
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = os.path.join(C.FIG_DIR, 'task6_k2_profile.png')
    fig.savefig(out, dpi=200); plt.close(fig); print(f"  saved {out}")


def main():
    trials = C.load_trials(cols=t5.PREDICTORS_PART2_COLS + t6.EXTRA_COLS, verify_scale=False,
                           drop_stall=False)   # build_design shifts: keep every trial
    df, _ = t5.build_design(trials, seq_keys=t6.SEQ_KEYS)
    mice = list(df.groupby('mouse'))
    n_jobs = max(1, (os.cpu_count() or 4) - 2)
    print(f"K=2 logwait: fitting {len(mice)} mice, {N_SEEDS} refits each...")
    res = [r for r in Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(fit_k2)(m, mdf) for m, mdf in mice) if r is not None]

    behav = pd.DataFrame([r for x in res for r in x['behav']])
    sel = pd.DataFrame([x['sel'] for x in res])
    behav.to_csv(os.path.join(C.RESULTS_DIR, 'task6_k2_behavior.csv'), index=False)
    sel.to_csv(os.path.join(C.RESULTS_DIR, 'task6_k2_stability.csv'), index=False)

    print("\n=== K=2 logwait — reproducibility (ARI across {} refits) ===".format(N_SEEDS))
    for g in C.GROUP_ORDER:
        s = sel[sel['group'] == g]
        print(f"  {C.GROUP_LABELS[g]}: mean ARI {s['mean_ari'].mean():.3f} "
              f"(min-pair {s['min_ari'].mean():.3f}) | consensus {s['consensus_frac'].mean():.3f} "
              f"| ARI>0.7 in {(s['mean_ari']>0.7).sum()}/{len(s)} mice")

    print("\n=== K=2 logwait — external behavioural profile (state 0=short, 1=long) ===")
    for g in C.GROUP_ORDER:
        print(f"  {C.GROUP_LABELS[g]}:")
        b = behav[behav['group'] == g]
        prof = b.groupby('state').agg(
            occ=('occupancy', 'mean'), wait=('mean_wait', 'mean'),
            bg_licks=('mean_bg_licks', 'mean'), cons_licks=('mean_cons_licks', 'mean'),
            reward=('reward_rate', 'mean'), pos=('mean_pos', 'mean'),
            next_miss=('next_miss_rate', 'mean'))
        print(prof.round(4).to_string())
    plot_profile(behav, sel)


if __name__ == '__main__':
    main()
