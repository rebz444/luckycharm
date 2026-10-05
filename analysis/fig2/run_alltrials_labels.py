"""Label every trial's mode (K=2 logwait) over ALL sessions, for the neural handoff.

Scope (with Ferran): the 31 cleaned-cohort mice, but **session cap removed** — include
the later sessions (71–98) that `trials_cleaned.csv` dropped, since neural recordings
typically live there. Source = `trials_training_analyzed.csv`, filtered to the cohort
mice (no session cap, no extra mice).

For each mouse: fit the K=2 Gaussian (logwait) GLM-HMM (best of restarts for the labels),
order the two states by mean wait → mode 0 = reactive (short), 1 = timed (long); also
refit from N_SEEDS random inits to report reproducibility (ARI). Outputs per-trial mode
labels keyed by mouse/dir/block_num/session_trial_num for joining to the neural data.

Run:  python analysis/fig2/run_alltrials_labels.py
"""

import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

import common as C
import task5_history_dependence as t5
import task6_glmhmm_modes as t6
from glmhmm import GaussianGLMHMM

ANALYZED = os.path.join(C.DATA_FOLDER, 'trials_training_analyzed.csv')
LOAD_COLS = ['mouse', 'group', 'dir', 'session', 'session_trial_num', 'block_num',
             'time_waited', 'reward', 'miss_trial', 'bg_length', 'bg_repeats',
             'num_bg_licks', 'num_consumption_lick', 'mean_bg_lick_phase']
K = 3                                                   # 2 = reactive/timed; 3 = +engaged
SUFFIX = f'k{K}'
MODE_NAMES = {2: ['reactive', 'timed'],
              3: ['reactive', 'engaged', 'timed']}[K]    # ordered by wait (0=shortest)
N_SEEDS = 5
LABEL_KW = dict(n_restarts=3, max_iter=100, tol=1e-4)   # best fit -> the shipped labels
ARI_KW = dict(n_restarts=1, max_iter=90, tol=1e-4)      # strict reproducibility


def load_uncapped_cohort():
    cohort = pd.read_csv(C.TRIALS_PATH, usecols=['mouse'])['mouse'].unique()  # the 31 cleaned mice
    df = pd.read_csv(ANALYZED, usecols=LOAD_COLS)
    df = df[df['mouse'].isin(cohort)].reset_index(drop=True)
    print(f"[load] cohort {len(cohort)} mice | uncapped: {len(df):,} trials, "
          f"sessions {df['session'].min()}-{df['session'].max()} "
          f"(capped data was 0-70)")
    return df


def fit_and_label(mouse, mdf):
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

    # reproducibility across random inits
    refits = [GaussianGLMHMM(K=K, seed=1000 * s + 7, **ARI_KW).fit(X, y, seq) for s in range(N_SEEDS)]
    rlabels = [m.predict_states(X, y, seq)[1] for m in refits]
    aris = [adjusted_rand_score(rlabels[i], rlabels[j])
            for i in range(N_SEEDS) for j in range(i + 1, N_SEEDS)]

    # shipped labels = best-of-restarts fit
    best = GaussianGLMHMM(K=K, seed=0, **LABEL_KW).fit(X, y, seq)
    gamma, vit = best.predict_states(X, y, seq)
    order = np.argsort([mdf['time_waited'].values[vit == k].mean() for k in range(K)])
    relabel = {old: new for new, old in enumerate(order)}      # 0=reactive(short),1=timed(long)
    mode = np.array([relabel[v] for v in vit])
    p = gamma[:, order]                                         # posteriors in mode order

    labels = mdf[['mouse', 'group', 'dir', 'block_num', 'session', 'session_trial_num']].copy()
    labels['mode'] = mode
    for i, name in enumerate(MODE_NAMES):
        labels[f'p_{name}'] = p[:, i]

    behav, weights = [], []
    for new_k, old_k in enumerate(order):                 # new_k: 0=reactive,1=timed
        m = mode == new_k
        behav.append({'mouse': mouse, 'group': grp, 'mode': new_k, 'occupancy': float(m.mean()),
                      'mean_wait': float(mdf['time_waited'].values[m].mean()),
                      'mean_bg_licks': float(mdf['num_bg_licks'].values[m].mean()),
                      'reward_rate': float(mdf['rew_bin'].values[m].mean()),
                      'mean_pos': float(mdf['_pos'].values[m].mean()),
                      'next_miss_rate': float(np.nanmean(mdf['next_miss'].values[m]))})
        wrec = {'mouse': mouse, 'group': grp, 'mode': new_k,
                'intercept': float(best.intercepts_[old_k]),
                'sigma': float(np.exp(best.log_sigmas_[old_k]))}
        wrec.update({f: float(best.coefs_[old_k][i]) for i, f in enumerate(t6.INPUTS)})
        weights.append(wrec)
    sel = {'mouse': mouse, 'group': grp, 'n_trials': len(mdf),
           'n_sessions': mdf['session'].nunique(), 'max_session': int(mdf['session'].max()),
           'mean_ari': float(np.mean(aris)), 'min_ari': float(np.min(aris))}
    return {'labels': labels, 'behav': behav, 'sel': sel, 'weights': weights}


def main():
    trials = load_uncapped_cohort()
    df, _ = t5.build_design(trials, seq_keys=t6.SEQ_KEYS)
    mice = list(df.groupby('mouse'))
    n_jobs = max(1, (os.cpu_count() or 4) - 2)
    print(f"Labeling {len(mice)} mice (K={K} logwait, all sessions)...")
    res = [r for r in Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(fit_and_label)(m, mdf) for m, mdf in mice) if r is not None]

    labels = pd.concat([r['labels'] for r in res], ignore_index=True)
    behav = pd.DataFrame([b for r in res for b in r['behav']])
    sel = pd.DataFrame([r['sel'] for r in res])
    weights = pd.DataFrame([w for r in res for w in r['weights']])
    lab_path = os.path.join(C.RESULTS_DIR, f'trial_modes_{SUFFIX}_alltrials.csv')
    labels.to_csv(lab_path, index=False)
    behav.to_csv(os.path.join(C.RESULTS_DIR, f'{SUFFIX}_alltrials_behavior.csv'), index=False)
    sel.to_csv(os.path.join(C.RESULTS_DIR, f'{SUFFIX}_alltrials_stability.csv'), index=False)
    weights.to_csv(os.path.join(C.RESULTS_DIR, f'{SUFFIX}_alltrials_weights.csv'), index=False)
    print(f"\nSaved {lab_path} ({len(labels):,} labeled trials; modes {MODE_NAMES})")

    print("\n=== reproducibility (ARI) — ALL sessions vs the capped run (Short 0.66 / Long 0.60) ===")
    for g in C.GROUP_ORDER:
        s = sel[sel['group'] == g]
        print(f"  {C.GROUP_LABELS[g]}: mean ARI {s['mean_ari'].mean():.3f} "
              f"(min-pair {s['min_ari'].mean():.3f}) | n_mice {len(s)} | "
              f"max session reached {int(s['max_session'].max())}")

    print("\n=== external profile (mode 0=reactive, 1=timed) — compare to capped run ===")
    for g in C.GROUP_ORDER:
        print(f"  {C.GROUP_LABELS[g]}:")
        b = behav[behav['group'] == g]
        prof = b.groupby('mode').agg(occ=('occupancy', 'mean'), wait=('mean_wait', 'mean'),
                                     bg_licks=('mean_bg_licks', 'mean'),
                                     reward=('reward_rate', 'mean'), pos=('mean_pos', 'mean'),
                                     next_miss=('next_miss_rate', 'mean'))
        print(prof.round(4).to_string())


if __name__ == '__main__':
    main()
