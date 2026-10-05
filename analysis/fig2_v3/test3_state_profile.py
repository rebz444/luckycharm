"""Test 3 companion — raw wait central tendency of EVERY GLM-HMM state (no naming assumed).

The GLM-HMM returns unlabeled clusters; "reactive/engaged/timed" are our labels (ordered by
mean wait). This shows each state's median & mean time_waited per group (good trials, last-1/3),
plus occupancy, so the state structure speaks for itself against the optimum (3.86 / 5.03 s).

Run:  python analysis/fig2_v3/test3_state_profile.py
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common_v3 as V

LABELS = {2: 'trial_modes_k2_alltrials.csv', 3: 'trial_modes_k3_alltrials.csv'}
LABEL_KEYS = ['mouse', 'dir', 'block_num', 'session_trial_num']
COLS = ['mouse', 'group', 'session', 'dir', 'block_num', 'session_trial_num',
        'time_waited', 'good_trial', 'miss_trial']
MIN_TRIALS = 15


def load():
    df = pd.read_csv(V.TRIALS_PATH, usecols=COLS)
    df['session_trial_num'] = df['session_trial_num'].astype(int)
    df = V.SESSION_SETS['last_third'](df)
    for K, fn in LABELS.items():
        lab = pd.read_csv(os.path.join(V.A.RESULTS_DIR, fn), usecols=LABEL_KEYS + ['mode'])
        lab['session_trial_num'] = lab['session_trial_num'].astype(int)
        df = df.merge(lab.rename(columns={'mode': f'k{K}'}), on=LABEL_KEYS, how='left')
    return df[~df['miss_trial'].astype(bool)]


def per_mouse_state(df, K):
    """Per (mouse, group, state) median & mean good-trial wait (>= MIN_TRIALS)."""
    good = df[df['good_trial'].astype(bool)]
    rows = []
    for (g, m, st), gm in good.groupby(['group', 'mouse', f'k{K}']):
        if len(gm) >= MIN_TRIALS:
            rows.append(dict(group=g, mouse=m, state=int(st), n=len(gm),
                             med=gm['time_waited'].median(), mean=gm['time_waited'].mean()))
    return pd.DataFrame(rows)


def main():
    V.apply_style()
    df = load()
    print(f"optima: {V.OPTIMA}")
    pmk = {}
    for K in (2, 3):
        pm = per_mouse_state(df, K)
        pmk[K] = pm
        good = df[df['good_trial'].astype(bool)]
        print(f"\n=== K={K}: each state's good-trial wait, per group "
              "(states = raw clusters, ordered by wait) ===")
        for g in V.GROUP_ORDER:
            gg = good[good['group'] == g]
            tot = len(gg)
            print(f"  {V.GROUP_LABELS[g]} (optimum {V.OPTIMA[g]:.2f}s):")
            for st in sorted(gg[f'k{K}'].dropna().unique()):
                sd = gg[gg[f'k{K}'] == st]['time_waited']
                pm_s = pm[(pm['group'] == g) & (pm['state'] == int(st))]
                print(f"     state {int(st)}: occ {len(sd)/tot:4.0%}  pooled median {sd.median():5.2f} "
                      f"mean {sd.mean():5.2f}  | per-mouse median-of-medians "
                      f"{pm_s['med'].median():5.2f} / mean-of-means {pm_s['mean'].mean():5.2f} "
                      f"(n_mice {len(pm_s)})")

    # figure: per-mouse median (top) & mean (bottom) wait for every state, both K, by group
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ci, K in enumerate((2, 3)):
        pm = pmk[K]
        rng = np.random.default_rng(V.RANDOM_SEED)
        for ri, stat in enumerate(['med', 'mean']):
            ax = axes[ri, ci]
            states = sorted(pm['state'].unique())
            for st in states:
                for g in V.GROUP_ORDER:
                    s = pm[(pm['state'] == st) & (pm['group'] == g)]
                    off = -0.16 if g == 's' else 0.16
                    x = st + off + (rng.random(len(s)) - 0.5) * 0.14
                    ax.scatter(x, s[stat], color=V.PALETTE[g], alpha=0.8, s=28, zorder=3)
                    gm = s[stat].median() if stat == 'med' else s[stat].mean()
                    ax.plot([st + off - 0.13, st + off + 0.13], [gm, gm], color='k', lw=2, zorder=4)
            for g in V.GROUP_ORDER:
                ax.axhline(V.OPTIMA[g], color=V.PALETTE[g], ls='--', lw=1.4, alpha=0.8)
            ax.set_xticks(states); ax.set_xticklabels([f'state {s}' for s in states])
            ax.set_ylabel(f'per-mouse {"median" if stat=="med" else "mean"} wait (s)')
            ax.set_title(f'K={K} — {"median" if stat=="med" else "mean"} '
                         '(amber=Short, periwinkle=Long; dashed=optimum)', fontsize=8.5)
            ax.set_ylim(0, max(7, pm[stat].max() * 1.05))
            V.despine(ax)
    fig.suptitle('Test 3 companion — every GLM-HMM state\'s good-trial wait (states = raw clusters)',
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    V.savefig(fig, 'test3_state_profile'); plt.close(fig)


if __name__ == '__main__':
    main()
