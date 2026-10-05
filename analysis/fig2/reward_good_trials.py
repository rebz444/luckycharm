"""Follow-up Q6 — does reward modulation survive on consecutive GOOD trials only?

If the reactive vs timed programs are real, the reward-history modulation should be examined
on clean timed trials (no background-lick contamination). We rebuild consecutive (n -> n+1)
pairs requiring BOTH trials to be `good_trial` (and adjacent, non-miss), then recompute, per
mouse:
  - the additive omission update c (ms) and the reward/omission asymmetry direction;
  - the additive-vs-multiplicative out-of-sample comparison (reusing clock_speed).
and compare to the all-pairs result. Consistent results = the modulation is a property of the
deliberate program, not an artifact of impulsive/restart trials.

Output: results/reward_good_trials.csv + figure reward_good_trials.png

Run:  python analysis/fig2/reward_good_trials.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import common as C
import anchors as A
from clock_speed import cv_rmse, fit_coeffs, WAIT_FLOOR, MIN_PAIRS


def build_pairs(df, good_only):
    """Consecutive non-miss (n -> n+1) pairs; if good_only, BOTH trials must be good."""
    df = df.sort_values(['mouse', 'dir', 'block_num', 'session_trial_num'])
    out = []
    for (mouse, dir_, block), g in df.groupby(['mouse', 'dir', 'block_num']):
        g = g.reset_index(drop=True)
        w = g['time_waited'].clip(lower=WAIT_FLOOR).values
        miss = g['miss_trial'].astype(bool).values
        good = g['good_trial'].astype(bool).values
        rew = (g['reward'].values > 0)
        adj = g['session_trial_num'].diff().shift(-1).values == 1
        for i in range(len(g) - 1):
            if miss[i] or miss[i + 1] or not adj[i]:
                continue
            if good_only and not (good[i] and good[i + 1]):
                continue
            out.append({'mouse': mouse, 'group': g['group'].iloc[i], 'dir': dir_,
                        'w_n': w[i], 'w_next': w[i + 1],
                        'omission': 0.0 if rew[i] else 1.0,
                        'dw': w[i + 1] - w[i]})
    return pd.DataFrame(out)


def summarize(pairs, label):
    rows = []
    for (mouse, group), d in pairs.groupby(['mouse', 'group']):
        if len(d) < MIN_PAIRS:
            continue
        rmse_a, rmse_m = cv_rmse(d)
        c_s, gamma = fit_coeffs(d)
        # raw reward/omission mean update (descriptive asymmetry)
        dw_rew = d.loc[d['omission'] == 0, 'dw'].mean()
        dw_om = d.loc[d['omission'] == 1, 'dw'].mean()
        rows.append({'mouse': mouse, 'group': group, 'cond': label, 'n_pairs': len(d),
                     'add_c_ms': c_s * 1000, 'mult_gamma': gamma,
                     'dRMSE': rmse_a - rmse_m,
                     'dw_after_reward': dw_rew, 'dw_after_omission': dw_om,
                     'asymmetry_ms': (dw_om - dw_rew) * 1000})
    return pd.DataFrame(rows)


def main():
    df = A.load_anchor_trials(merge_state=False)
    late = C.SESSION_SETS['last_third'](df)

    allp = build_pairs(late, good_only=False)
    goodp = build_pairs(late, good_only=True)
    print(f"all pairs: {len(allp):,}; consecutive good-good pairs: {len(goodp):,} "
          f"({len(goodp) / len(allp):.0%})")

    res = pd.concat([summarize(allp, 'all'), summarize(goodp, 'good_good')],
                    ignore_index=True)
    res.to_csv(os.path.join(A.RESULTS_DIR, 'reward_good_trials.csv'), index=False)

    print("\n=== Reward modulation: all pairs vs consecutive good-good ===")
    for g in C.GROUP_ORDER:
        print(f"\n{C.GROUP_LABELS[g]}:")
        for cond in ['all', 'good_good']:
            s = res[(res['group'] == g) & (res['cond'] == cond)]
            asym = s['asymmetry_ms'].dropna()
            p = wilcoxon(asym)[1] if len(asym) >= 5 else np.nan
            dR = s['dRMSE'].dropna()
            pr = wilcoxon(dR)[1] if len(dR) >= 5 else np.nan
            print(f"  {cond:9s} (n={len(s)}): omission update {s['add_c_ms'].mean():+.0f}ms, "
                  f"asymmetry(om-rew) {asym.mean():+.0f}ms (p={p:.3f}); "
                  f"dRMSE {dR.mean():+.4f}s (p={pr:.3f}, favors "
                  f"{'mult' if dR.mean() > 0 else 'additive'})")

    # figure: per-mouse asymmetry and omission update, all vs good-good
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    piv = res.pivot_table(index=['mouse', 'group'], columns='cond',
                          values=['asymmetry_ms', 'add_c_ms'])
    for ax, metric, title in [(axes[0], 'asymmetry_ms', 'omission−reward asymmetry (ms)'),
                              (axes[1], 'add_c_ms', 'additive omission update (ms)')]:
        for (mouse, group), r in piv.iterrows():
            a, b = r[(metric, 'all')], r[(metric, 'good_good')]
            ax.plot([0, 1], [a, b], color=C.PALETTE[group], alpha=0.4, lw=1)
            ax.scatter([0, 1], [a, b], color=C.PALETTE[group], s=20, zorder=3)
        ax.axhline(0, color='gray', lw=0.8)
        ax.set_xticks([0, 1]); ax.set_xticklabels(['all pairs', 'good→good'])
        ax.set_ylabel(title); ax.set_title(title)
    fig.suptitle('Q6 — reward modulation on consecutive good trials', fontsize=12)
    fig.tight_layout()
    out = os.path.join(A.FIG_DIR, 'reward_good_trials.png')
    fig.savefig(out, dpi=200); plt.close(fig)
    print(f"\n  saved {out}")


if __name__ == '__main__':
    main()
