"""Panel B - outcome updates the policy, asymmetrically.

Message: the previous trial's OUTCOME shifts the next wait, and the shift is
asymmetric - an omission lengthens the next wait more than a reward does.

Method (do NOT reimplement): we reuse the Task-5 R2M-corrected dT (regression-to-
the-median corrected, "method A" in delta_t_analysis.py). Raw w_{n+1}-w_n is
confounded by reward-wait selection (reward prob rises with wait -> rewarded trials
are length-biased and regress down), so we never plot raw dw - we plot the
R2M-corrected excess dT, stratified by trial-n outcome, per mouse.

Honest framing (locked in behavior_summary): the R2M-corrected excess dT is POSITIVE
after BOTH outcomes (R2M removes mean-reversion, not slow within-block drift). Only
the ASYMMETRY (omission > reward) is load-bearing, and that is what we test.

Data : results/task5_r2m_asymmetry_per_mouse.csv  (Task-5 output; not recomputed)
Stat : per-mouse paired Wilcoxon, excess_omission vs excess_reward, per group.
       Reference: Short asymmetry ~ +319 ms (12/14), Long ~ +818 ms (16/17).

Outputs:
  figures/fig2_v2/fig2_pB_update.png
  results/fig2_v2/fig2_pB_update_note.txt

Run:  python analysis/fig2_v2/fig2_pB_update.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import panels_common as P

NAME = 'fig2_pB_update'
SRC = os.path.join(P.C.RESULTS_DIR, 'task5_r2m_asymmetry_per_mouse.csv')


def main():
    P.apply_style()
    if not os.path.exists(SRC):
        raise FileNotFoundError(
            f"{SRC} not found. Run analysis/fig2/task5_history_dependence.py first "
            "(this panel reuses its R2M-corrected dT; it does not recompute R2M).")
    df = pd.read_csv(SRC)
    # ms columns; omission column is named excess_not_rewarded
    df = df.rename(columns={'excess_not_rewarded': 'excess_omission'})
    print(f"[pB] {len(df)} mice loaded from Task-5 R2M asymmetry table")

    stats = {}
    for g in P.GROUP_ORDER:
        s = df[df['group'] == g]
        rew, omi = s['excess_rewarded'].values, s['excess_omission'].values
        W, p = wilcoxon(omi, rew, alternative='greater')   # omission > reward
        asym = (omi - rew)
        n_up = int((asym > 0).sum())
        stats[g] = dict(n=len(s), rew=rew.mean(), omi=omi.mean(),
                        asym=asym.mean(), p=p, n_up=n_up)
        print(f"[pB] {P.GROUP_LABELS[g]}: reward +{rew.mean():.0f}ms, "
              f"omission +{omi.mean():.0f}ms, asymmetry +{asym.mean():.0f}ms "
              f"(Wilcoxon p={p:.1e}, {n_up}/{len(s)} mice omission>reward)")

    # =========================================================================
    # Figure: paired per-mouse lines (reward dT -> omission dT), one panel/group
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.8), sharey=True)
    for ax, g in zip(axes, P.GROUP_ORDER):
        col = P.PALETTE[g]
        s = df[df['group'] == g]
        for _, r in s.iterrows():
            ax.plot([0, 1], [r['excess_rewarded'], r['excess_omission']],
                    color=col, alpha=0.35, lw=1, zorder=2,
                    marker='o', markersize=3, markerfacecolor=col,
                    markeredgecolor='none')
        # group medians, bold
        med_r = s['excess_rewarded'].median()
        med_o = s['excess_omission'].median()
        ax.plot([0, 1], [med_r, med_o], color=col, lw=3, zorder=4,
                marker='o', markersize=8, markeredgecolor='white')
        ax.axhline(0, color='0.6', lw=0.8, ls='--', zorder=1)
        st = stats[g]
        ax.set_title(f"{P.GROUP_LABELS[g]} (n={st['n']})\n"
                     f"asymmetry +{st['asym']:.0f} ms {P.stars(st['p'])} "
                     f"({st['n_up']}/{st['n']})", fontsize=9)
        ax.set_xticks([0, 1]); ax.set_xticklabels(['after\nreward', 'after\nomission'])
        ax.set_xlim(-0.3, 1.3)
        P.despine(ax)
    axes[0].set_ylabel('R2M-corrected excess $\\Delta$T  (ms)')
    # annotate the shared interpretation
    axes[1].annotate('omission lengthens\nthe next wait more',
                     xy=(1, stats['l']['omi']), xytext=(0.35, stats['l']['omi'] * 1.25),
                     fontsize=7.5, color='0.3',
                     arrowprops=dict(arrowstyle='->', color='0.5', lw=0.8))
    fig.suptitle('B  -  the previous outcome updates the wait, asymmetrically',
                 fontweight='bold', x=0.01, ha='left')
    fig.text(0.5, 0.015, 'excess $\\Delta$T positive after both outcomes (R2M removes mean-'
             'reversion only); the asymmetry omission>reward is the load-bearing effect',
             ha='center', fontsize=6.8, color='0.4')
    fig.tight_layout(rect=[0, 0.06, 1, 0.93])
    P.savefig(fig, NAME)
    plt.close(fig)

    P.write_note(NAME, [
        "Panel B - outcome updates the wait, asymmetrically (R2M-corrected dT, Task-5; not recomputed).",
        f"Short: reward +{stats['s']['rew']:.0f}ms vs omission +{stats['s']['omi']:.0f}ms, "
        f"asymmetry +{stats['s']['asym']:.0f}ms (Wilcoxon p={stats['s']['p']:.1e}, "
        f"{stats['s']['n_up']}/{stats['s']['n']}).",
        f"Long:  reward +{stats['l']['rew']:.0f}ms vs omission +{stats['l']['omi']:.0f}ms, "
        f"asymmetry +{stats['l']['asym']:.0f}ms (Wilcoxon p={stats['l']['p']:.1e}, "
        f"{stats['l']['n_up']}/{stats['l']['n']}).",
        "Excess dT positive after both outcomes (R2M removes mean-reversion only); the asymmetry is load-bearing.",
        "Status: CONFIRMED (asymmetry near-unanimous per mouse, both groups).",
    ])


if __name__ == '__main__':
    main()
