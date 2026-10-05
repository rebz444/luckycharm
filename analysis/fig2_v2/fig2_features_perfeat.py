"""Size-controlled per-feature importance — the fair-presentation companion to panel b.

Panel b groups features into blocks of unequal size (6/4/4/11/6), so magnitudes are at the
CONCEPT level. This panel removes any feature-count concern entirely: it shows the held-out
PERMUTATION importance of each of the 8 strategy features INDIVIDUALLY, computed on the
strategy-RF (8-feature model). Every bar is exactly one feature, and the strategy-8 are
relatively non-redundant (correlation map: mean pairwise |r| ~ 0.30), so single-feature
permutation is meaningful here.

Per-mouse, whole-session-held-out CV, log-wait. Source: results/rf_perfeature_importance.csv
(written by analysis/fig2/rf_importance.py).

Output: figures/fig2_v2/fig2_features_perfeat.png  (PNG only)

Run:  python analysis/fig2_v2/fig2_features_perfeat.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import panels_common as P
import rf_importance as RI

SRC = os.path.join(P.C.RESULTS_DIR, 'rf_perfeature_importance.csv')


def main():
    P.apply_style()
    df = pd.read_csv(SRC)
    feats = [f for f in RI.STRATEGY if f in df.columns]
    # largest median importance at top (ascending so barh/top reads big-first)
    feats = sorted(feats, key=lambda f: df[f].median())
    y = np.arange(len(feats))

    fig, ax = plt.subplots(figsize=(4.3, 3.4))
    for j, f in enumerate(feats):
        for grp in P.GROUP_ORDER:
            s = df[df['group'] == grp]
            ax.scatter(s[f], j + P.jitter(len(s), width=0.12), s=11,
                       color=P.PALETTE[grp], alpha=0.55, edgecolor='none', zorder=3)
        vals = df[f].values
        m = np.median(vals)
        ax.plot([m, m], [j - 0.30, j + 0.30], color='black', lw=2.2, zorder=5)
        p = wilcoxon(vals, alternative='greater')[1]
        ax.text(np.percentile(vals, 95) + 0.004, j, f'{P.stars(p)}',
                ha='left', va='center', fontsize=7, color='black')
    ax.axvline(0, color='0.6', lw=0.8, ls='--')
    ax.set_yticks(y)
    ax.set_yticklabels([RI.STRATEGY_LABELS.get(f, f) for f in feats], fontsize=7.5)
    ax.set_xlabel(r'held-out $\Delta R^2$ when feature shuffled')
    ax.set_title('Per-feature importance (size-controlled)', fontweight='bold', fontsize=9)
    ax.text(0.97, 0.04, 'each bar = 1 feature\n(strategy-RF, non-redundant)',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=6.4, color='0.30')
    P.despine(ax)
    fig.tight_layout()
    out = os.path.join(P.FIG_V2, 'fig2_features_perfeat.png')
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  saved {out}")

    print("\n=== per-feature importance (median delta_R2, Wilcoxon vs 0) ===")
    for f in sorted(feats, key=lambda f: -df[f].median()):
        v = df[f].values
        print(f"  {RI.STRATEGY_LABELS.get(f, f):24s} {np.median(v):+.4f}  "
              f"p={wilcoxon(v, alternative='greater')[1]:.1e}  {(v>0).sum()}/{len(v)}")


if __name__ == '__main__':
    main()
