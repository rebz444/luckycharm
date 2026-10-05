"""Feature-correlation / redundancy map for the kitchen-sink feature set.

Resolves the "unequal group sizes" fairness worry about the importance panel by showing the
REDUNDANCY STRUCTURE directly:

  - If a large feature group is large because its members are redundant (high within-group
    |corr|), its grouped-permutation importance is NOT inflated by feature count — redundant
    features add ~0 when permuted. The map shows this.
  - It shows whether the hand-drawn mechanistic groups match the data's natural clusters
    (grouping is data-justified, not arbitrary).
  - It shows the 8 strategy features (marked) are spread across clusters = relatively
    non-redundant, so they are fair per-feature units for a size-controlled importance panel.

Method: per-mouse Spearman correlation (last-1/3 sessions, hits only), AVERAGED across mice
(no cross-mouse pooling of a statistic). Clustered on 1 - |corr| (average linkage).

Output: figures/fig2_v2/fig2_features_corr.png  (PNG only)

Run:  python analysis/fig2_v2/fig2_features_corr.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

import panels_common as P
import rf_importance as RI
from rf_bridge import KITCHEN, STRATEGY, LOAD_COLS, MIN_TRIALS

# distinct from the amber/periwinkle mouse-group palette
GROUP_COLORS = {
    'recent_wait': '#1b9e77', 'reward_history': '#d95f02', 'reward_rate': '#e7298a',
    'background': '#7570b3', 'session_pos': '#999999',
}
GROUP_PRETTY = {
    'recent_wait': 'Recent wait (AR)', 'reward_history': 'Reward history',
    'reward_rate': 'Reward rate', 'background': 'Background', 'session_pos': 'Session position',
}


def _feat_to_group():
    return {c: g for g, cols in RI.FEATURE_GROUPS.items() for c in cols}


def main():
    P.apply_style()
    df = pd.read_csv(P.C.TRIALS_PATH, usecols=lambda c: c in set(LOAD_COLS))
    df = P.C.SESSION_SETS['last_third'](df)
    df = df[~df['miss_trial'].astype(bool)].copy()
    for col in ['previous_trial_reward', 'previous_trial_miss_trial']:
        if col in df.columns:
            df[col] = df[col].astype(float)

    feats = list(dict.fromkeys(f for f in KITCHEN if f in df.columns))  # dedupe, keep order
    # per-mouse Spearman (= Pearson on ranks), averaged across mice
    mats = []
    for _, d in df.groupby('mouse'):
        if len(d) < MIN_TRIALS:
            continue
        mats.append(d[feats].rank().corr(method='pearson').values)
    corr = pd.DataFrame(np.nanmean(mats, axis=0), index=feats, columns=feats).fillna(0.0)
    np.fill_diagonal(corr.values, 1.0)
    print(f"[corr] {len(mats)} mice, {len(feats)} features")

    # cluster on 1 - |corr|
    dist = 1.0 - corr.abs().values
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2.0
    L = linkage(squareform(dist, checks=False), method='average')

    f2g = _feat_to_group()
    row_colors = pd.Series({f: GROUP_COLORS[f2g[f]] for f in feats}, name='group')
    # mark strategy features and prettify labels
    labels = [('● ' if f in STRATEGY else '   ') + f for f in feats]
    corr_disp = corr.copy()
    corr_disp.index = labels
    corr_disp.columns = labels
    row_colors.index = labels

    g = sns.clustermap(
        corr_disp, row_linkage=L, col_linkage=L,
        cmap='RdBu_r', center=0, vmin=-1, vmax=1,
        row_colors=row_colors, col_colors=row_colors.rename('group'),
        figsize=(11, 11), linewidths=0.2,
        cbar_kws={'label': 'Spearman r (mean across mice)', 'ticks': [-1, -0.5, 0, 0.5, 1]},
        dendrogram_ratio=0.12, xticklabels=True, yticklabels=True,
    )
    g.ax_heatmap.tick_params(axis='both', labelsize=6)
    plt.setp(g.ax_heatmap.get_xticklabels(), rotation=90)
    g.ax_col_dendrogram.set_visible(False)

    handles = [Patch(facecolor=GROUP_COLORS[k], label=GROUP_PRETTY[k]) for k in RI.GROUP_ORDER_FEAT]
    handles.append(Patch(facecolor='none', edgecolor='none', label='● = strategy feature'))
    g.ax_heatmap.legend(handles=handles, title='feature group', loc='upper left',
                        bbox_to_anchor=(1.18, 1.0), frameon=False, fontsize=7, title_fontsize=8)
    g.figure.suptitle('Feature redundancy structure (kitchen-sink), clustered by |correlation|',
                      fontsize=11, fontweight='bold', x=0.5, y=1.01)

    out = os.path.join(P.FIG_V2, 'fig2_features_corr.png')
    g.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(g.figure)
    print(f"  saved {out}")

    # quick numeric summary: mean within-group |r| vs cross-group |r|
    print("\n=== mean |r| within each group (high = redundant => count does not inflate) ===")
    A = corr.abs()
    for grp, cols in RI.FEATURE_GROUPS.items():
        cols = [c for c in cols if c in A.columns]
        if len(cols) < 2:
            continue
        sub = A.loc[cols, cols].values
        within = sub[np.triu_indices(len(cols), 1)].mean()
        print(f"  {grp:15s} (n={len(cols):2d})  mean within-group |r| = {within:.2f}")
    strat = [c for c in STRATEGY if c in A.columns]
    sub = A.loc[strat, strat].values
    print(f"\n  strategy-8 mean pairwise |r| = {sub[np.triu_indices(len(strat),1)].mean():.2f} "
          f"(low => fair per-feature units)")


if __name__ == '__main__':
    main()
