"""Item 3 (analysis) — does splitting the state-blind 'last lick' reassign the anchor?

The pooled `time_waited_since_last_lick` mixes background-restart licks and consumption
licks (structurally: on not-good trials the most-recent lick IS the last BG lick; on good
trials it is the previous trial's consumption lick — so pooled last_lick is itself a
trial-type mixture). Here we compare, per mouse, the per-session CV of the three variants:

    last_lick (pooled)  vs  last_BG_lick (restart)  vs  last_consumption_lick (reward-clock)

and ask which wins, whether the win is strong (per-mouse Wilcoxon best-beats-runner-up),
and how the pooled call REASSIGNS once split. Run for ALL 31 mice (not just the Short
last_lick winners). A reassignment to last_BG_lick = restart timing; to
last_consumption_lick = reward-clock timing; staying on pooled = genuinely state-mixed.

Output: results/lastlick_decomposition.csv + figure lastlick_decomposition.png

Run:  python analysis/fig2/lastlick_decomposition.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import anchors as A
import common as C

LL_REFS = ['last_lick', 'last_BG_lick', 'last_consumption_lick']
SESSION_KEY = 'last_third'


def main():
    df = A.load_anchor_trials()
    filt = A.filter_trials(C.SESSION_SETS[SESSION_KEY](df))
    session_cvs = A.per_session_cv(filt, refs={r: A.TIMING_REFS[r] for r in LL_REFS})

    rows = []
    for (mouse, group), g in session_cvs.groupby(['mouse', 'group']):
        piv = g.pivot_table(index='dir', columns='reference', values='cv')
        med = piv.reindex(columns=LL_REFS).median().sort_values()
        best, runner = med.index[0], med.index[1]
        paired = piv[[best, runner]].dropna()
        p = np.nan
        if len(paired) >= 3:
            try:
                _, p = wilcoxon(paired[runner], paired[best], alternative='greater')
            except ValueError:
                p = np.nan
        rows.append({
            'mouse': mouse, 'group': group,
            'cv_last_lick': med.get('last_lick', np.nan),
            'cv_last_BG_lick': med.get('last_BG_lick', np.nan),
            'cv_last_consumption_lick': med.get('last_consumption_lick', np.nan),
            'split_winner': best, 'split_runner': runner, 'wilcoxon_p': p,
            'strong': bool(np.isfinite(p) and p < 0.05),
            # reassignment relative to the pooled anchor:
            'reassigned': best != 'last_lick',
        })
    out = pd.DataFrame(rows)
    path = os.path.join(A.RESULTS_DIR, 'lastlick_decomposition.csv')
    out.to_csv(path, index=False)
    print(f"Saved {path}\n")

    print("=== Split winner among {pooled last_lick, last_BG_lick, last_consumption_lick} ===")
    for g in C.GROUP_ORDER:
        s = out[out['group'] == g]
        print(f"\n{C.GROUP_LABELS[g]} (n={len(s)}):")
        print(s['split_winner'].value_counts().to_string())
        print(f"  strong calls: {int(s['strong'].sum())}/{len(s)}; "
              f"reassigned away from pooled last_lick: {int(s['reassigned'].sum())}/{len(s)}")

    # figure: paired per-mouse CV of the 3 variants
    fig, ax = plt.subplots(figsize=(7, 5))
    xpos = {r: i for i, r in enumerate(LL_REFS)}
    for _, r in out.iterrows():
        ys = [r[f'cv_{c}'] for c in LL_REFS]
        ax.plot(list(xpos.values()), ys, color=C.PALETTE[r['group']], alpha=0.35, lw=1)
        ax.scatter(list(xpos.values()), ys, color=C.PALETTE[r['group']], s=18, zorder=3)
    ax.set_xticks(list(xpos.values()))
    ax.set_xticklabels(['last_lick\n(pooled)', 'last_BG_lick\n(restart)',
                        'last_consumption\n(reward-clock)'])
    ax.set_ylabel('per-mouse median session CV')
    ax.set_title('Item 3 — splitting the pooled last-lick anchor by lick state\n'
                 '(lower CV = tighter timing)')
    handles = [plt.Line2D([], [], color=C.PALETTE[g], marker='o', ls='',
                          label=C.GROUP_LABELS[g]) for g in C.GROUP_ORDER]
    ax.legend(handles=handles, frameon=False)
    fig.tight_layout()
    fpath = os.path.join(A.FIG_DIR, 'lastlick_decomposition.png')
    fig.savefig(fpath, dpi=200); plt.close(fig)
    print(f"\n  saved {fpath}")


if __name__ == '__main__':
    main()
