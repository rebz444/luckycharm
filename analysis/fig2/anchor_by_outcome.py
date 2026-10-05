"""Follow-up — is `last_consumption_lick` a clean clock, or does it encode reward outcome?

All four (trial-type x group) scenarios hinge on the last consumption lick. But consumption
licking is outcome-dependent: a rewarded trial is licked a lot (late last lick), an omission
is abandoned early (earlier last lick). So `time_since_last_consumption_lick` may partly carry
the previous reward outcome rather than being a pure timing anchor.

Tests:
  A  Descriptive: do consumption-lick COUNT and the resulting anchor distance differ by
     reward outcome? (rewarded vs omission)
  B  Split every trial by the PREVIOUS reward outcome and recompute per-mouse anchor CVs.
     - Does splitting REDUCE the consumption-anchor CV (i.e. outcome explains part of its
       variance → it is partly an outcome signal)?
     - Within each outcome stratum, is `last_consumption_lick` still the lowest-CV anchor
       (→ a genuine clock that survives the control)?

Output: results/anchor_by_outcome.csv + figure anchor_by_outcome.png

Run:  python analysis/fig2/anchor_by_outcome.py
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

SESSION_KEY = 'last_third'
CMP_SET = ['cue_on', 'cue_off', 'last_BG_lick', 'last_consumption_lick', 'last_reward']
EXTRA = ['num_consumption_lick', 'previous_trial_num_consumption_lick']


def load_with_counts():
    df = A.load_anchor_trials()
    extra = pd.read_csv(C.TRIALS_PATH, usecols=['dir', 'session_trial_num'] + EXTRA)
    extra['session_trial_num'] = extra['session_trial_num'].astype(int)
    return df.merge(extra, on=['dir', 'session_trial_num'], how='left')


def main():
    df = load_with_counts()
    filt = A.filter_trials(C.SESSION_SETS[SESSION_KEY](df))
    filt = filt.copy()
    filt['prev_outcome'] = np.where(filt['previous_trial_reward'] > 0, 'rewarded', 'omission')

    # ---- A: consumption licking by outcome ----
    print("=== A — consumption licking depends on reward outcome ===")
    rows = []
    for (group, mouse), g in filt.groupby(['group', 'mouse']):
        rew = g.loc[g['reward'] > 0, 'num_consumption_lick'].mean()
        omi = g.loc[g['reward'] == 0, 'num_consumption_lick'].mean()
        # anchor distance for THIS trial, split by the outcome that set the anchor (prev trial)
        a_rew = g.loc[g['prev_outcome'] == 'rewarded', 'time_waited_since_last_consumption_lick'].median()
        a_omi = g.loc[g['prev_outcome'] == 'omission', 'time_waited_since_last_consumption_lick'].median()
        rows.append({'mouse': mouse, 'group': group, 'cons_lick_rew': rew,
                     'cons_lick_omi': omi, 'anchor_after_rew': a_rew, 'anchor_after_omi': a_omi})
    desc = pd.DataFrame(rows)
    for g in C.GROUP_ORDER:
        s = desc[desc['group'] == g]
        p_lick = wilcoxon(s['cons_lick_rew'], s['cons_lick_omi'])[1]
        p_anch = wilcoxon(s['anchor_after_rew'].dropna(), s['anchor_after_omi'].dropna())[1] \
            if s[['anchor_after_rew', 'anchor_after_omi']].dropna().shape[0] >= 5 else np.nan
        print(f"  {C.GROUP_LABELS[g]}: consumption licks  rewarded {s['cons_lick_rew'].mean():.1f} "
              f"vs omission {s['cons_lick_omi'].mean():.1f}  (p={p_lick:.1e})")
        print(f"             cons-anchor distance  after-rew {s['anchor_after_rew'].mean():.2f}s "
              f"vs after-omi {s['anchor_after_omi'].mean():.2f}s  (p={p_anch:.3f})")

    # ---- B: anchor CV split by previous outcome ----
    print("\n=== B — anchor CV split by previous reward outcome ===")
    # pooled vs within-stratum consumption-anchor CV (does splitting reduce it?)
    sc_pool = A.per_session_cv(filt, refs={r: A.TIMING_REFS[r] for r in CMP_SET})
    pm_pool = (sc_pool[sc_pool['reference'] == 'last_consumption_lick']
               .groupby(['mouse', 'group'])['cv'].median())

    best_rows = []
    for outcome in ['rewarded', 'omission']:
        sub = filt[filt['prev_outcome'] == outcome]
        sc = A.per_session_cv(sub, refs={r: A.TIMING_REFS[r] for r in CMP_SET})
        pm = (sc.groupby(['mouse', 'group', 'reference'])['cv'].median().reset_index()
              .pivot_table(index=['mouse', 'group'], columns='reference', values='cv')
              .reindex(columns=CMP_SET))
        pm['best'] = pm.idxmin(axis=1)
        pm['outcome'] = outcome
        best_rows.append(pm.reset_index())
    strat = pd.concat(best_rows, ignore_index=True)

    for g in C.GROUP_ORDER:
        print(f"\n  {C.GROUP_LABELS[g]}:")
        for outcome in ['rewarded', 'omission']:
            s = strat[(strat['group'] == g) & (strat['outcome'] == outcome)]
            print(f"    prev {outcome:8s}: best anchor {s['best'].value_counts().to_dict()}; "
                  f"cons CV {s['last_consumption_lick'].mean():.3f}")
        # does splitting reduce the consumption-anchor CV vs pooled?
        within = strat[strat['group'] == g].groupby('mouse')['last_consumption_lick'].mean()
        pooled = pm_pool[pm_pool.index.get_level_values('group') == g].droplevel('group')
        common = within.index.intersection(pooled.index)
        dr = (pooled[common] - within[common])
        print(f"    consumption-anchor CV: pooled {pooled[common].mean():.3f} -> "
              f"within-outcome {within[common].mean():.3f} "
              f"(reduced by {dr.mean():.3f}; {int((dr > 0).sum())}/{len(dr)} mice)")

    desc.merge(strat, on=['mouse', 'group'], how='outer').to_csv(
        os.path.join(A.RESULTS_DIR, 'anchor_by_outcome.csv'), index=False)

    # ---- figure ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    ax = axes[0]
    for g in C.GROUP_ORDER:
        s = desc[desc['group'] == g]
        for _, r in s.iterrows():
            ax.plot([0, 1], [r['cons_lick_rew'], r['cons_lick_omi']],
                    color=C.PALETTE[g], alpha=0.4, lw=1)
        ax.scatter([0] * len(s), s['cons_lick_rew'], color=C.PALETTE[g], s=20)
        ax.scatter([1] * len(s), s['cons_lick_omi'], color=C.PALETTE[g], s=20)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['rewarded', 'omission'])
    ax.set_ylabel('# consumption licks'); ax.set_title('A — consumption licking by outcome')

    ax = axes[1]
    for g in C.GROUP_ORDER:
        s = desc[desc['group'] == g]
        for _, r in s.iterrows():
            ax.plot([0, 1], [r['anchor_after_rew'], r['anchor_after_omi']],
                    color=C.PALETTE[g], alpha=0.4, lw=1)
        ax.scatter([0] * len(s), s['anchor_after_rew'], color=C.PALETTE[g], s=20)
        ax.scatter([1] * len(s), s['anchor_after_omi'], color=C.PALETTE[g], s=20)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['after reward', 'after omission'])
    ax.set_ylabel('median cons-anchor distance (s)')
    ax.set_title('A — anchor distance by prev outcome')

    ax = axes[2]
    x = np.arange(len(CMP_SET)); w = 0.38
    for k, outcome in enumerate(['rewarded', 'omission']):
        cnt = strat[strat['outcome'] == outcome]['best'].value_counts()
        ax.bar(x + (k - 0.5) * w, [cnt.get(r, 0) for r in CMP_SET], w, label=f'prev {outcome}',
               alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(CMP_SET, rotation=40, ha='right', fontsize=7)
    ax.set_ylabel('n mice'); ax.set_title('B — best anchor by prev outcome'); ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(A.FIG_DIR, 'anchor_by_outcome.png')
    fig.savefig(out, dpi=200); plt.close(fig)
    print(f"\n  saved {out}")


if __name__ == '__main__':
    main()
