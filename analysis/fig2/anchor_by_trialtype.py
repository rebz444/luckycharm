"""Follow-up Q1/Q2 — stratify the anchor claim by trial type (good vs not-good).

The state-tagged anchor result ("Long times from last BG restart lick") can only be true on
trials that HAVE a restart lick (not-good trials). This script asks, per group and per mouse:

  Q1  What fraction of (hit) trials have a BG restart lick (= not-good)? What are mice timing
      from when there is NO restart lick (good trials)?
  Q2  GOOD trials: is per-mouse CV lower for last_consumption_lick (reward clock) or cue_on?
      NOT-GOOD trials: is CV lowest for last_BG_lick? Do Short mice switch to last_BG_lick on
      not-good trials, or stay on last_consumption_lick?

Within-stratum anchor comparisons need no n-matching (all anchors share the same stratum
trials); we only match n for the cross-stratum picture, which is Item 5 (conditional_anchor.py).

Output: results/anchor_by_trialtype.csv + figure anchor_by_trialtype.png

Run:  python analysis/fig2/anchor_by_trialtype.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C
import anchors as A

SESSION_KEY = 'last_third'
GOOD_SET = ['cue_on', 'cue_off', 'last_consumption_lick', 'last_reward']
NOTGOOD_SET = ['cue_on', 'cue_off', 'last_BG_lick', 'last_consumption_lick', 'last_reward']


def per_mouse_best(trials, refs):
    """Per-mouse median session CV for each anchor + best (lowest-CV) anchor."""
    sc = A.per_session_cv(trials, refs={r: A.TIMING_REFS[r] for r in refs})
    pm = (sc.groupby(['mouse', 'group', 'reference'])['cv'].median()
          .reset_index().pivot_table(index=['mouse', 'group'], columns='reference', values='cv'))
    pm = pm.reindex(columns=refs)
    pm['best'] = pm.idxmin(axis=1)
    return pm.reset_index()


def main():
    df = A.load_anchor_trials()
    filt = A.filter_trials(C.SESSION_SETS[SESSION_KEY](df))   # hits only, kept good+not-good
    good = filt[filt['good_trial'].astype(bool)]
    notg = filt[~filt['good_trial'].astype(bool)]

    # --- Q1: prevalence of not-good (restart-lick) trials ---
    print("=== Q1 — fraction of HIT trials with a BG restart lick (not-good) ===")
    prev = (filt.assign(notgood=~filt['good_trial'].astype(bool))
            .groupby(['group', 'mouse'])['notgood'].mean().reset_index())
    for g in C.GROUP_ORDER:
        s = prev[prev['group'] == g]['notgood']
        print(f"  {C.GROUP_LABELS[g]}: not-good fraction "
              f"mean {s.mean():.2f} (range {s.min():.2f}-{s.max():.2f}, n={len(s)} mice)")

    # --- Q2: within-stratum per-mouse best anchor ---
    bg = per_mouse_best(good, GOOD_SET).rename(columns=lambda c: c if c in ('mouse', 'group')
                                               else f'good_{c}')
    bn = per_mouse_best(notg, NOTGOOD_SET).rename(columns=lambda c: c if c in ('mouse', 'group')
                                                  else f'notg_{c}')
    out = bg.merge(bn, on=['mouse', 'group'])

    print("\n=== Q2 — GOOD trials: best anchor per mouse ===")
    for g in C.GROUP_ORDER:
        s = out[out['group'] == g]
        print(f"  {C.GROUP_LABELS[g]}: {s['good_best'].value_counts().to_dict()}")
        lower = (s['good_last_consumption_lick'] < s['good_cue_on'])
        print(f"     last_consumption_lick CV < cue_on CV in {int(lower.sum())}/{len(s)} mice "
              f"(mean CV: cons {s['good_last_consumption_lick'].mean():.3f} vs "
              f"cue_on {s['good_cue_on'].mean():.3f})")

    print("\n=== Q2 — NOT-GOOD trials: best anchor per mouse ===")
    for g in C.GROUP_ORDER:
        s = out[out['group'] == g]
        print(f"  {C.GROUP_LABELS[g]}: {s['notg_best'].value_counts().to_dict()}")
        bg_lowest = (s['notg_best'] == 'last_BG_lick')
        bg_v_cons = (s['notg_last_BG_lick'] < s['notg_last_consumption_lick'])
        print(f"     last_BG_lick is lowest-CV in {int(bg_lowest.sum())}/{len(s)} mice; "
              f"last_BG_lick < last_consumption in {int(bg_v_cons.sum())}/{len(s)} "
              f"(mean CV: BG {s['notg_last_BG_lick'].mean():.3f} vs "
              f"cons {s['notg_last_consumption_lick'].mean():.3f})")

    path = os.path.join(A.RESULTS_DIR, 'anchor_by_trialtype.csv')
    out.to_csv(path, index=False)
    print(f"\nSaved {path}")

    # --- figure: per-mouse anchor CV within each stratum ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (stratum, refs, pref, title) in zip(axes, [
            ('good', GOOD_SET, 'good_', 'GOOD trials (no restart lick)'),
            ('not-good', NOTGOOD_SET, 'notg_', 'NOT-GOOD trials (has restart lick)')]):
        x = np.arange(len(refs))
        for g in C.GROUP_ORDER:
            s = out[out['group'] == g]
            for _, r in s.iterrows():
                ys = [r[f'{pref}{ref}'] for ref in refs]
                ax.plot(x, ys, color=C.PALETTE[g], alpha=0.3, lw=1)
            ax.scatter(np.tile(x, len(s)),
                       s[[f'{pref}{ref}' for ref in refs]].values.ravel(),
                       color=C.PALETTE[g], s=12, alpha=0.6)
        ax.set_xticks(x); ax.set_xticklabels(refs, rotation=40, ha='right', fontsize=8)
        ax.set_ylabel('per-mouse median session CV'); ax.set_title(title)
    handles = [plt.Line2D([], [], color=C.PALETTE[g], marker='o', ls='',
                          label=C.GROUP_LABELS[g]) for g in C.GROUP_ORDER]
    axes[0].legend(handles=handles, frameon=False)
    fig.suptitle('Anchor CV stratified by trial type', fontsize=12)
    fig.tight_layout()
    fpath = os.path.join(A.FIG_DIR, 'anchor_by_trialtype.png')
    fig.savefig(fpath, dpi=200); plt.close(fig)
    print(f"  saved {fpath}")


if __name__ == '__main__':
    main()
