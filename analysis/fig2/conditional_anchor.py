"""Item 5 — Trial-type-conditional anchor: does the timing anchor flip with trial type?

A good trial has NO background lick, so there is no restart lick to time from — the mouse
is forced onto cue_on / the previous reward. A not-good trial HAS a restart lick, making
last_BG_lick available. If the winning anchor flips between strata, the anchor is not a
fixed strategy but is contingent on what the trial offers (the structure Item 3 exposed:
pooled last_lick == last_BG_lick on not-good trials, == consumption lick on good trials).

We re-run the CV anchor-ID stratified by good_trial, with matched sample size per mouse
(subsample the larger stratum) so a CV gap is not a power artifact, and:
  - tabulate best_ref(good) vs best_ref(not-good) per mouse (the flip);
  - headline paired test: in the NOT-GOOD stratum, does last_BG_lick beat cue_on
    (per-mouse median session CV, Wilcoxon across mice)?

Falsifier: if the winning anchor is stable across strata in the majority, the contingent-
anchor claim is unsupported. A reliable flip (+ the Item-2 mixture) is the prerequisite that
would later unblock GLM-HMM re-anchoring.

Output: results/conditional_anchor.csv + figure conditional_anchor.png

Run:  python analysis/fig2/conditional_anchor.py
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
# Clean, non-redundant anchor sets. We drop the pooled last_lick / last_lick_bout because on
# not-good trials pooled last_lick == last_BG_lick (Item 3) — keeping both would split the
# restart-anchor's wins. last_BG_lick is undefined on good trials (no restart to time from).
GOOD_REFS = ['cue_on', 'cue_off', 'last_consumption_lick', 'last_reward']
ALL_REFS = ['cue_on', 'cue_off', 'last_BG_lick', 'last_consumption_lick', 'last_reward']


def _best_ref(trials, refs):
    """Per-mouse best (lowest median session-CV) anchor among `refs`."""
    sc = A.per_session_cv(trials, refs={r: A.TIMING_REFS[r] for r in refs})
    pm = (sc.groupby(['mouse', 'group', 'reference'])['cv'].median().reset_index())
    out = {}
    for (mouse, group), g in pm.groupby(['mouse', 'group']):
        gg = g.set_index('reference')['cv'].reindex(refs)
        out[mouse] = (group, gg.idxmin(), gg.to_dict())
    return out


def _match_n(df, seed=A.RANDOM_SEED):
    """Per mouse, subsample good and not-good strata to equal trial counts."""
    rng = np.random.default_rng(seed)
    keep = []
    for mouse, g in df.groupby('mouse'):
        good = g[g['good_trial'].astype(bool)]
        notg = g[~g['good_trial'].astype(bool)]
        n = min(len(good), len(notg))
        if n < A.MIN_TRIALS:
            continue
        keep.append(good.sample(n, random_state=rng.integers(1 << 31)))
        keep.append(notg.sample(n, random_state=rng.integers(1 << 31)))
    return pd.concat(keep, ignore_index=True)


def main():
    df = A.load_anchor_trials()
    filt = A.filter_trials(C.SESSION_SETS[SESSION_KEY](df))
    matched = _match_n(filt)
    good = matched[matched['good_trial'].astype(bool)]
    notg = matched[~matched['good_trial'].astype(bool)]

    best_good = _best_ref(good, GOOD_REFS)
    best_notg = _best_ref(notg, ALL_REFS)

    # headline: not-good stratum, per-mouse median CV of cue_on vs last_BG_lick
    sc_notg = A.per_session_cv(notg, refs={r: A.TIMING_REFS[r]
                                           for r in ['cue_on', 'last_BG_lick']})
    pm_notg = (sc_notg.groupby(['mouse', 'reference'])['cv'].median()
               .unstack('reference'))

    rows = []
    for mouse in best_good:
        if mouse not in best_notg:
            continue
        g_grp, g_ref, _ = best_good[mouse]
        _, ng_ref, _ = best_notg[mouse]
        rows.append({
            'mouse': mouse, 'group': g_grp,
            'best_good': g_ref, 'best_notgood': ng_ref,
            'flip': g_ref != ng_ref,
            'cv_cue_on_notgood': pm_notg.loc[mouse, 'cue_on'] if mouse in pm_notg.index else np.nan,
            'cv_BGlick_notgood': pm_notg.loc[mouse, 'last_BG_lick'] if mouse in pm_notg.index else np.nan,
        })
    out = pd.DataFrame(rows)
    out['BGlick_beats_cueon'] = out['cv_BGlick_notgood'] < out['cv_cue_on_notgood']
    path = os.path.join(A.RESULTS_DIR, 'conditional_anchor.csv')
    out.to_csv(path, index=False)
    print(f"Saved {path}  (matched-n per mouse)\n")

    print("=== best anchor by trial-type stratum ===")
    for g in C.GROUP_ORDER:
        s = out[out['group'] == g]
        print(f"\n{C.GROUP_LABELS[g]} (n={len(s)}):")
        print("  good-trial best_ref:    ", s['best_good'].value_counts().to_dict())
        print("  not-good best_ref:      ", s['best_notgood'].value_counts().to_dict())
        print(f"  anchor FLIPS good->not-good: {int(s['flip'].sum())}/{len(s)}")
        d = (s['cv_cue_on_notgood'] - s['cv_BGlick_notgood']).dropna()
        p = wilcoxon(d, alternative='greater')[1] if len(d) >= 5 else np.nan
        print(f"  not-good: last_BG_lick beats cue_on in {int(s['BGlick_beats_cueon'].sum())}/{len(s)} "
              f"(paired Wilcoxon cue_on>BG p={p:.4f})")

    # figure: stratum best_ref + paired cue_on vs BG-lick CV in not-good
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    refs_seen = sorted(set(out['best_good']) | set(out['best_notgood']))
    x = np.arange(len(refs_seen))
    width = 0.38
    for k, col in enumerate(['best_good', 'best_notgood']):
        counts = out[col].value_counts()
        ax.bar(x + (k - 0.5) * width, [counts.get(r, 0) for r in refs_seen], width,
               label=col, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(refs_seen, rotation=40, ha='right', fontsize=7)
    ax.set_ylabel('n mice'); ax.set_title('Item 5 — best anchor by trial type')
    ax.legend(fontsize=8)

    ax = axes[1]
    for _, r in out.iterrows():
        ax.plot([0, 1], [r['cv_cue_on_notgood'], r['cv_BGlick_notgood']],
                color=C.PALETTE[r['group']], alpha=0.4, lw=1)
        ax.scatter([0, 1], [r['cv_cue_on_notgood'], r['cv_BGlick_notgood']],
                   color=C.PALETTE[r['group']], s=20, zorder=3)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['cue_on', 'last_BG_lick'])
    ax.set_ylabel('median session CV (not-good trials)')
    ax.set_title('Not-good trials: cue_on vs restart-lick anchor')
    fig.tight_layout()
    fpath = os.path.join(A.FIG_DIR, 'conditional_anchor.png')
    fig.savefig(fpath, dpi=200); plt.close(fig)
    print(f"\n  saved {fpath}")


if __name__ == '__main__':
    main()
