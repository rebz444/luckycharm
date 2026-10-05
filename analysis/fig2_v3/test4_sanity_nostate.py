"""Sanity check for Test 4: with the STATE LABEL REMOVED, do we reproduce fig2_pD_cv_backbone?

Backbone (fig2_v2/fig2_pD_anchorID.py) result, last-1/3: after reward -> last_reward,
after omission -> last_consumption_lick, for BOTH groups (good & bad); last_BG_lick never wins.

Same data as Test 4 & the backbone: load_anchor_trials -> last_third -> filter_trials.
We compute the per-(group, outcome) winner two ways and compare to the backbone:
  A) per-session CV -> per-mouse median (>=3 sessions)   [BACKBONE method]
  B) pooled within-mouse CV (>= MIN_OBS trials)           [my Test 4 method]
Also reproduce the backbone's exact 8-scenario (group x bg_perf x outcome) with method A.

Run:  python analysis/fig2_v3/test4_sanity_nostate.py
"""
import numpy as np
import pandas as pd

import common_v3 as V
import anchors as A

ANCHORS7 = ['cue_on', 'cue_off', 'last_lick', 'last_lick_bout',
            'last_reward', 'last_BG_lick', 'last_consumption_lick']
MIN_OBS = 20


def _wide_persess(sub):
    sc = A.per_session_cv(sub)
    pm = (sc.groupby(['mouse', 'reference'])['cv'].median().reset_index())
    n = sc.groupby(['mouse', 'reference'])['cv'].apply(lambda x: x.notna().sum()).reset_index(name='n')
    pm = pm.merge(n).query('n >= 3')
    w = pm.pivot_table(index='mouse', columns='reference', values='cv')
    return w[[a for a in ANCHORS7 if a in w.columns]]


def _wide_pooled(sub):
    rows = []
    for mouse, g in sub.groupby('mouse'):
        rec = {'mouse': mouse}
        for anc in ANCHORS7:
            x = g[A.TIMING_REFS[anc]].dropna()
            rec[anc] = (x.std() / x.mean()) if (len(x) >= MIN_OBS and x.mean() != 0) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows).set_index('mouse')


def summarize(wide):
    best = wide.idxmin(axis=1).dropna()
    vc = best.value_counts()
    winner = vc.idxmax()
    return winner, int(vc.get(winner, 0)), len(best), wide.median().sort_values()


def main():
    df = A.load_anchor_trials()
    filt = A.filter_trials(V.SESSION_SETS['last_third'](df)).copy()
    filt['bg_perf'] = np.where(filt['good_trial'].astype(bool), 'good', 'bad')
    filt['prev_outcome'] = np.where(filt['previous_trial_reward'] > 0, 'rewarded', 'omission')
    print(f"[sanity] {len(filt):,} filtered last-1/3 trials, {filt['mouse'].nunique()} mice "
          "(identical load/filter to backbone & Test 4)\n")

    print("=== NO STATE — winner per (group, outcome), backbone target: reward->last_reward, "
          "omission->last_consumption_lick ===")
    for g in V.GROUP_ORDER:
        for oc in ['rewarded', 'omission']:
            sub = filt[(filt['group'] == g) & (filt['prev_outcome'] == oc)]
            wa, na, Na, meda = summarize(_wide_persess(sub))
            wb, nb, Nb, medb = summarize(_wide_pooled(sub))
            print(f"  {V.GROUP_LABELS[g]:8s} after {oc:8s}: "
                  f"A/per-session-median -> {wa:22s} ({na}/{Na}) | "
                  f"B/pooled -> {wb:22s} ({nb}/{Nb})")
            print(f"           medianCV A: " + ", ".join(f"{k}:{v:.2f}" for k, v in meda.items()))
            print(f"           medianCV B: " + ", ".join(f"{k}:{v:.2f}" for k, v in medb.items()))

    print("\n=== reproduce backbone's exact 8 scenarios (method A, group x bg_perf x outcome) ===")
    for g in V.GROUP_ORDER:
        for b in ['good', 'bad']:
            for oc in ['rewarded', 'omission']:
                sub = filt[(filt['group'] == g) & (filt['bg_perf'] == b) & (filt['prev_outcome'] == oc)]
                w, n, N, _ = summarize(_wide_persess(sub))
                print(f"  {g} | {b:4s} | {oc:8s}: {w:22s} ({n}/{N})")


if __name__ == '__main__':
    main()
