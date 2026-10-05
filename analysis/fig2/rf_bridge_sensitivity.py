"""Sensitivity check — does the predictive ladder improve with MORE trials per mouse?

Reruns the exact rf_bridge ladder (AR / strategy-lin / strategy-RF / kitchen-RF; per-mouse,
whole-session-held-out GroupKFold CV, log-wait) on ALL sessions instead of only the last 1/3.
Rebekah's hypothesis: more samples per mouse may tighten the per-mouse RF and raise R^2.

Caveat to keep in mind when reading: all-sessions folds in early/learning behaviour, which is
more heterogeneous and breaks the Fig-1 "trained behaviour" definition — so a change in R^2 can
reflect a change in the *population*, not just sample size. This is a robustness supplement, not
the main analysis.

Output: results/rf_bridge_all_sessions.csv  + console comparison vs results/rf_bridge.csv

Run:  python analysis/fig2/rf_bridge_sensitivity.py
"""

import os
import time

import numpy as np
import pandas as pd

import common as C
import anchors as A
from rf_bridge import models, cv_r2, LOAD_COLS, MIN_TRIALS

MODEL_ORDER = ['AR', 'strategy-lin', 'strategy-RF', 'kitchen-RF']


def run(session_set):
    df = pd.read_csv(C.TRIALS_PATH, usecols=lambda c: c in set(LOAD_COLS))
    df = C.SESSION_SETS[session_set](df)
    df = df[~df['miss_trial'].astype(bool)].copy()
    for col in ['previous_trial_reward', 'previous_trial_miss_trial']:
        if col in df.columns:
            df[col] = df[col].astype(float)

    mods = models()
    rows, t0 = [], time.time()
    for (mouse, group), d in df.groupby(['mouse', 'group']):
        if len(d) < MIN_TRIALS:
            continue
        rec = {'mouse': mouse, 'group': group, 'n': len(d)}
        for name, (feats, fn) in mods.items():
            feats = [f for f in feats if f in d.columns]
            rec[name] = cv_r2(d, feats, fn)
        rows.append(rec)
        print(f"  {mouse} ({group}) n={len(d):6d}: "
              + "  ".join(f"{k} {rec[k]:.3f}" for k in mods)
              + f"  ({time.time()-t0:.0f}s)")
    return pd.DataFrame(rows)


def main():
    print("[sensitivity] rf_bridge ladder on ALL sessions (hits only, per-mouse)")
    res = run('all_sessions')
    res.to_csv(os.path.join(A.RESULTS_DIR, 'rf_bridge_all_sessions.csv'), index=False)

    last = pd.read_csv(os.path.join(A.RESULTS_DIR, 'rf_bridge.csv'))
    print("\n=== median held-out R^2: ALL sessions vs LAST 1/3 ===")
    for k in MODEL_ORDER:
        a, b = res[k].median(), last[k].median()
        print(f"  {k:14s} all {a:.3f}  vs  last1/3 {b:.3f}   (delta {a-b:+.3f})")
    print("\n  per-group kitchen-RF:")
    for g in C.GROUP_ORDER:
        a = res[res['group'] == g]['kitchen-RF'].median()
        b = last[last['group'] == g]['kitchen-RF'].median()
        print(f"    {C.GROUP_LABELS[g]:9s} all {a:.3f}  vs  last1/3 {b:.3f}   (delta {a-b:+.3f})")
    print(f"\n  median trials/mouse: all {res['n'].median():.0f}  vs  last1/3 {last['n'].median():.0f}")


if __name__ == '__main__':
    main()
