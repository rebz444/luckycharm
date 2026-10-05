"""Model-adequacy check — is the kitchen-sink RF near the ALGORITHMIC ceiling?

rf_bridge already shows we are near the FEATURE ceiling (strategy-RF ~ kitchen-RF). This asks
the complementary question needed to claim "best model we can build": are we leaving accuracy
on the table by using a default random forest? Compares, on the SAME kitchen features, same
per-mouse whole-session-held-out CV, log-wait target:

  kitchen-RF       the model used in the figure (80 trees, depth 12, leaf 10)
  kitchen-RF-big   higher-capacity RF (300 trees, depth 24, leaf 2)  -> capacity plateau test
  kitchen-GBM      histogram gradient boosting (different algorithm)  -> algorithm test

If RF-big ~ RF (capacity has plateaued) and GBM ~ RF (no better algorithm helps), the kitchen-RF
is near the achievable ceiling for these features and the ~0.26 R^2 is set by behavioural
stochasticity, not model deficiency.

Output: results/rf_model_adequacy.csv  +  figures/fig2_v2/fig2_features_model_adequacy.png (PNG)

Run:  python analysis/fig2/rf_model_adequacy.py
"""

import os
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor

import common as C
import anchors as A
from rf_bridge import cv_r2, KITCHEN, LOAD_COLS, MIN_TRIALS

# fig2_v2 styling/paths live one dir over
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                'fig2_v2'))
import panels_common as P  # noqa: E402

OUT_CSV = os.path.join(A.RESULTS_DIR, 'rf_model_adequacy.csv')
ORDER = ['kitchen-RF', 'kitchen-RF-big', 'kitchen-GBM']
LABELS = ['kitchen-RF\n(figure)', 'RF\n(higher capacity)', 'grad. boosting\n(other algorithm)']


def model_fns():
    return {
        'kitchen-RF': lambda: (RandomForestRegressor(
            n_estimators=80, max_depth=12, min_samples_leaf=10,
            n_jobs=-1, random_state=C.RANDOM_SEED), None),
        'kitchen-RF-big': lambda: (RandomForestRegressor(
            n_estimators=300, max_depth=24, min_samples_leaf=2,
            n_jobs=-1, random_state=C.RANDOM_SEED), None),
        'kitchen-GBM': lambda: (HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=C.RANDOM_SEED), None),
    }


def compute():
    df = pd.read_csv(C.TRIALS_PATH, usecols=lambda c: c in set(LOAD_COLS))
    df = C.SESSION_SETS['last_third'](df)
    df = df[~df['miss_trial'].astype(bool)].copy()
    for col in ['previous_trial_reward', 'previous_trial_miss_trial']:
        if col in df.columns:
            df[col] = df[col].astype(float)
    feats = [f for f in dict.fromkeys(KITCHEN) if f in df.columns]
    fns = model_fns()
    rows, t0 = [], time.time()
    for (mouse, group), d in df.groupby(['mouse', 'group']):
        if len(d) < MIN_TRIALS:
            continue
        rec = {'mouse': mouse, 'group': group}
        for name, fn in fns.items():
            rec[name] = cv_r2(d, feats, fn)
        rows.append(rec)
        print(f"  {mouse} ({group}): "
              + "  ".join(f"{k} {rec[k]:.3f}" for k in ORDER)
              + f"  ({time.time()-t0:.0f}s)")
    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print(f"\n  saved {OUT_CSV}  ({time.time()-t0:.0f}s)")
    return out


def plot(df):
    P.apply_style()
    fig, ax = plt.subplots(figsize=(3.8, 3.3))
    x = np.arange(len(ORDER))
    for g in P.GROUP_ORDER:
        col = P.PALETTE[g]
        s = df[df['group'] == g]
        for _, r in s.iterrows():
            ax.plot(x, [r[k] for k in ORDER], color=col, alpha=0.28, lw=0.9, zorder=2)
        ax.errorbar(x, [s[k].median() for k in ORDER],
                    yerr=[P.sem(s[k].values) for k in ORDER],
                    fmt='o-', color=col, lw=2.2, capsize=3, zorder=4,
                    markeredgecolor='white', markersize=6,
                    label=f"{P.GROUP_LABELS[g]} (n={len(s)})")
    ax.set_xticks(x); ax.set_xticklabels(LABELS)
    ax.set_xlim(-0.3, len(ORDER) - 0.7)
    ax.set_ylabel(r'held-out $R^2$ on log-wait')
    ax.set_title('RF is near the algorithmic ceiling', fontweight='bold', fontsize=9)
    ax.legend(frameon=False, loc='lower left', fontsize=7)
    # headline: max gain of any alternative over the figure RF
    gain_big = (df['kitchen-RF-big'] - df['kitchen-RF']).median()
    gain_gbm = (df['kitchen-GBM'] - df['kitchen-RF']).median()
    ax.text(0.97, 0.04, f"vs figure RF (median $\\Delta R^2$):\n"
            f"higher-capacity {gain_big:+.3f}, GBM {gain_gbm:+.3f}",
            transform=ax.transAxes, ha='right', va='bottom', fontsize=6.4, color='0.30')
    P.despine(ax)
    fig.tight_layout()
    out = os.path.join(P.FIG_V2, 'fig2_features_model_adequacy.png')
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  saved {out}")


def main():
    df = compute() if not os.path.exists(OUT_CSV) else pd.read_csv(OUT_CSV)
    print("\n=== median held-out R^2 (kitchen features, per mouse) ===")
    for k in ORDER:
        print(f"  {k:16s} {df[k].median():.3f}")
    print(f"\n  median delta vs figure RF: "
          f"higher-capacity {(df['kitchen-RF-big']-df['kitchen-RF']).median():+.3f}, "
          f"GBM {(df['kitchen-GBM']-df['kitchen-RF']).median():+.3f}")
    plot(df)


if __name__ == '__main__':
    main()
