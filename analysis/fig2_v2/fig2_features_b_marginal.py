"""Alternative Panel b — MARGINAL-over-AR feature-block importance (standalone, for review).

Panel b (rf_importance.py) measures each block's UNIQUE contribution given everything else
(grouped permutation on the kitchen-sink RF). That is conservative for reward, because the
recent-wait setpoint already absorbs reward history.

This panel measures the COMPLEMENTARY quantity: how much each block adds ON TOP OF the AR(1)
floor alone — held-out delta_R2 = R2(AR + block) - R2(AR). Reward is credited before the
setpoint absorbs it, so the reward / reward-rate bars come out much larger. This is the
all-blocks generalisation of the C2 reward-necessity result.

Honest framing: marginal-over-AR DOUBLE-COUNTS variance shared between blocks (each block gets
full credit for what it shares with the others), so bars do NOT sum to the total and are a
generous attribution. Panel b (unique) is the conservative attribution. The two BRACKET each
block's true contribution.

Per-mouse, whole-session-held-out GroupKFold CV, target log(wait), last-1/3 sessions, hits only
(identical CV to rf_bridge / rf_importance).

Outputs:
  results/rf_marginal_importance.csv
  figures/fig2_v2/fig2_features_b_marginal.png   (PNG only)

Run:  python analysis/fig2_v2/fig2_features_b_marginal.py
"""

import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestRegressor

import panels_common as P
import rf_importance as RI                 # FEATURE_GROUPS, labels, RF_KW
from rf_bridge import cv_r2, LOAD_COLS, MIN_TRIALS

AR_FEATS = ['previous_trial_time_waited']  # the AR(1) floor (same term rf_bridge uses)
RF_FN = lambda: (RandomForestRegressor(**RI.RF_KW), None)
OUT_CSV = os.path.join(P.C.RESULTS_DIR, 'rf_marginal_importance.csv')
NEUTRAL = '0.30'


def compute():
    df = pd.read_csv(P.C.TRIALS_PATH, usecols=lambda c: c in set(LOAD_COLS))
    df = P.C.SESSION_SETS['last_third'](df)
    df = df[~df['miss_trial'].astype(bool)].copy()
    for col in ['previous_trial_reward', 'previous_trial_miss_trial']:
        if col in df.columns:
            df[col] = df[col].astype(float)

    mice = [(mo, g) for (mo, g), d in df.groupby(['mouse', 'group'])
            if len(d) >= MIN_TRIALS]
    print(f"[marginal] {len(mice)} mice; delta_R2 = R2(AR+block) - R2(AR), per mouse")

    rows, t0 = [], time.time()
    for k, (mouse, group) in enumerate(mice, 1):
        d = df[df['mouse'] == mouse]
        r2_ar = cv_r2(d, AR_FEATS, RF_FN)
        rec = {'mouse': mouse, 'group': group, 'r2_AR': r2_ar}
        for blk, cols in RI.FEATURE_GROUPS.items():
            # recent_wait already contains the AR term; others are AR + block
            feats = cols if blk == 'recent_wait' else AR_FEATS + cols
            feats = [f for f in feats if f in d.columns]
            rec[blk] = cv_r2(d, feats, RF_FN) - r2_ar
        rows.append(rec)
        print(f"  [{k:2d}/{len(mice)}] {mouse} ({group}) AR={r2_ar:.3f}  "
              + "  ".join(f"{b.split('_')[0]}+{rec[b]:.3f}" for b in RI.GROUP_ORDER_FEAT)
              + f"  ({time.time()-t0:.0f}s)")
    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print(f"\n  saved {OUT_CSV}  ({time.time()-t0:.0f}s)")
    return out


def plot(df):
    P.apply_style()
    groups = sorted(RI.GROUP_ORDER_FEAT, key=lambda g: df[g].median(), reverse=True)
    fig, ax = plt.subplots(figsize=(3.8, 3.3))
    x = np.arange(len(groups))
    for i, g in enumerate(groups):
        for grp in P.GROUP_ORDER:
            s = df[df['group'] == grp]
            ax.scatter(i + P.jitter(len(s), width=0.10), s[g], s=11,
                       color=P.PALETTE[grp], alpha=0.55, edgecolor='none', zorder=3)
        vals = df[g].values
        m = np.median(vals)
        ax.plot([i - 0.28, i + 0.28], [m, m], color='black', lw=2.2, zorder=5)
        p = wilcoxon(vals, alternative='greater')[1]
        ax.text(i, np.percentile(vals, 95) + 0.012, f'{P.stars(p)}\n{m:+.3f}',
                ha='center', va='bottom', fontsize=6.6, color='black', linespacing=0.95)
    ax.axhline(0, color='0.6', lw=0.8, ls='--')
    ax.set_xticks(x)
    ax.set_xticklabels([RI.GROUP_LABELS_FEAT[g] for g in groups], fontsize=6.8)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.margins(y=0.12)
    ax.set_ylabel(r'held-out $\Delta R^2$ added to AR(1) floor')
    ax.set_title('Marginal contribution over AR(1)', fontweight='bold', fontsize=9)
    ax.text(0.97, 0.97, 'added to AR floor\n(generous; blocks overlap)',
            transform=ax.transAxes, ha='right', va='top', fontsize=6.4, color=NEUTRAL)
    P.despine(ax)
    fig.tight_layout()
    out = os.path.join(P.FIG_V2, 'fig2_features_b_marginal.png')
    fig.savefig(out, dpi=300)
    print(f"  saved {out}")
    plt.close(fig)


def main():
    df = compute() if not os.path.exists(OUT_CSV) else pd.read_csv(OUT_CSV)
    print("\n=== marginal-over-AR (median delta_R2), with unique (panel b) for contrast ===")
    uniq = pd.read_csv(os.path.join(P.C.RESULTS_DIR, 'rf_logo_importance.csv'))
    for g in RI.GROUP_ORDER_FEAT:
        p = wilcoxon(df[g].values, alternative='greater')[1]
        print(f"  {g:15s}  marginal {df[g].median():+.3f} (p={p:.1e}, {(df[g]>0).sum()}/{len(df)}) "
              f"| unique {uniq[g].median():+.3f}")
    plot(df)


if __name__ == '__main__':
    main()
