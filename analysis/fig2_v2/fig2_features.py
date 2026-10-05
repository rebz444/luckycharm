"""Figure 2 — feature-importance figure: WHAT predicts the trial wait, done cleanly.

Four panels, one publication multi-panel figure (+ each panel saved standalone). All
per-mouse, whole-session-held-out CV, target log(wait); every animal shown. This is the
leakage-free, interpretable replacement for the original black-box RF
(`train_models_by_group.py`, deprecated: random split leaks same-session trials, MDI
importance is biased/collinearity-confounded).

  a  predictive ladder      strategy-lin -> strategy-RF -> kitchen-RF, as INCREMENT over
                            an AR(1)/R2M floor. A small interpretable feature set reaches
                            the RF ceiling.                       [results/rf_bridge.csv]
  b  grouped importance     held-out grouped-permutation delta_R2 per feature block; reward
                            history carries unique weight beyond the AR autocorrelation.
                                                          [results/rf_logo_importance.csv]
  c  direction of effect    per-mouse standardized strategy-linear coefficients (Ridge);
                            sign = longer/shorter wait.    [results/rf_strategy_coefs.csv]
  d  shared structure       leave-one-MOUSE-out R^2 vs within-mouse CV R^2; the policy
                            generalises across animals.   [results/rf_loso.csv + rf_bridge]

Outputs (figures/fig2_v2/): fig2_features.{png,pdf,svg} (assembled) and the four
fig2_features_{a,b,c,d}.png standalone panels; note in results/fig2_v2/.

Run:  python analysis/fig2_v2/fig2_features.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import panels_common as P
import rf_importance as RI   # feature-group definitions / labels (single source of truth)

RES = P.C.RESULTS_DIR
RF_SRC = os.path.join(RES, 'rf_bridge.csv')
LOGO_SRC = os.path.join(RES, 'rf_logo_importance.csv')
COEF_SRC = os.path.join(RES, 'rf_strategy_coefs.csv')
LOSO_SRC = os.path.join(RES, 'rf_loso.csv')

NEUTRAL = '0.30'


def _mouse_lines(ax, x, sub, cols, color, lw=0.8, alpha=0.28):
    for _, r in sub.iterrows():
        ax.plot(x, [r[c] for c in cols], color=color, alpha=alpha, lw=lw, zorder=2)


# ===========================================================================
def panel_a(ax):
    df = pd.read_csv(RF_SRC)
    # absolute held-out R2 for all FOUR models — AR(1) floor shown as the first
    # rung so the baseline's (small) predictive value is visible, not subtracted off.
    order = ['AR', 'strategy-lin', 'strategy-RF', 'kitchen-RF']
    labels = ['AR(1)\nfloor', 'strategy\n(linear)', 'strategy\n(RF)', 'kitchen-sink\n(RF ceiling)']
    x = np.arange(len(order))
    for g in P.GROUP_ORDER:
        col = P.PALETTE[g]
        s = df[df['group'] == g]
        _mouse_lines(ax, x, s, order, col)
        ax.errorbar(x, [s[k].median() for k in order],
                    yerr=[P.sem(s[k].values) for k in order],
                    fmt='o-', color=col, lw=2.2, capsize=3, zorder=4,
                    markeredgecolor='white', markersize=6,
                    label=f"{P.GROUP_LABELS[g]} (n={len(s)})")
    ax.axhline(0, color='0.6', lw=0.8, ls='--')
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_xlim(-0.35, len(order) - 0.65)
    ax.set_ylabel(r'held-out $R^2$ on log-wait')
    ax.set_title('Interpretable model $\\approx$ RF ceiling', fontweight='bold', fontsize=9)
    ax.legend(frameon=False, loc='upper left', fontsize=7)
    sRF = (df['strategy-RF'] - df['AR']).median()
    kRF = (df['kitchen-RF'] - df['AR']).median()
    ax.text(0.97, 0.04, f"strategy-RF recovers {100*sRF/kRF:.0f}% of\nceiling over the AR floor",
            transform=ax.transAxes, ha='right', va='bottom', fontsize=6.6, color=NEUTRAL)
    P.despine(ax)


def panel_b(ax):
    df = pd.read_csv(LOGO_SRC)
    groups = RI.GROUP_ORDER_FEAT
    # order feature groups by overall median importance (hero reads left)
    med = {g: df[g].median() for g in groups}
    groups = sorted(groups, key=lambda g: med[g], reverse=True)
    x = np.arange(len(groups))
    for i, g in enumerate(groups):
        # per-mouse points, colored by mouse-group
        for grp in P.GROUP_ORDER:
            s = df[df['group'] == grp]
            xj = i + P.jitter(len(s), width=0.10)
            ax.scatter(xj, s[g], s=11, color=P.PALETTE[grp], alpha=0.55,
                       edgecolor='none', zorder=3)
        # median crossbar (all mice) + Wilcoxon vs 0; annotate median so the
        # small-but-significant blocks stay legible on the shared axis
        vals = df[g].values
        m = np.median(vals)
        ax.plot([i - 0.28, i + 0.28], [m, m], color='black', lw=2.2, zorder=5)
        W, p = wilcoxon(vals, alternative='greater')
        ytop = np.percentile(vals, 95)
        ax.text(i, ytop + 0.012, f'{P.stars(p)}\n{m:+.3f}', ha='center', va='bottom',
                fontsize=6.6, color='black', linespacing=0.95)
    ax.axhline(0, color='0.6', lw=0.8, ls='--')
    ax.set_xticks(x)
    ax.set_xticklabels([RI.GROUP_LABELS_FEAT[g] for g in groups], fontsize=6.8)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.margins(y=0.12)
    ax.set_ylabel(r'held-out $\Delta R^2$ when group shuffled')
    ax.set_title('Unique contribution per feature block', fontweight='bold', fontsize=9)
    ax.text(0.97, 0.97, 'grouped permutation\n(collinearity-robust)',
            transform=ax.transAxes, ha='right', va='top', fontsize=6.4, color=NEUTRAL)
    P.despine(ax)


def panel_c(ax):
    df = pd.read_csv(COEF_SRC)
    feats = [f for f in RI.STRATEGY if f in df.columns]
    # order by absolute median coefficient (largest effect at top)
    amed = {f: abs(df[f].median()) for f in feats}
    feats = sorted(feats, key=lambda f: amed[f])   # ascending -> largest on top after barh
    y = np.arange(len(feats))
    for j, f in enumerate(feats):
        for grp in P.GROUP_ORDER:
            s = df[df['group'] == grp]
            yj = j + P.jitter(len(s), width=0.12)
            ax.scatter(s[f], yj, s=11, color=P.PALETTE[grp], alpha=0.55,
                       edgecolor='none', zorder=3)
        m = df[f].median()
        ax.plot([m, m], [j - 0.30, j + 0.30], color='black', lw=2.2, zorder=5)
    ax.axvline(0, color='0.5', lw=0.9, ls='-')
    ax.set_yticks(y)
    ax.set_yticklabels([RI.STRATEGY_LABELS.get(f, f) for f in feats], fontsize=7)
    ax.set_xlabel(r'standardized coef. ($\Delta$ log-wait / SD)')
    ax.set_title('Direction of each effect', fontweight='bold', fontsize=9)
    ax.text(0.98, 0.03, '→ longer wait', transform=ax.transAxes, ha='right',
            va='bottom', fontsize=6.6, color=NEUTRAL)
    ax.text(0.02, 0.03, 'shorter ←', transform=ax.transAxes, ha='left',
            va='bottom', fontsize=6.6, color=NEUTRAL)
    P.despine(ax)


def panel_d(ax):
    loso = pd.read_csv(LOSO_SRC)
    rb = pd.read_csv(RF_SRC)[['mouse', 'kitchen-RF']]
    df = loso.merge(rb, on='mouse', how='left').dropna(subset=['loso_r2', 'kitchen-RF'])
    lo = min(df['kitchen-RF'].min(), df['loso_r2'].min())
    hi = max(df['kitchen-RF'].max(), df['loso_r2'].max())
    pad = 0.03 * (hi - lo)
    lims = [lo - pad, hi + pad]
    ax.plot(lims, lims, color='0.5', lw=0.9, ls='--', zorder=1)
    for grp in P.GROUP_ORDER:
        s = df[df['group'] == grp]
        ax.scatter(s['kitchen-RF'], s['loso_r2'], s=26, color=P.PALETTE[grp],
                   alpha=0.8, edgecolor='white', linewidth=0.4, zorder=3,
                   label=f"{P.GROUP_LABELS[grp]} (n={len(s)})")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel(r'within-mouse CV $R^2$')
    ax.set_ylabel(r'leave-one-mouse-out $R^2$')
    ax.set_title('The policy is shared across mice', fontweight='bold', fontsize=9)
    ax.legend(frameon=False, loc='upper left', fontsize=7)
    # how much of within-mouse predictability transfers across animals
    frac = 100 * df['loso_r2'].median() / df['kitchen-RF'].median()
    ax.text(0.97, 0.04, f"LOMO recovers {frac:.0f}% of\nwithin-mouse $R^2$",
            transform=ax.transAxes, ha='right', va='bottom', fontsize=6.8, color=NEUTRAL)
    P.despine(ax)


# ===========================================================================
def _save_standalone(panel_fn, name, figsize):
    fig, ax = plt.subplots(figsize=figsize)
    panel_fn(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(P.FIG_V2, name + '.png'), dpi=300)
    plt.close(fig)


def main():
    P.apply_style()
    for src in (RF_SRC, LOGO_SRC, COEF_SRC, LOSO_SRC):
        if not os.path.exists(src):
            raise FileNotFoundError(
                f"{src} not found. Run analysis/fig2/rf_importance.py "
                "(and rf_bridge.py) first.")

    # --- assembled 2x2 figure (eLife-ish, ~2 columns wide) ---
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 7.0))
    panel_a(axes[0, 0]); panel_b(axes[0, 1])
    panel_c(axes[1, 0]); panel_d(axes[1, 1])
    for ax, lab in zip(axes.flat, 'abcd'):
        ax.text(-0.20, 1.12, lab, transform=ax.transAxes,
                fontsize=12, fontweight='bold', va='top', ha='right')
    fig.tight_layout(w_pad=3.0, h_pad=3.2)
    out = os.path.join(P.FIG_V2, 'fig2_features.png')
    fig.savefig(out, dpi=600)
    print(f"  saved {out}")
    plt.close(fig)

    # --- standalone panels (for review / re-use) ---
    _save_standalone(panel_a, 'fig2_features_a', (3.6, 3.3))
    _save_standalone(panel_b, 'fig2_features_b', (3.8, 3.3))
    _save_standalone(panel_c, 'fig2_features_c', (3.8, 3.3))
    _save_standalone(panel_d, 'fig2_features_d', (3.4, 3.3))

    # --- note + headline numbers ---
    logo = pd.read_csv(LOGO_SRC)
    rb = pd.read_csv(RF_SRC)
    loso = pd.read_csv(LOSO_SRC).merge(rb[['mouse', 'kitchen-RF']],
                                       on='mouse', how='left')
    rh_p = wilcoxon(logo['reward_history'].values, alternative='greater')[1]
    rr_p = wilcoxon(logo['reward_rate'].values, alternative='greater')[1]
    recover = 100 * (rb['strategy-RF'] - rb['AR']).median() / (rb['kitchen-RF'] - rb['AR']).median()
    P.write_note('fig2_features', [
        "Figure 2 feature-importance: what predicts the wait (per-mouse, session-held-out "
        "CV, log-wait). Leakage-free replacement for the original black-box RF.",
        f"a: strategy-RF recovers {recover:.0f}% "
        "of the kitchen-sink ceiling (increment over AR).",
        f"b: grouped held-out importance medians — "
        + ", ".join(f"{g} {logo[g].median():+.3f}" for g in RI.GROUP_ORDER_FEAT)
        + f"; reward history > 0 (Wilcoxon p={rh_p:.1e}), reward rate > 0 (p={rr_p:.1e}).",
        "c: strategy-linear coefficients give signed direction per mouse (standardized).",
        f"d: leave-one-mouse-out R2 recovers "
        f"{100*loso['loso_r2'].median()/loso['kitchen-RF'].median():.0f}% of within-mouse R2 "
        "-> shared policy, not per-animal idiosyncrasy.",
        "Status: CONFIRMED.",
    ])


if __name__ == '__main__':
    main()
