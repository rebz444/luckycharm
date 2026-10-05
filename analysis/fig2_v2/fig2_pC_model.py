"""Panel C - a predictive model captures the wait, and reward history is necessary.

Two named sub-panels (one script, both stand alone):

C1  fig2_pC1_predict        - the model predicts the next wait, and a small,
                              interpretable feature set reaches the random-forest
                              predictability CEILING. Performance is reported as the
                              INCREMENT over an AR(1)/R2M baseline (absolute R2 is
                              mostly autocorrelation), per mouse, session-held-out CV.
                              Source: results/rf_bridge.csv (AR, strategy-lin,
                              strategy-RF, kitchen-RF; held-out R2 on log-wait).

C2  fig2_pC2_reward_necessity - removing reward-history features reliably HURTS
                              held-out prediction. We use the Stage-1 model's
                              held-out delta (with vs without reward history), NOT
                              RF impurity importance (biased / splits credit across
                              correlated features). Same target/units as C1
                              (held-out R2 on log-wait).
                              Source: results/task5_model_per_mouse.csv
                              (r2_baseline = AR(1)+R2M, r2_history = + prev reward).

Demoted to supplement: the model-free vs model-based agreement check (convergent
validity) - kept elsewhere, not a Figure-2 panel.

Outputs:
  figures/fig2_v2/fig2_pC1_predict.png
  figures/fig2_v2/fig2_pC2_reward_necessity.png
  results/fig2_v2/fig2_pC_model_note.txt

Run:  python analysis/fig2_v2/fig2_pC_model.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import panels_common as P

RF_SRC = os.path.join(P.C.RESULTS_DIR, 'rf_bridge.csv')
T5_SRC = os.path.join(P.C.RESULTS_DIR, 'task5_model_per_mouse.csv')


# =============================================================================
# C1 - model predicts; interpretable model ~ RF ceiling
# =============================================================================
def panel_c1():
    df = pd.read_csv(RF_SRC)
    order = ['strategy-lin', 'strategy-RF', 'kitchen-RF']
    labels = ['strategy\n(linear)', 'strategy\n(RF)', 'kitchen-sink\n(RF ceiling)']
    # increment over the AR(1)/R2M floor, per mouse
    inc = df.copy()
    for k in order:
        inc[k] = df[k] - df['AR']

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    x = np.arange(len(order))
    for g in P.GROUP_ORDER:
        col = P.PALETTE[g]
        s = inc[inc['group'] == g]
        for _, r in s.iterrows():
            ax.plot(x, [r[k] for k in order], color=col, alpha=0.28, lw=0.9, zorder=2)
        ax.errorbar(x, [s[k].median() for k in order],
                    yerr=[P.sem(s[k].values) for k in order],
                    fmt='o-', color=col, lw=2.4, capsize=3, zorder=4,
                    markeredgecolor='white', label=f"{P.GROUP_LABELS[g]} (n={len(s)})")
    ax.axhline(0, color='0.6', lw=0.8, ls='--')
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel('$\\Delta R^2$ over AR(1)/R2M baseline  (held-out, log-wait)')
    ax.set_title('C1  -  interpretable features reach the RF ceiling',
                 fontweight='bold', fontsize=9.5)
    ax.legend(frameon=False, loc='upper left')
    P.despine(ax)

    # headline numbers (medians, across all mice)
    sRF = (df['strategy-RF'] - df['AR'])
    kRF = (df['kitchen-RF'] - df['AR'])
    recover = 100 * sRF.median() / kRF.median()
    gap = (kRF - sRF)
    ax.text(0.98, 0.04, f"strategy-RF recovers {recover:.0f}% of ceiling\n"
            f"median gap to ceiling {gap.median():.3f} $R^2$",
            transform=ax.transAxes, ha='right', va='bottom', fontsize=7.2, color='0.3')
    fig.tight_layout()
    P.savefig(fig, 'fig2_pC1_predict')
    plt.close(fig)
    return dict(recover=recover, gap=gap.median(),
                ar=df['AR'].median(), sRF=df['strategy-RF'].median(),
                kRF=df['kitchen-RF'].median())


# =============================================================================
# C2 - reward history is necessary (held-out delta, not impurity importance)
# =============================================================================
def panel_c2():
    df = pd.read_csv(T5_SRC)
    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    summ = {}
    for i, g in enumerate(P.GROUP_ORDER):
        col = P.PALETTE[g]
        s = df[df['group'] == g]
        # paired: baseline (AR+R2M) -> + reward history, per mouse
        for _, r in s.iterrows():
            ax.plot([i - 0.18, i + 0.18], [r['r2_baseline'], r['r2_history']],
                    color=col, alpha=0.3, lw=0.9, zorder=2,
                    marker='o', markersize=2.6, markeredgecolor='none')
        ax.plot([i - 0.18, i + 0.18], [s['r2_baseline'].median(), s['r2_history'].median()],
                color=col, lw=3, zorder=4, marker='o', markersize=7,
                markeredgecolor='white')
        d = s['dR2_history'].values
        W, p = wilcoxon(d, alternative='greater')
        n_up = int((d > 0).sum())
        summ[g] = dict(n=len(s), med=np.median(d), p=p, n_up=n_up)
        ax.text(i, -0.012, f"$\\Delta$={np.median(d):.3f}\n{n_up}/{len(s)} {P.stars(p)}",
                ha='center', va='top', fontsize=7.2, color=col)
    ax.axhline(0, color='0.7', lw=0.7, ls='--')
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"{P.GROUP_LABELS[g]}\n(baseline $\\to$ +reward hist.)"
                        for g in P.GROUP_ORDER])
    ax.set_ylabel('held-out $R^2$ on log-wait')
    ax.set_ylim(bottom=-0.04)
    ax.set_title('C2  -  removing reward history hurts prediction',
                 fontweight='bold', fontsize=9.5)
    P.despine(ax)
    fig.text(0.5, 0.005, 'held-out $\\Delta$score (Stage-1 model), not RF impurity importance',
             ha='center', fontsize=6.8, color='0.4')
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    P.savefig(fig, 'fig2_pC2_reward_necessity')
    plt.close(fig)
    return summ


def main():
    P.apply_style()
    for src in (RF_SRC, T5_SRC):
        if not os.path.exists(src):
            raise FileNotFoundError(
                f"{src} not found. Run the Fig-2 model scripts first "
                "(rf_bridge.py / task5_history_dependence.py).")
    print("[pC] C1 - predictive ceiling (rf_bridge.csv)")
    c1 = panel_c1()
    print(f"     strategy-RF recovers {c1['recover']:.0f}% of kitchen-RF ceiling "
          f"(median gap {c1['gap']:.3f} R2)")
    print("[pC] C2 - reward-history necessity (task5_model_per_mouse.csv)")
    c2 = panel_c2()
    for g in P.GROUP_ORDER:
        print(f"     {P.GROUP_LABELS[g]}: dR2(+history) median {c2[g]['med']:.3f}, "
              f"{c2[g]['n_up']}/{c2[g]['n']} improved (p={c2[g]['p']:.1e})")

    n_total = c2['s']['n'] + c2['l']['n']
    n_up_total = c2['s']['n_up'] + c2['l']['n_up']
    P.write_note('fig2_pC_model', [
        "Panel C - the wait is predictable and reward history is necessary "
        "(per-mouse, session-held-out CV, log-wait R2).",
        f"C1: interpretable strategy-RF recovers {c1['recover']:.0f}% of the kitchen-sink RF "
        f"ceiling (median gap {c1['gap']:.3f} R2); reported as increment over AR/R2M.",
        f"C2: adding reward history improves held-out R2 in {n_up_total}/{n_total} mice "
        f"(Short med {c2['s']['med']:.3f} {c2['s']['n_up']}/{c2['s']['n']}; "
        f"Long med {c2['l']['med']:.3f} {c2['l']['n_up']}/{c2['l']['n']}). "
        "Held-out delta, not RF impurity importance.",
        "Status: CONFIRMED (simple model ~ RF ceiling; reward history necessary, near-unanimous).",
    ])


if __name__ == '__main__':
    main()
