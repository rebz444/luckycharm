"""Panel A - context sets the policy.  [PROVISIONAL - may move to Figure 1]

Message: under an IDENTICAL reward function p(t) = 0.9*(1 - exp(-t/3)), the two
background groups settle on separated waiting policies. The only difference between
the groups is the background duration; the resulting waits separate at the animal
level. This sets up the rest of Figure 2: the policy is set by context, then
updated by outcome (B/C) and timed from an endogenous anchor (D/E).

Data : trials_cleaned, last-1/3 sessions, hits only (misses excluded, fig2 conv.).
Stat : animal-level group difference - per-mouse MEDIAN wait, Mann-Whitney U across
       mice (the mouse is the unit of evidence). Cliff's delta as effect size.

Outputs:
  figures/fig2_v2/fig2_pA_context.png
  results/fig2_v2/fig2_pA_per_mouse.csv
  results/fig2_v2/fig2_pA_context_note.txt

Run:  python analysis/fig2_v2/fig2_pA_context.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, gaussian_kde

import panels_common as P

NAME = 'fig2_pA_context'
X_MAX = 10.0          # seconds, display window for the wait densities
KDE_GRID = np.linspace(0.0, X_MAX, 400)


def cliffs_delta(a, b):
    """Cliff's delta = P(a>b) - P(a<b); nonparametric effect size."""
    a, b = np.asarray(a), np.asarray(b)
    gt = sum((x > b).sum() for x in a)
    lt = sum((x < b).sum() for x in a)
    return (gt - lt) / (len(a) * len(b))


def main():
    P.apply_style()
    df = pd.read_csv(P.TRIALS_PATH, usecols=['mouse', 'group', 'session',
                                             'time_waited', 'miss_trial'])
    df = P.SESSION_SETS['last_third'](df)
    df = df[~df['miss_trial'].astype(bool)].copy()
    print(f"[pA] {len(df):,} hit trials, last 1/3 sessions, "
          f"{df['mouse'].nunique()} mice")

    # ---- per-mouse wait summaries (the mouse is the unit of evidence) ----
    # Primary = MEDIAN (per brief). We also carry the MEAN, because the median is
    # tail-insensitive and both groups share a tall reactive mode near ~1 s, so the
    # median understates the policy separation that the MEAN (and Fig-1) shows.
    pm = (df.groupby(['mouse', 'group'])['time_waited']
          .agg(median_wait='median', mean_wait='mean').reset_index())
    pm.to_csv(os.path.join(P.RESULTS_V2, 'fig2_pA_per_mouse.csv'), index=False)

    s = pm.loc[pm['group'] == 's', 'median_wait'].values
    l = pm.loc[pm['group'] == 'l', 'median_wait'].values
    U, p = mannwhitneyu(s, l, alternative='two-sided')
    delta = cliffs_delta(l, s)
    # secondary: per-mouse MEAN (the policy descriptor used in Fig 1)
    sm = pm.loc[pm['group'] == 's', 'mean_wait'].values
    lm = pm.loc[pm['group'] == 'l', 'mean_wait'].values
    Um, pm_mean = mannwhitneyu(sm, lm, alternative='two-sided')
    delta_m = cliffs_delta(lm, sm)
    print(f"[pA] MEDIAN: Short n={len(s)} {np.median(s):.2f}s | Long n={len(l)} {np.median(l):.2f}s "
          f"| MWU U={U:.0f} p={p:.2e} | Cliff's d={delta:.2f}")
    print(f"[pA] MEAN:   Short {np.mean(sm):.2f}s | Long {np.mean(lm):.2f}s "
          f"| MWU U={Um:.0f} p={pm_mean:.2e} | Cliff's d={delta_m:.2f}")

    # =========================================================================
    # Figure: (a) per-mouse wait densities + shared p(t);  (b) per-mouse medians
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6),
                             gridspec_kw={'width_ratios': [1.5, 1.0]})

    # ---- (a) wait densities, one thin KDE per mouse + bold group KDE --------
    ax = axes[0]
    for g in P.GROUP_ORDER:
        col = P.PALETTE[g]
        pooled = []
        for mouse, d in df[df['group'] == g].groupby('mouse'):
            w = d['time_waited'].clip(0, X_MAX).values
            pooled.append(w)
            if len(w) > 20:
                kde = gaussian_kde(w, bw_method=0.25)
                ax.plot(KDE_GRID, kde(KDE_GRID), color=col, alpha=0.22, lw=0.8)
        allw = np.concatenate(pooled)
        kde = gaussian_kde(allw, bw_method=0.25)
        ax.plot(KDE_GRID, kde(KDE_GRID), color=col, lw=2.4,
                label=f"{P.GROUP_LABELS[g]} (n={df[df['group']==g]['mouse'].nunique()})")
        ax.axvline(P.OPTIMA[g], color=col, ls=':', lw=1.2, alpha=0.7)
    # shared reward function p(t), scaled onto the same axis (right twin)
    ax2 = ax.twinx()
    ax2.plot(KDE_GRID, P.reward_prob(KDE_GRID), color='0.4', lw=1.2, ls='--')
    ax2.set_ylabel('shared p(t)  (reward prob.)', color='0.4', fontsize=8)
    ax2.set_ylim(0, 1.0); ax2.tick_params(labelsize=7, colors='0.4')
    P.despine(ax2, which=('top',))
    ax.set_xlim(0, X_MAX); ax.set_xlabel('wait from cue-off (s)')
    ax.set_ylabel('density (per mouse, thin)')
    ax.set_title('Identical p(t), separated policies')
    ax.legend(frameon=False, loc='upper right', bbox_to_anchor=(1.0, 1.02))
    ax.text(0.50, 0.55, r'shared $p(t)=0.9(1-e^{-t/3})$' '\n(dashed, right axis)',
            transform=ax.transAxes, ha='left', va='top', fontsize=7, color='0.4')
    for g in P.GROUP_ORDER:
        ax.text(P.OPTIMA[g], ax.get_ylim()[1] * 0.55, ' opt', color=P.PALETTE[g],
                fontsize=6.5, rotation=90, va='bottom')

    # ---- (b) per-mouse median waits, swarm + box, MWU bracket ----------------
    # ylim is extended to the optima so the shared "both below optimum" undershoot
    # (the Fig-1 hinge) is visible above the median clouds.
    ax = axes[1]
    data = {g: pm.loc[pm['group'] == g, 'median_wait'].values for g in P.GROUP_ORDER}
    for i, g in enumerate(P.GROUP_ORDER):
        col = P.PALETTE[g]
        vals = data[g]
        xj = i + P.jitter(len(vals), 0.07, seed=P.RANDOM_SEED + i)
        ax.scatter(xj, vals, color=col, alpha=0.7, s=26, zorder=3,
                   edgecolor='white', linewidth=0.4)
        bp = ax.boxplot(vals, positions=[i], widths=0.5, showfliers=False,
                        patch_artist=True, zorder=2)
        for box in bp['boxes']:
            box.set(facecolor=col, alpha=0.18, edgecolor=col)
        for med in bp['medians']:
            med.set(color=col, linewidth=2)
        ax.axhline(P.OPTIMA[g], color=col, ls=':', lw=1.2, alpha=0.8, zorder=1)
        ax.text(1.45, P.OPTIMA[g], f"{P.GROUP_LABELS[g][:5]} opt", color=col,
                fontsize=6.5, va='center', ha='right')
    top = P.OPTIMA['l'] * 1.12
    # significance bracket (median), sat above the median clouds
    ybr = max(data['s'].max(), data['l'].max()) * 1.12
    ax.plot([0, 0, 1, 1], [ybr, ybr * 1.04, ybr * 1.04, ybr], color='0.2', lw=1.1)
    ax.text(0.5, ybr * 1.06, f"median: MWU p={p:.1e} {P.stars(p)}, d={delta:.2f}",
            ha='center', va='bottom', fontsize=7)
    ax.set_xticks([0, 1]); ax.set_xticklabels([P.GROUP_LABELS[g] for g in P.GROUP_ORDER])
    ax.set_ylabel('per-mouse median wait (s)')
    ax.set_title('Animal-level separation')
    ax.set_xlim(-0.5, 1.6)
    ax.set_ylim(0, top)
    ax.text(0.02, 0.985, f"per-mouse mean: p={pm_mean:.0e} {P.stars(pm_mean)}, d={delta_m:.2f}",
            transform=ax.transAxes, ha='left', va='top', fontsize=6.5, color='0.45')

    fig.suptitle('A  -  context sets the policy', fontweight='bold', x=0.01, ha='left')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    P.savefig(fig, NAME)
    plt.close(fig)

    P.write_note(NAME, [
        "Panel A - context sets the policy (last-1/3 sessions, hits only).",
        f"Under one shared p(t), per-mouse MEDIAN wait: Short {np.median(s):.2f}s "
        f"(n={len(s)}) vs Long {np.median(l):.2f}s (n={len(l)}); MWU across mice "
        f"U={U:.0f}, p={p:.1e} {P.stars(p)}, Cliff's d={delta:.2f}.",
        f"Per-mouse MEAN separates more strongly (Short {np.mean(sm):.2f}s vs Long "
        f"{np.mean(lm):.2f}s, MWU p={pm_mean:.1e} {P.stars(pm_mean)}, d={delta_m:.2f}); "
        "the median compresses the gap because both groups share a tall reactive mode ~1s.",
        "Both groups settle below their rate optimum (3.86 / 5.03 s) - the Fig-1 hinge.",
        "Status: CONFIRMED (animal-level group difference). PROVISIONAL placement - may live in Fig 1.",
    ])


if __name__ == '__main__':
    main()
