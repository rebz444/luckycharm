"""K=3 GLM-HMM figures for the committee meeting.

Three standalone PNGs, built entirely from already-saved fits (no refitting):
  glmhmm_A_model_selection.png  -- why K=3 (CV log-lik + reproducibility)
  glmhmm_B_state_profiles.png   -- what the states ARE (behavioural identity)
  glmhmm_C_state_weights.png    -- what the states COMPUTE (the GLM weights; spine sec 4.5)

Sources (all in RESULTS):
  task6_model_selection_logwait.csv   cvll_null / cvll_glm_K1 / cvll_K2 / cvll_K3, per mouse
  k{2,3}_alltrials_stability.csv      mean_ari per mouse
  k3_alltrials_behavior.csv           occupancy, mean_wait, reward_rate, mean_pos, next_miss_rate, bg_licks
  k3_alltrials_weights.csv            per-state GLM weights (12 inputs)

Convention: per-mouse statistic, then aggregate across mice. Every mouse is shown.
Run:  conda activate LUCKYCHARM && python analysis/fig2_v4/plot_glmhmm_k3.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path

RESULTS = Path('/Users/rebekahzhang/data/behavior_data/analysis/results')
FIGS = Path('/Users/rebekahzhang/data/behavior_data/analysis/figures/fig2_v4')
FIGS.mkdir(parents=True, exist_ok=True)

PALETTE = {'s': '#ffb400', 'l': '#9080ff'}
GNAME = {'s': 'Short BG', 'l': 'Long BG'}
# States are ordered by mean wait (0 = shortest) in the _alltrials files.
SLABEL = {0: 'cue-aiming', 1: 'engaged', 2: 'satiated'}
SX = [0, 1, 2]

plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})


def stars(p):
    return '***' if p < 1e-3 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'


def per_mouse_lines(ax, piv, color, label=None):
    """piv: mice x 3 states. Draw every mouse faint + group median bold."""
    for _, row in piv.iterrows():
        ax.plot(SX, row[SX].values, '-', color=color, alpha=0.28, lw=0.8,
                marker='o', ms=2.2, mew=0, zorder=1)
    med = piv[SX].median()
    ax.plot(SX, med.values, '-', color=color, lw=2.4, marker='o', ms=6,
            mec='k', mew=0.7, zorder=3, label=label)
    return med


def note_clipped(ax, piv_list, lo, hi):
    """Annotate how many mice fall outside a clipped y-range (we still plot them)."""
    n = sum(int(((p[SX] < lo) | (p[SX] > hi)).any(axis=1).sum()) for p in piv_list)
    if n:
        ax.text(0.97, 0.03, f'{n} mouse off-scale', transform=ax.transAxes,
                fontsize=6, va='bottom', ha='right', color='0.45', style='italic')


# ============================================================ A. model selection
def _ari_panel(ax, st, title, letter):
    """Per-mouse ARI, K=2 vs K=3, split by group. The group split is the reproducible fact;
    the POOLED number flips between fits, so we never show it."""
    for _, r in st.iterrows():
        ax.plot([0, 1], [r['ari_k2'], r['ari_k3']], '-', color=PALETTE[r['group']],
                alpha=0.28, lw=0.8, marker='o', ms=2.2, mew=0, zorder=1)
    means = {}
    for g in ['s', 'l']:
        sub = st[st.group == g]
        m2, m3 = sub['ari_k2'].mean(), sub['ari_k3'].mean()
        means[g] = (m2, m3)
        ax.plot([0, 1], [m2, m3], '-', color=PALETTE[g], lw=2.4, marker='o', ms=6,
                mec='k', mew=0.7, zorder=3, label=GNAME[g])
    ax.set_xticks([0, 1]); ax.set_xticklabels(['K=2', 'K=3']); ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(0, 1)
    ax.set_ylabel('reproducibility across random inits\n(mean adjusted Rand index)')
    ax.set_title(f'{letter}. {title}', loc='left')
    ax.legend(frameon=False, loc='lower left', fontsize=6.5)
    return means


def fig_a():
    ms = pd.read_csv(RESULTS / 'task6_model_selection_logwait.csv')

    # Reproducibility, CAPPED fit (same fit as the likelihood panels) -- task6_k_selection.csv
    ks = pd.read_csv(RESULTS / 'task6_k_selection.csv')
    ks = ks[(ks.target == 'logwait') & (ks.K.isin([2, 3]))]
    cap = ks.pivot_table(index=['mouse', 'group'], columns='K', values='ari').reset_index()
    cap.columns = ['mouse', 'group', 'ari_k2', 'ari_k3']

    # Reproducibility, UNCAPPED (all-sessions) fit -- the labels the figure actually uses
    u2 = pd.read_csv(RESULTS / 'k2_alltrials_stability.csv')[['mouse', 'group', 'mean_ari']]
    u3 = pd.read_csv(RESULTS / 'k3_alltrials_stability.csv')[['mouse', 'group', 'mean_ari']]
    unc = u2.merge(u3, on=['mouse', 'group'], suffixes=('_k2', '_k3'))
    unc.columns = ['mouse', 'group', 'ari_k2', 'ari_k3']

    fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.1))

    # A -- held-out log-likelihood ladder, per mouse
    ax = axes[0]
    cols = ['cvll_null', 'cvll_glm_K1', 'cvll_K2', 'cvll_K3']
    names = ['null', '1-state\nGLM', 'K=2', 'K=3']
    x = np.arange(4)
    for _, r in ms.iterrows():
        ax.plot(x, r[cols].values.astype(float), '-', color=PALETTE[r['group']],
                alpha=0.25, lw=0.8, marker='o', ms=2, mew=0)
    for g in ['s', 'l']:
        sub = ms[ms.group == g]
        ax.plot(x, sub[cols].mean().values, '-', color=PALETTE[g], lw=2.4,
                marker='o', ms=6, mec='k', mew=0.7, label=GNAME[g])
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel('held-out log-likelihood\n(nats/trial, higher = better)')
    ax.set_title('A   Held-out log-likelihood', loc='left')
    ax.legend(frameon=False, loc='lower right')

    # B -- per-mouse delta (K3 - K2)
    ax = axes[1]
    ms['d32'] = ms['cvll_K3'] - ms['cvll_K2']
    npos = (ms['d32'] > 0).sum()
    for i, g in enumerate(['s', 'l']):
        sub = ms[ms.group == g]
        jit = np.random.RandomState(0).normal(0, 0.06, len(sub))
        ax.scatter(i + jit, sub['d32'], s=24, color=PALETTE[g], alpha=0.8,
                   edgecolor='k', linewidth=0.3, zorder=3)
        ax.hlines(sub['d32'].median(), i - 0.28, i + 0.28, color='k', lw=2, zorder=4)
    ax.axhline(0, color='0.5', lw=0.9, ls='--', zorder=1)
    ax.set_xticks([0, 1]); ax.set_xticklabels([GNAME['s'], GNAME['l']])
    ax.set_ylabel(r'$\Delta$ held-out log-lik  (K=3 $-$ K=2)')
    ax.set_title(r'B   $\Delta$ held-out log-lik (K=3 $-$ K=2)', loc='left')
    ax.text(0.5, 0.02, f'{npos}/{len(ms)} mice > 0', transform=ax.transAxes,
            fontsize=7, ha='center', va='bottom', color='0.3')

    # C, D -- reproducibility in BOTH fits (they disagree pooled; the group split does not)
    mc = _ari_panel(axes[2], cap, 'Reproducibility (training-session fit)', 'C')
    mu = _ari_panel(axes[3], unc, 'Reproducibility (all-sessions fit)', 'D')

    fig.tight_layout()
    fig.savefig(FIGS / 'glmhmm_A_model_selection.png')
    plt.close(fig)

    print(f"[A] held-out LL means: null {ms.cvll_null.mean():.3f}  1-GLM {ms.cvll_glm_K1.mean():.3f}  "
          f"K2 {ms.cvll_K2.mean():.3f}  K3 {ms.cvll_K3.mean():.3f}")
    print(f"[A] K3 > K2 in {npos}/{len(ms)} mice")
    for lab, m, tab in [('capped   ', mc, cap), ('uncapped ', mu, unc)]:
        pooled = (tab['ari_k2'].mean(), tab['ari_k3'].mean())
        print(f"[A] ARI {lab}: Short {m['s'][0]:.3f}->{m['s'][1]:.3f}   "
              f"Long {m['l'][0]:.3f}->{m['l'][1]:.3f}   (pooled {pooled[0]:.3f}->{pooled[1]:.3f}, "
              f"NOT shown -- it flips between fits)")


# ============================================================ B. state profiles
METRICS = [
    ('mean_wait', 'mean wait (s)', ''),
    ('mean_bg_licks', 'background licks / trial', ''),
    ('reward_rate', 'fraction rewarded', ''),
    ('mean_pos', 'position in session (0–1)', ''),
    ('next_miss_rate', 'next-trial miss rate', ''),
    ('occupancy', 'occupancy (fraction of trials)', ''),
]


MISS_FLOOR = 2e-4  # some mice have an exact-zero next-miss rate; log axis needs a floor


def fig_b():
    b = pd.read_csv(RESULTS / 'k3_alltrials_behavior.csv')
    b['next_miss_rate'] = b['next_miss_rate'].clip(lower=MISS_FLOOR)
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 5.2))

    for ax, (col, ylab, ttl) in zip(axes.ravel(), METRICS):
        pivs = []
        for g in ['s', 'l']:
            piv = b[b.group == g].pivot(index='mouse', columns='mode', values=col)
            pivs.append(piv)
            per_mouse_lines(ax, piv, PALETTE[g], label=GNAME[g] if col == 'mean_wait' else None)
        ax.set_xticks(SX)
        ax.set_xticklabels([SLABEL[i] for i in SX], rotation=20, ha='right')
        ax.set_ylabel(ylab)
        if col == 'next_miss_rate':
            ax.set_yscale('log')
            ax.set_ylim(MISS_FLOOR * 0.7, 0.2)
            ax.text(0.03, 0.95, f'floored at {MISS_FLOOR:g}', transform=ax.transAxes,
                    fontsize=6, va='top', color='0.45', style='italic')
        if col == 'mean_wait':
            ax.set_ylim(0, 10)          # one Long mouse reaches 15 s and squashes the panel
            note_clipped(ax, pivs, 0, 10)
        if ttl:
            ax.set_title(ttl, loc='left')
        if col == 'mean_wait':
            ax.legend(frameon=False, loc='upper left')

    fig.tight_layout()
    fig.savefig(FIGS / 'glmhmm_B_state_profiles.png')
    plt.close(fig)

    summ = b.groupby(['group', 'mode'])[[m[0] for m in METRICS]].mean().round(3)
    print('\n[B] state profiles (group means)\n', summ.to_string())


# ============================================================ C. state weights
HIST = ['prev_rew1', 'prev_rew2', 'prev_rew3', 'roll_rr']

# Four SIGNED, individually interpretable weights. Every panel reads the same way:
# sign = direction of the effect, distance from zero = strength.
# (`hist_norm` is deliberately NOT a panel: it is a magnitude, so it plots upside-down
#  relative to the signed weights, and it bundles two OPPOSING reward signals -- the
#  immediate reward (negative) and the rolling reward rate (positive) -- into one number,
#  which hides the timescale dissociation. It is reported in the falsifier text instead.)
PANELS = [
    ('bg_length', 'weight on $bg\\_length$',
     "this trial's background",
     'negative = longer BG → shorter wait'),
    ('log_prev_wait', 'weight on log(previous wait)',
     'carry-over from the previous trial',
     'the internal-interval signature'),
    ('prev_rew1', 'weight on previous reward',
     'reward on the LAST trial',
     'negative = reward → shorter next wait'),
    # roll_rr = mean of rew_bin over the previous 5 trials, WITHIN BLOCK, strictly past
    # (task5_history_dependence.py:200-202, ROLL_RR=5). It is a LOCAL reward rate --
    # NOT a session-level or accumulated/satiety signal. It also CONTAINS prev_rew1..3,
    # so its coefficient is partialled against them: interpret with care (see note below).
    ('roll_rr', 'weight on recent reward rate',
     'reward rate over the LAST 5 TRIALS',
     'positive = good recent run → longer wait'),
]

CLIP = {'bg_length': (-0.55, 0.25)}   # one Short mouse at -1.27 squashes the panel


def fig_c():
    w = pd.read_csv(RESULTS / 'k3_alltrials_weights.csv')
    w['hist_norm'] = np.linalg.norm(w[HIST].values, axis=1)

    fig, axes = plt.subplots(1, 4, figsize=(11.6, 3.4))

    for ax, (col, ylab, ttl, sub) in zip(axes, PANELS):
        piv_all = w.pivot(index='mouse', columns='mode', values=col).dropna()
        pivs = []
        for g in ['s', 'l']:
            piv = w[w.group == g].pivot(index='mouse', columns='mode', values=col).dropna()
            pivs.append(piv)
            per_mouse_lines(ax, piv, PALETTE[g], label=GNAME[g] if col == 'bg_length' else None)

        fr = stats.friedmanchisquare(piv_all[0], piv_all[1], piv_all[2])
        ax.axhline(0, color='0.5', lw=0.9, ls='--', zorder=0)
        if col in CLIP:
            ax.set_ylim(*CLIP[col])
            note_clipped(ax, pivs, *CLIP[col])
        ax.set_xticks(SX)
        ax.set_xticklabels([SLABEL[i] for i in SX], rotation=20, ha='right')
        ax.set_ylabel(ylab)
        ax.set_title(f'{ttl}\nFriedman p = {fr.pvalue:.1e} {stars(fr.pvalue)}',
                     loc='left', fontsize=7.5)
        if col == 'bg_length':
            ax.legend(frameon=False, loc='upper right', fontsize=6.5)

        # per-mouse consistency, on the state contrast each panel is about
        n = len(piv_all)
        if col == 'log_prev_wait':
            txt = f'satiated > cue-aiming\nin {(piv_all[2] > piv_all[0]).sum()}/{n} mice'
        elif col == 'prev_rew1':
            txt = f'cue-aiming is the strongest\n(most negative) in ' \
                  f'{(piv_all.values.argmin(axis=1) == 0).sum()}/{n} mice'
        elif col == 'roll_rr':
            txt = f'satiated is the strongest\nin {(piv_all.values.argmax(axis=1) == 2).sum()}/{n} mice'
        else:
            txt = f'cue-aiming is the most negative\nin {(piv_all.values.argmin(axis=1) == 0).sum()}/{n} mice'
        ax.text(0.03, 0.03, txt, transform=ax.transAxes, fontsize=6.5,
                va='bottom', ha='left', color='0.25')

    fig.tight_layout()
    fig.savefig(FIGS / 'glmhmm_C_state_weights.png')
    plt.close(fig)

    print(f"\n[C] per-state weights (all {w['mouse'].nunique()} mice, mean)")
    for col in [p[0] for p in PANELS] + ['hist_norm']:
        p = w.pivot(index='mouse', columns='mode', values=col).dropna()
        fr = stats.friedmanchisquare(p[0], p[1], p[2])
        line = '  '.join(f'{SLABEL[m]} {p[m].mean():+.3f}' for m in SX)
        tag = '   [not a panel -- bundles opposing signals]' if col == 'hist_norm' else ''
        print(f'  {col:15s} {line}   Friedman p={fr.pvalue:.2e}{tag}')


if __name__ == '__main__':
    fig_a()
    fig_b()
    fig_c()
    print(f'\nWrote 3 PNGs to {FIGS}')
