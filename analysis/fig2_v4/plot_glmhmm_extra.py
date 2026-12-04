"""More K=3 GLM-HMM figures for the committee meeting. Built from saved fits; nothing refit.

  glmhmm_D_all_weights.png     -- ALL 12 GLM inputs x 3 states (the complete version of fig C)
  glmhmm_E_example_session.png -- wait time-course + posterior state probabilities, best-fit mice
  glmhmm_F_wait_decomp.png     -- the wait distribution decomposed by state (the modes ARE the states)
  glmhmm_G_transitions.png     -- empirical transition matrix + dwell times (sticky regimes, not flicker)

Run:  conda activate LUCKYCHARM && python analysis/fig2_v4/plot_glmhmm_extra.py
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
TRIALS = Path('/Users/rebekahzhang/data/behavior_data/exp2/trials_cleaned.csv')
FIGS.mkdir(parents=True, exist_ok=True)

PALETTE = {'s': '#ffb400', 'l': '#9080ff'}
GNAME = {'s': 'Short BG', 'l': 'Long BG'}
SLABEL = {0: 'cue-aiming', 1: 'engaged', 2: 'satiated'}
SCOLOR = {0: '#e05c5c', 1: '#3a9e5c', 2: '#4c6fbf'}   # state palette (distinct from the group palette)
SX = [0, 1, 2]
PCOLS = ['p_reactive', 'p_engaged', 'p_timed']        # file's column names; state 0/1/2 by mean wait

plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})

# Human-readable names for the 12 GLM inputs.
INPUTS = {
    'log_prev_wait': 'log(previous wait)',
    'bg_length': "this trial's background",
    'prev_rew1': 'previous reward (n−1)',
    'prev_rew2': 'previous reward (n−2)',
    'prev_rew3': 'previous reward (n−3)',
    'roll_rr': 'rolling reward rate',
    'log1p_num_bg_licks': 'background licks (this trial)',
    'mean_bg_lick_phase': 'mean bg-lick phase',
    'log1p_prev_cons_lick': 'previous consumption licks',
    'log1p_prev_num_bg_licks': 'previous background licks',
    'prev_miss': 'previous trial was a miss',
    'trial_idx': 'within-session index',
}


def stars(p):
    return '***' if p < 1e-3 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'


def per_mouse_lines(ax, piv, color, label=None):
    for _, row in piv.iterrows():
        ax.plot(SX, row[SX].values, '-', color=color, alpha=0.25, lw=0.7,
                marker='o', ms=1.8, mew=0, zorder=1)
    ax.plot(SX, piv[SX].median().values, '-', color=color, lw=2.2, marker='o', ms=5,
            mec='k', mew=0.6, zorder=3, label=label)


# =================================================== D. all 12 weights
def fig_d():
    w = pd.read_csv(RESULTS / 'k3_alltrials_weights.csv')

    # order inputs by how strongly they separate the states (Friedman p)
    ps = {}
    for c in INPUTS:
        p = w.pivot(index='mouse', columns='mode', values=c).dropna()
        ps[c] = stats.friedmanchisquare(p[0], p[1], p[2]).pvalue
    order = sorted(INPUTS, key=lambda c: ps[c])

    fig, axes = plt.subplots(3, 4, figsize=(11.5, 7.4))
    for ax, c in zip(axes.ravel(), order):
        for g in ['s', 'l']:
            piv = w[w.group == g].pivot(index='mouse', columns='mode', values=c).dropna()
            per_mouse_lines(ax, piv, PALETTE[g], label=GNAME[g] if c == order[0] else None)
        ax.axhline(0, color='0.5', lw=0.8, ls='--', zorder=0)
        ax.set_xticks(SX)
        ax.set_xticklabels([SLABEL[i] for i in SX], rotation=22, ha='right', fontsize=6.5)
        ax.set_title(f'{INPUTS[c]}\np = {ps[c]:.1e} {stars(ps[c])}', loc='left', fontsize=7.5)
        ax.set_ylabel('GLM weight', fontsize=7)
        lo, hi = np.percentile(w[c], [1, 99])
        pad = 0.25 * (hi - lo) + 1e-6
        ax.set_ylim(lo - pad, hi + pad)
        if c == order[0]:
            ax.legend(frameon=False, loc='best', fontsize=6.5)

    fig.suptitle(f"GLM weights, K=3 — all 12 inputs, ordered by Friedman p (n = {w['mouse'].nunique()} mice)",
                 fontsize=9, y=1.00, x=0.005, ha='left')
    fig.tight_layout()
    fig.savefig(FIGS / 'glmhmm_D_all_weights.png')
    plt.close(fig)
    print('[D] inputs ranked by state-separation (Friedman p):')
    for c in order:
        print(f'      {INPUTS[c]:32s} p = {ps[c]:.2e} {stars(ps[c])}')


# =================================================== load per-trial modes + waits
def load_modes():
    m = pd.read_csv(RESULTS / 'trial_modes_k3_alltrials.csv')
    t = pd.read_csv(TRIALS, usecols=['dir', 'session_trial_num', 'time_waited',
                                     'miss_trial', 'reward'])
    d = m.merge(t, on=['dir', 'session_trial_num'], how='inner')   # drop unmatched rows
    d = d[~d['miss_trial'].astype('boolean').fillna(False).astype(bool)]
    # log axes and log-KDEs need strictly positive, finite waits
    d = d[np.isfinite(d['time_waited']) & (d['time_waited'] > 0)]
    return d


# =================================================== E. example session
def fig_e(d):
    """State raster, in the tier1_raster.png style: decoded states as shaded contiguous
    blocks behind the wait time-course, rewards as ticks along the top."""
    N_FIGS = 3          # three separate figures, each = one Short + one Long example
    WAIT_FLOOR_S = 0.01  # sub-10 ms "waits" are a data artifact; don't let them stretch the axis

    k = pd.read_csv(RESULTS / 'task6_k_selection.csv')
    k = k[(k.target == 'logwait') & (k.K == 3)]
    top = {g: k[k.group == g].sort_values('ari', ascending=False).head(N_FIGS)
           for g in ['s', 'l']}

    def pick_session(mouse):
        dm = d[d.mouse == mouse]
        best, best_H = None, -1
        for sess, s in dm.groupby('dir'):
            if not (150 <= len(s) <= 420) or s['mode'].nunique() < 3:
                continue
            occ = s['mode'].value_counts(normalize=True).reindex(SX).fillna(0).values
            H = -(occ * np.log(occ + 1e-9)).sum()          # occupancy entropy
            if H > best_H:
                best, best_H = sess, H
        sess = best if best is not None else dm.groupby('dir').size().idxmax()
        return dm[dm.dir == sess].sort_values('session_trial_num').reset_index(drop=True)

    def draw(ax, s, mouse, g, ari, logy=True):
        x = np.arange(len(s))
        mode = s['mode'].values.astype(float)
        wait = np.clip(s['time_waited'].values, WAIT_FLOOR_S, None)

        start = 0                                          # shade contiguous state blocks
        for i in range(1, len(s) + 1):
            if i == len(s) or mode[i] != mode[start]:
                ax.axvspan(x[start] - 0.5, x[i - 1] + 0.5,
                           color=SCOLOR[int(mode[start])], alpha=0.16, lw=0, zorder=0)
                start = i

        if logy:
            top_y = wait.max() * 2.2
            tick_y = wait.max() * 1.4
        else:
            # A linear axis has to fit the 40-60 s satiety tail, which would crush the
            # 0.5-4 s range where the states actually differ. Cap at p98 and say so.
            cap = np.percentile(wait, 98)
            top_y = cap * 1.28
            tick_y = cap * 1.14

        for st in SX:
            mk = mode == st
            ax.scatter(x[mk], wait[mk], s=13, color=SCOLOR[st], zorder=3,
                       label=f'{SLABEL[st]} trial')
        rew = s['reward'].values > 0
        ax.scatter(x[rew], np.full(rew.sum(), tick_y), marker='|',
                   color='green', s=28, lw=0.8, zorder=4, label='rewarded')

        if logy:
            ax.set_yscale('log')
            ax.set_ylim(WAIT_FLOOR_S * 0.7, top_y)
            ax.set_ylabel('wait (s, log)')
        else:
            ax.set_ylim(0, top_y)
            ax.set_ylabel('wait (s)')
            n_off = int((wait > top_y).sum())
            if n_off:
                ax.text(0.995, 0.06, f'{n_off} trials above axis (max {wait.max():.0f} s)',
                        transform=ax.transAxes, fontsize=6, color='0.45',
                        ha='right', va='bottom', style='italic')
        ax.set_xlim(-2, len(s) + 1)
        ax.set_title(f'{GNAME[g]} · {mouse} · {len(s)} trials · K=3 ARI {ari:.2f}',
                     loc='left', fontsize=8.5)

    names = []
    for logy, suffix in [(True, ''), (False, '_linear')]:
        for i in range(N_FIGS):
            fig, axes = plt.subplots(2, 1, figsize=(12, 4.6))
            for ax, g in zip(axes, ['s', 'l']):
                r = top[g].iloc[i]
                draw(ax, pick_session(r['mouse']), r['mouse'], g, r['ari'], logy=logy)
                if logy:
                    names.append(f"{r['mouse']}({g})")
            axes[-1].set_xlabel('trial within session')
            fig.suptitle('Shading = decoded state (K=3)'
                         + ('' if logy else '   [linear y-axis]'),
                         fontsize=9, y=0.995, x=0.005, ha='left')
            fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=4,
                       loc='upper center', bbox_to_anchor=(0.5, 0.965))
            fig.tight_layout(rect=[0, 0, 1, 0.90])
            fig.savefig(FIGS / f'glmhmm_E{i+1}_example_session{suffix}.png')
            plt.close(fig)

    print(f'[E] {N_FIGS} log + {N_FIGS} linear figures; examples: ' + ', '.join(names))


# =================================================== F. wait distribution decomposed by state
def fig_f(d):
    from scipy.stats import gaussian_kde
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.2))
    grid = np.linspace(np.log(0.05), np.log(30), 400)

    for ax, g in zip(axes, ['s', 'l']):
        sub = d[(d.group == g) & (d.time_waited > 0.05)]
        lw = np.log(sub['time_waited'].values)
        # total (descriptive, pooled across mice -- labelled as such)
        kde = gaussian_kde(lw, bw_method=0.12)
        ax.fill_between(np.exp(grid), kde(grid), color='0.82', zorder=1, label='all trials')
        for st in SX:
            v = np.log(sub.loc[sub['mode'] == st, 'time_waited'].values)
            wgt = len(v) / len(lw)
            k = gaussian_kde(v, bw_method=0.16)
            ax.plot(np.exp(grid), k(grid) * wgt, color=SCOLOR[st], lw=2,
                    zorder=3, label=f'{SLABEL[st]} ({wgt:.0%})')
        ax.set_xscale('log')
        ax.set_xlim(0.08, 30)
        ax.set_xlabel('wait from cue_off (s, log scale)')
        ax.set_ylabel('density (log-wait)')
        ax.set_title(f'{GNAME[g]}  (n = {len(sub):,} trials)', loc='left')
        ax.legend(frameon=False, fontsize=6.5, loc='upper right')

    fig.suptitle('Wait distribution by decoded state, scaled by occupancy '
                 '(pooled trials — descriptive)', fontsize=9, y=1.02, x=0.005, ha='left')
    fig.tight_layout()
    fig.savefig(FIGS / 'glmhmm_F_wait_decomp.png')
    plt.close(fig)
    print('[F] wait decomposition written')


# =================================================== G. transitions + dwell
def fig_g(d):
    """Empirical transition frequencies from the decoded state sequence (per mouse, within block)."""
    d = d.sort_values(['mouse', 'dir', 'block_num', 'session_trial_num'])
    mats, dwells = [], []
    for (mouse, _, _), s in d.groupby(['mouse', 'dir', 'block_num'], sort=False):
        st = s['mode'].values
        if len(st) < 5:
            continue
        M = np.zeros((3, 3))
        for a, b in zip(st[:-1], st[1:]):
            M[int(a), int(b)] += 1
        mats.append((mouse, M))
    # per-mouse row-normalised transition matrix, then average across mice
    per_mouse = {}
    for mouse, M in mats:
        per_mouse.setdefault(mouse, np.zeros((3, 3)))
        per_mouse[mouse] += M
    T = np.stack([m / np.clip(m.sum(1, keepdims=True), 1, None) for m in per_mouse.values()])
    Tm = T.mean(0)
    self_p = np.diag(Tm)
    dwell = 1.0 / np.clip(1 - self_p, 1e-6, None)   # geometric expected dwell (trials)

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))
    ax = axes[0]
    im = ax.imshow(Tm, cmap='Blues', vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f'{Tm[i, j]:.2f}', ha='center', va='center', fontsize=8,
                    color='white' if Tm[i, j] > 0.55 else 'k')
    ax.set_xticks(SX); ax.set_xticklabels([SLABEL[i] for i in SX], rotation=20, ha='right')
    ax.set_yticks(SX); ax.set_yticklabels([SLABEL[i] for i in SX])
    ax.set_xlabel('state on trial n+1'); ax.set_ylabel('state on trial n')
    ax.set_title(f'Transition matrix (mean across {len(per_mouse)} mice)', loc='left')
    fig.colorbar(im, ax=ax, fraction=0.046, label='P(transition)')

    ax = axes[1]
    meds = {}
    for i, st in enumerate(SX):
        vals = 1.0 / np.clip(1 - T[:, st, st], 1e-6, None)
        meds[st] = np.median(vals)
        jit = np.random.RandomState(0).normal(0, 0.06, len(vals))
        ax.scatter(i + jit, np.clip(vals, None, 900), s=20, color=SCOLOR[st], alpha=0.7,
                   edgecolor='k', linewidth=0.3, zorder=3)
        ax.hlines(meds[st], i - 0.28, i + 0.28, color='k', lw=2, zorder=4)
    ax.axhline(1 / (1 - 1 / 3), color='0.5', ls='--', lw=1, zorder=1)
    ax.text(2.35, 1 / (1 - 1 / 3), ' chance', fontsize=6.5, color='0.4', va='center')
    ax.set_yscale('log')
    ax.set_ylim(1, 1200)   # a few mice never leave 'satiated' within a block -> dwell -> inf
    ax.set_xticks(SX); ax.set_xticklabels([SLABEL[i] for i in SX], rotation=20, ha='right')
    ax.set_ylabel('expected dwell (trials)')
    ax.set_title('Dwell time per state\n(one dot = one mouse; median bar)', loc='left')
    ax.text(0.5, 0.03, 'a few mice never leave "satiated"\nwithin a block (clipped at 900)',
            transform=ax.transAxes, fontsize=6, color='0.45', ha='center',
            va='bottom', style='italic')

    fig.tight_layout()
    fig.savefig(FIGS / 'glmhmm_G_transitions.png')
    plt.close(fig)
    print(f'[G] self-transition p: ' +
          '  '.join(f'{SLABEL[i]} {self_p[i]:.3f} (dwell {dwell[i]:.1f} trials)' for i in SX))
    print(f'[G] chance self-transition = 0.33 (dwell 1.5)')


if __name__ == '__main__':
    fig_d()
    print('\nloading per-trial modes + waits ...')
    d = load_modes()
    print(f'  {len(d):,} non-miss trials, {d.mouse.nunique()} mice')
    fig_e(d)
    fig_f(d)
    fig_g(d)
    print(f'\nWrote 4 PNGs to {FIGS}')
