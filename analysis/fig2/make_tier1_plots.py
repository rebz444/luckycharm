"""Tier-1 presentation plots for the K=2 logwait GLM-HMM (for the PI talk).

  1. example-mouse state raster   — modes as contiguous blocks over trials, with the
                                    actual waits + rewards overlaid (the "money plot").
  2. mode x reward modulation     — does reward outcome move the wait more in the timed
                                    mode than the reactive mode (the bridge to neural).
  3. two-mode definition panel    — GLM weight differences (what DEFINES the modes) next
                                    to the external behavioural signatures (validation).

Run after run_alltrials_labels.py (needs trial_modes_k2_alltrials.csv + k2_alltrials_*).
Run:  python analysis/fig2/make_tier1_plots.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C
import task6_glmhmm_modes as t6

ANALYZED = os.path.join(C.DATA_FOLDER, 'trials_training_analyzed.csv')
LABELS = os.path.join(C.RESULTS_DIR, 'trial_modes_k2_alltrials.csv')
WEIGHTS = os.path.join(C.RESULTS_DIR, 'k2_alltrials_weights.csv')
BEHAV = os.path.join(C.RESULTS_DIR, 'k2_alltrials_behavior.csv')

MODE_COLORS = {0: '#e07b39', 1: '#3b6fb0'}      # 0=reactive (orange), 1=timed (blue)
MODE_NAMES = {0: 'reactive', 1: 'timed'}


def load_joined():
    lab = pd.read_csv(LABELS)
    cols = ['mouse', 'dir', 'block_num', 'session_trial_num', 'time_waited', 'reward', 'miss_trial']
    tr = pd.read_csv(ANALYZED, usecols=cols)
    tr = tr[tr['mouse'].isin(lab['mouse'].unique())].copy()
    tr = tr.sort_values(['mouse', 'dir', 'block_num', 'session_trial_num'])
    tr['prev_rew'] = (tr.groupby(['mouse', 'dir', 'block_num'])['reward'].shift(1) > 0)
    tr = tr.merge(lab[['mouse', 'dir', 'session_trial_num', 'mode', 'p_reactive']],
                  on=['mouse', 'dir', 'session_trial_num'], how='left')
    return lab, tr


# =============================================================================
# Plot 1 — example-mouse state raster
# =============================================================================

def plot_raster(tr):
    # auto-pick: a labeled session (dir) with both modes present and a clean length
    cand = tr.dropna(subset=['mode'])
    stats = cand.groupby(['mouse', 'dir']).agg(
        n=('mode', 'size'), nmode=('mode', 'nunique'),
        react=('mode', lambda s: (s == 0).mean())).reset_index()
    stats = stats[(stats['nmode'] == 2) & (stats['n'].between(120, 400))
                  & (stats['react'].between(0.25, 0.6))]
    if stats.empty:
        print("  [raster] no ideal session; relaxing");
        stats = cand.groupby(['mouse', 'dir']).agg(n=('mode', 'size'), nmode=('mode', 'nunique')).reset_index()
        stats = stats[(stats['nmode'] == 2) & (stats['n'].between(120, 500))]
    pick = stats.sort_values('n').iloc[len(stats) // 2]
    mouse, d = pick['mouse'], pick['dir']
    s = tr[(tr['mouse'] == mouse) & (tr['dir'] == d)].sort_values('session_trial_num').reset_index(drop=True)
    x = np.arange(len(s))
    mode = s['mode'].values

    fig, ax = plt.subplots(figsize=(13, 4))
    # shade contiguous mode blocks
    start = 0
    for i in range(1, len(s) + 1):
        if i == len(s) or (not np.isnan(mode[i]) and mode[i] != mode[start]) or (np.isnan(mode[i]) != np.isnan(mode[start])):
            m = mode[start]
            if not np.isnan(m):
                ax.axvspan(x[start] - 0.5, x[i - 1] + 0.5, color=MODE_COLORS[int(m)], alpha=0.18, lw=0)
            start = i
    # waits
    ax.plot(x, s['time_waited'].values, color='0.25', lw=0.8, zorder=2)
    for mval in (0, 1):
        mk = mode == mval
        ax.scatter(x[mk], s['time_waited'].values[mk], s=14, color=MODE_COLORS[mval],
                   zorder=3, label=f'{MODE_NAMES[mval]} trial')
    # rewards as ticks at top
    rew = s['reward'].values > 0
    ax.scatter(x[rew], np.full(rew.sum(), s['time_waited'].max() * 1.05), marker='|',
               color='green', s=40, zorder=4, label='rewarded')
    ax.set_yscale('log'); ax.set_ylabel('wait time (s, log)')
    ax.set_xlabel('trial within session')
    ax.set_title(f'Example mouse {mouse}, session {d}: latent modes (shaded) over trials\n'
                 f'reactive = short waits / timed = long waits; modes form contiguous blocks')
    ax.legend(frameon=False, fontsize=8, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    out = os.path.join(C.FIG_DIR, 'tier1_raster.png')
    fig.savefig(out, dpi=200, bbox_inches='tight'); plt.close(fig); print(f"  saved {out}")


# =============================================================================
# Plot 2 — mode x reward-history modulation
# =============================================================================

def plot_modulation(tr):
    d = tr.dropna(subset=['mode', 'prev_rew'])
    d = d[~d['miss_trial'].astype(bool)]
    # per mouse x mode x prev-outcome: mean wait, then attach group
    cell = d.groupby(['mouse', 'mode', 'prev_rew'])['time_waited'].mean().reset_index()
    lab = pd.read_csv(LABELS, usecols=['mouse', 'group']).drop_duplicates()
    cell = cell.merge(lab, on='mouse', how='left')

    fig, axes = plt.subplots(1, len(C.GROUP_ORDER), figsize=(6 * len(C.GROUP_ORDER), 5), sharey=False)
    off, modes = 0.2, [0, 1]
    for ax, grp_id in zip(axes, C.GROUP_ORDER):
        cg = cell[cell['group'] == grp_id]
        for i, mval in enumerate(modes):
            after_om = cg[(cg['mode'] == mval) & (~cg['prev_rew'])].groupby('mouse')['time_waited'].mean()
            after_rw = cg[(cg['mode'] == mval) & (cg['prev_rew'])].groupby('mouse')['time_waited'].mean()
            paired = pd.concat([after_om.rename('om'), after_rw.rename('rw')], axis=1).dropna()
            xo, xr = i - off, i + off
            for _, row in paired.iterrows():   # faint per-mouse omission->reward lines
                ax.plot([xo, xr], [row['om'], row['rw']], color=MODE_COLORS[mval], alpha=0.18, lw=0.8, zorder=1)
            mean = [paired['om'].mean(), paired['rw'].mean()]
            sem = [C.sem(paired['om'].values), C.sem(paired['rw'].values)]
            ax.errorbar([xo, xr], mean, yerr=sem, marker='o', ms=8, lw=2.5, capsize=4,
                        color=MODE_COLORS[mval], zorder=3)
            ax.text(i, max(mean) * 1.06, f'Δ={mean[1]-mean[0]:+.2f}s', ha='center', fontsize=8.5)
        ax.set_xticks(range(len(modes))); ax.set_xticklabels([MODE_NAMES[m] for m in modes])
        ax.set_xlim(-0.6, len(modes) - 0.4)
        ax.set_ylabel('mean wait (s)'); ax.set_title(C.GROUP_LABELS[grp_id])
    axes[0].text(0.02, 0.98, 'each mode:  left ● = after omission,  right ● = after reward',
                 transform=axes[0].transAxes, fontsize=8, va='top', color='0.3')
    fig.suptitle('K=2: wait after omission → after reward, within each timing mode\n'
                 '(Δ = reward − omission; marginal — long-wait Δ inflated by regression-to-mean)', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = os.path.join(C.FIG_DIR, 'tier1_reward_modulation.png')
    fig.savefig(out, dpi=200); plt.close(fig); print(f"  saved {out}")


# =============================================================================
# Plot 3 — two-mode definition panel (weights + external signatures)
# =============================================================================

GROUPS = {'history': ['prev_rew1', 'prev_rew2', 'prev_rew3', 'roll_rr', 'prev_miss'],
          'impulsivity': ['log1p_num_bg_licks', 'log1p_prev_num_bg_licks', 'mean_bg_lick_phase'],
          'context/AR': ['log_prev_wait', 'bg_length', 'trial_idx', 'log1p_prev_cons_lick']}


def plot_definition(w, behav):
    feat_order = ['intercept'] + GROUPS['history'] + GROUPS['impulsivity'] + GROUPS['context/AR']
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={'width_ratios': [1.5, 1]})

    # LEFT: mean GLM weights per mode (across mice)
    xpos = np.arange(len(feat_order))
    for mval in (0, 1):
        wm = w[w['mode'] == mval]
        mean = [wm[f].mean() for f in feat_order]
        sem = [C.sem(wm[f].values) for f in feat_order]
        axL.errorbar(xpos, mean, yerr=sem, marker='o', lw=1.5, capsize=3,
                     color=MODE_COLORS[mval], label=MODE_NAMES[mval])
    axL.axhline(0, color='gray', ls=':', lw=1)
    axL.set_xticks(xpos); axL.set_xticklabels(feat_order, rotation=45, ha='right', fontsize=8)
    axL.set_ylabel('GLM weight (effect on log-wait, std units)')
    axL.set_title('What DEFINES the modes — per-state regression weights')
    axL.legend(frameon=False, fontsize=10, title='mode')
    # shade feature groups (labels removed per Ferran)
    i0 = 1
    for feats in GROUPS.values():
        axL.axvspan(i0 - 0.5, i0 + len(feats) - 0.5, color='0.9', alpha=0.5, lw=0, zorder=0)
        i0 += len(feats)

    # RIGHT: standardized effect size — per-mouse (timed - reactive) / SD, per behaviour.
    # Positive bar = timed mode higher; magnitude = how cleanly the behaviour separates
    # the modes (Cohen's-d-style). Per-mouse dots, colored by group.
    measures = [('mean_wait', 'wait'), ('mean_bg_licks', 'bg licks'),
                ('reward_rate', 'reward'), ('mean_pos', 'session\npos'),
                ('next_miss_rate', 'next\nmiss')]
    piv = behav.pivot_table(index=['mouse', 'group'], columns='mode',
                            values=[m for m, _ in measures]).dropna()
    grp_idx = piv.index.get_level_values('group').values
    rng = np.random.default_rng(C.RANDOM_SEED)
    for xi, (m, _) in enumerate(measures):
        sd = behav[m].std()
        d = (piv[(m, 1)] - piv[(m, 0)]).values / (sd + 1e-12)      # per-mouse standardized diff
        axR.bar(xi, d.mean(), 0.6, color='0.82', edgecolor='k', lw=0.8, zorder=1)
        for g in C.GROUP_ORDER:
            mask = grp_idx == g
            x = xi + (rng.random(mask.sum()) - 0.5) * 0.32
            axR.scatter(x, d[mask], s=13, color=C.PALETTE[g], alpha=0.75, zorder=2,
                        edgecolor='none', label=C.GROUP_LABELS[g] if xi == 0 else None)
    axR.axhline(0, color='k', lw=1)
    axR.set_xticks(range(len(measures)))
    axR.set_xticklabels([lab for _, lab in measures], fontsize=8)
    axR.set_ylabel("standardized difference  (timed − reactive) / SD")
    axR.set_title('Independent behavioural signature — effect size\n(variables NOT given to the model)')
    axR.legend(frameon=False, fontsize=8)
    fig.suptitle('The two modes: defined by their rules (left), validated by behaviour (right)', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(C.FIG_DIR, 'tier1_definition.png')
    fig.savefig(out, dpi=200); plt.close(fig); print(f"  saved {out}")


def main():
    lab, tr = load_joined()
    plot_raster(tr)
    plot_modulation(tr)
    if os.path.isfile(WEIGHTS):
        plot_definition(pd.read_csv(WEIGHTS), pd.read_csv(BEHAV))
    else:
        print(f"  [definition] {WEIGHTS} not found yet — run run_alltrials_labels.py first")


if __name__ == '__main__':
    main()
