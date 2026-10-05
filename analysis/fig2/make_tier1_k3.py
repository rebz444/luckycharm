"""Tier-1 plots for the K=3 model (reactive / engaged / timed) — all sessions.

Same three figures as the K=2 set, for 3 modes:
  1. example raster, 2. mode x reward modulation, 3. definition (weights + signatures).
The reward-modulation plot is the one that tests "engaged trials' wait is more
reward-modulated" (the neural hypothesis).

Needs the K=3 all-trials outputs (run_alltrials_labels.py with K=3).
Run:  python analysis/fig2/make_tier1_k3.py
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
LABELS = os.path.join(C.RESULTS_DIR, 'trial_modes_k3_alltrials.csv')
WEIGHTS = os.path.join(C.RESULTS_DIR, 'k3_alltrials_weights.csv')
BEHAV = os.path.join(C.RESULTS_DIR, 'k3_alltrials_behavior.csv')

MODES = [0, 1, 2]
MODE_NAMES = {0: 'reactive', 1: 'engaged', 2: 'timed'}
MODE_COLORS = {0: '#e07b39', 1: '#4c9a52', 2: '#3b6fb0'}


def load_joined():
    lab = pd.read_csv(LABELS)
    cols = ['mouse', 'dir', 'block_num', 'session_trial_num', 'time_waited', 'reward', 'miss_trial']
    tr = pd.read_csv(ANALYZED, usecols=cols)
    tr = tr[tr['mouse'].isin(lab['mouse'].unique())].copy()
    tr = tr.sort_values(['mouse', 'dir', 'block_num', 'session_trial_num'])
    tr['prev_rew'] = (tr.groupby(['mouse', 'dir', 'block_num'])['reward'].shift(1) > 0)
    tr = tr.merge(lab[['mouse', 'dir', 'session_trial_num', 'mode']],
                  on=['mouse', 'dir', 'session_trial_num'], how='left')
    return lab, tr


def plot_raster(tr):
    cand = tr.dropna(subset=['mode'])
    stats = cand.groupby(['mouse', 'dir']).agg(n=('mode', 'size'), nmode=('mode', 'nunique')).reset_index()
    stats = stats[(stats['nmode'] == 3) & (stats['n'].between(150, 450))]
    if stats.empty:
        stats = cand.groupby(['mouse', 'dir']).agg(n=('mode', 'size'), nmode=('mode', 'nunique')).reset_index()
        stats = stats[(stats['nmode'] >= 2) & (stats['n'].between(150, 500))]
    pick = stats.sort_values('n').iloc[len(stats) // 2]
    mouse, d = pick['mouse'], pick['dir']
    s = tr[(tr['mouse'] == mouse) & (tr['dir'] == d)].sort_values('session_trial_num').reset_index(drop=True)
    x = np.arange(len(s)); mode = s['mode'].values

    fig, ax = plt.subplots(figsize=(13, 4))
    start = 0
    for i in range(1, len(s) + 1):
        if i == len(s) or (mode[i] != mode[start]) or (np.isnan(mode[i]) != np.isnan(mode[start])):
            m = mode[start]
            if not np.isnan(m):
                ax.axvspan(x[start] - 0.5, x[i - 1] + 0.5, color=MODE_COLORS[int(m)], alpha=0.2, lw=0)
            start = i
    ax.plot(x, s['time_waited'].values, color='0.25', lw=0.8, zorder=2)
    for mv in MODES:
        mk = mode == mv
        ax.scatter(x[mk], s['time_waited'].values[mk], s=14, color=MODE_COLORS[mv],
                   zorder=3, label=MODE_NAMES[mv])
    rew = s['reward'].values > 0
    ax.scatter(x[rew], np.full(rew.sum(), s['time_waited'].max() * 1.05), marker='|',
               color='green', s=40, zorder=4, label='rewarded')
    ax.set_yscale('log'); ax.set_ylabel('wait time (s, log)'); ax.set_xlabel('trial within session')
    ax.set_title(f'K=3 — example mouse {mouse}, session {d}: reactive / engaged / timed modes (shaded)')
    ax.legend(frameon=False, fontsize=8, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    out = os.path.join(C.FIG_DIR, 'tier1_k3_raster.png')
    fig.savefig(out, dpi=200, bbox_inches='tight'); plt.close(fig); print(f"  saved {out}")


def plot_modulation(tr):
    d = tr.dropna(subset=['mode', 'prev_rew'])
    d = d[~d['miss_trial'].astype(bool)]
    cell = d.groupby(['mouse', 'mode', 'prev_rew'])['time_waited'].mean().reset_index()
    lab = pd.read_csv(LABELS, usecols=['mouse', 'group']).drop_duplicates()
    cell = cell.merge(lab, on='mouse', how='left')

    off = 0.2
    fig, axes = plt.subplots(1, len(C.GROUP_ORDER), figsize=(6.5 * len(C.GROUP_ORDER), 5))
    for ax, grp_id in zip(axes, C.GROUP_ORDER):
        cg = cell[cell['group'] == grp_id]
        for i, mv in enumerate(MODES):
            om = cg[(cg['mode'] == mv) & (~cg['prev_rew'])].groupby('mouse')['time_waited'].mean()
            rw = cg[(cg['mode'] == mv) & (cg['prev_rew'])].groupby('mouse')['time_waited'].mean()
            paired = pd.concat([om.rename('om'), rw.rename('rw')], axis=1).dropna()
            xo, xr = i - off, i + off
            for _, row in paired.iterrows():   # faint per-mouse omission->reward lines
                ax.plot([xo, xr], [row['om'], row['rw']], color=MODE_COLORS[mv], alpha=0.15, lw=0.7, zorder=1)
            mean = [paired['om'].mean(), paired['rw'].mean()]
            sem = [C.sem(paired['om'].values), C.sem(paired['rw'].values)]
            ax.errorbar([xo, xr], mean, yerr=sem, marker='o', ms=8, lw=2.5, capsize=4,
                        color=MODE_COLORS[mv], zorder=3)
            ax.text(i, max(mean) * 1.06, f'Δ={mean[1]-mean[0]:+.2f}s', ha='center', fontsize=8.5)
        ax.set_xticks(range(len(MODES))); ax.set_xticklabels([MODE_NAMES[m] for m in MODES])
        ax.set_xlim(-0.6, len(MODES) - 0.4)
        ax.set_ylabel('mean wait (s)'); ax.set_title(C.GROUP_LABELS[grp_id])
    axes[0].text(0.02, 0.98, 'each mode:  left ● = after omission,  right ● = after reward',
                 transform=axes[0].transAxes, fontsize=8, va='top', color='0.3')
    fig.suptitle('K=3: wait after omission → after reward, within each timing mode\n'
                 '(Δ = reward − omission; marginal — long-wait Δ inflated by regression-to-mean)', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    out = os.path.join(C.FIG_DIR, 'tier1_k3_reward_modulation.png')
    fig.savefig(out, dpi=200); plt.close(fig); print(f"  saved {out}")


def plot_definition(w, behav):
    feat_order = ['intercept', 'prev_rew1', 'prev_rew2', 'prev_rew3', 'roll_rr', 'prev_miss',
                  'log1p_num_bg_licks', 'log1p_prev_num_bg_licks', 'mean_bg_lick_phase',
                  'log_prev_wait', 'bg_length', 'trial_idx', 'log1p_prev_cons_lick']
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(16, 5.5), gridspec_kw={'width_ratios': [1.6, 1]})

    xpos = np.arange(len(feat_order))
    for mv in MODES:
        wm = w[w['mode'] == mv]
        mean = [wm[f].mean() for f in feat_order]
        sem = [C.sem(wm[f].values) for f in feat_order]
        axL.errorbar(xpos, mean, yerr=sem, marker='o', lw=1.5, capsize=3,
                     color=MODE_COLORS[mv], label=MODE_NAMES[mv])
    axL.axhline(0, color='gray', ls=':', lw=1)
    axL.set_xticks(xpos); axL.set_xticklabels(feat_order, rotation=45, ha='right', fontsize=8)
    axL.set_ylabel('GLM weight (effect on log-wait, std units)')
    axL.set_title('What DEFINES the 3 modes — per-state regression weights')
    axL.legend(frameon=False, fontsize=10, title='mode')

    # RIGHT: behavioural profile, min-max normalized per measure across the 3 modes
    measures = [('mean_wait', 'wait'), ('mean_bg_licks', 'bg licks'), ('reward_rate', 'reward'),
                ('mean_pos', 'session\npos'), ('next_miss_rate', 'next\nmiss')]
    xb = np.arange(len(measures)); width = 0.26
    mode_means = {mv: behav[behav['mode'] == mv] for mv in MODES}
    for j, mv in enumerate(MODES):
        vals = []
        for meas, _ in measures:
            allm = [behav[behav['mode'] == k][meas].mean() for k in MODES]
            lo, hi = min(allm), max(allm)
            vals.append((mode_means[mv][meas].mean() - lo) / (hi - lo + 1e-12))
        axR.bar(xb + (j - 1) * width, vals, width, color=MODE_COLORS[mv], label=MODE_NAMES[mv])
    axR.set_xticks(xb); axR.set_xticklabels([lab for _, lab in measures], fontsize=8)
    axR.set_ylabel('normalized across the 3 modes (0=lowest,1=highest)')
    axR.set_title('Independent behavioural signature\n(variables NOT given to the model)')
    axR.legend(frameon=False, fontsize=9)
    fig.suptitle('The three modes: defined by their rules (left), validated by behaviour (right)', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(C.FIG_DIR, 'tier1_k3_definition.png')
    fig.savefig(out, dpi=200); plt.close(fig); print(f"  saved {out}")


def main():
    if not os.path.isfile(LABELS):
        print(f"  {LABELS} not found — run run_alltrials_labels.py with K=3 first"); return
    lab, tr = load_joined()
    plot_raster(tr)
    plot_modulation(tr)
    plot_definition(pd.read_csv(WEIGHTS), pd.read_csv(BEHAV))


if __name__ == '__main__':
    main()
