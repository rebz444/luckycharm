"""Figure 1 — Task 1: Task characterization.

(1) Verify the optimal-wait values numerically from p(t) and rate(t_w).
    Expect ~3.86 s (Short BG, t_bg=1) and ~5.03 s (Long BG, t_bg=5).
(2) Plot p(t) and rate(t_w) per group with the optimum marked (task schematic panels).
(3) Verify empirical group-mean waits (~2.08 / 4.29 s) on each mouse's LATE sessions
    (last 1/3 = trained-behavior proxy; same window as group_difference.py and fig2).

Per brief §0.1: empirical means are computed per mouse, then aggregated across mice.

Run:  python analysis/fig1/task1_task_characterization.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C


def derive_optima():
    """Numerically recover the optimal wait per group; print a comparison table."""
    expected = {'s': 3.86, 'l': 5.03}
    rows = []
    for g in C.GROUP_ORDER:
        t_bg = C.BG_MEAN_S[g]
        t_opt, rate_opt = C.optimal_wait(t_bg)
        rows.append({
            'group': g, 'label': C.GROUP_LABELS[g], 't_bg': t_bg,
            't_opt_s': t_opt, 'rate_opt': rate_opt,
            't_opt_expected': expected[g], 'abs_err': abs(t_opt - expected[g]),
        })
    tab = pd.DataFrame(rows)
    print("\n=== Optimal-wait derivation ===")
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return tab


def plot_reward_model(opt_tab):
    """Two panels: p(t) (shared) and rate(t_w) per group with optima marked."""
    t = np.linspace(0, 15, 1000)
    fig, (ax_p, ax_r) = plt.subplots(1, 2, figsize=(12, 4.5))

    # --- p(t): reward probability vs wait (group-independent) ---
    ax_p.plot(t, C.reward_prob(t), color='k', lw=2)
    ax_p.axhline(0.9, ls=':', color='gray', lw=1)
    ax_p.text(14.5, 0.905, 'asymptote 0.9', ha='right', va='bottom', fontsize=8, color='gray')
    ax_p.set_xlabel('Wait time t (s)')
    ax_p.set_ylabel('Reward probability  p(t)')
    ax_p.set_title('Reward probability\n$p(t)=0.9(1-e^{-t/3})$')
    ax_p.set_xlim(0, 15)
    ax_p.set_ylim(0, 1)

    # --- rate(t_w): reward rate vs wait, per group, optimum marked ---
    for g in C.GROUP_ORDER:
        t_bg = C.BG_MEAN_S[g]
        ax_r.plot(t, C.reward_rate(t, t_bg), color=C.PALETTE[g], lw=2,
                  label=f"{C.GROUP_LABELS[g]} ($t_{{bg}}$={t_bg:g}s)")
        row = opt_tab[opt_tab['group'] == g].iloc[0]
        ax_r.axvline(row['t_opt_s'], color=C.PALETTE[g], ls='--', lw=1)
        ax_r.plot(row['t_opt_s'], row['rate_opt'], marker=C.MARKERS[g],
                  color=C.PALETTE[g], ms=9, mec='k', mew=0.6, zorder=5)
        ax_r.annotate(f"{row['t_opt_s']:.2f}s", (row['t_opt_s'], row['rate_opt']),
                      textcoords='offset points', xytext=(6, 6),
                      fontsize=9, color=C.PALETTE[g])
    ax_r.set_xlabel('Wait time $t_w$ (s)')
    ax_r.set_ylabel('Reward rate  $p(t_w)\\,R/(t_{bg}+t_w+t_c)$')
    ax_r.set_title(f'Reward rate (R={C.REWARD_VOLUME:g}, $t_c$={C.CONSUMPTION_S:g}s)')
    ax_r.set_xlim(0, 15)
    ax_r.set_ylim(0, 0.45)
    ax_r.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    out = os.path.join(C.FIG_DIR, 'task1_reward_model.png')
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def empirical_waits(trials, opt_tab):
    """Per-mouse mean wait on late sessions, aggregated across mice; compare to optimum.

    Uses each mouse's last 1/3 of sessions (trained-behavior proxy).
    """
    trials = C.late_sessions(trials)
    session_note = "late sessions (last 1/3 per mouse)"

    # completed trials only (misses excluded), the same mean wait as group_difference.py: the
    # rate optimum is compared with the arithmetic mean of the waits the mouse made; a miss is a
    # 60 s timeout, not a wait (until 2026-11-16 misses were counted at the 60 s cap)
    trials = trials.loc[~trials['miss_trial'].astype(bool)]
    per_mouse = (trials.groupby(['group', 'mouse'])['time_waited']
                 .mean().reset_index())

    rows = []
    print(f"\n=== Empirical group-mean waits ({session_note}) ===")
    for g in C.GROUP_ORDER:
        vals = per_mouse.loc[per_mouse['group'] == g, 'time_waited'].values
        t_opt = opt_tab.loc[opt_tab['group'] == g, 't_opt_s'].iloc[0]
        rows.append({
            'group': g, 'label': C.GROUP_LABELS[g], 'n_mice': len(vals),
            'mean_wait_s': np.mean(vals), 'sem_wait_s': C.sem(vals),
            't_opt_s': t_opt, 'undershoot_s': t_opt - np.mean(vals),
        })
        print(f"  {C.GROUP_LABELS[g]:8s}: {np.mean(vals):.2f} ± {C.sem(vals):.2f} s "
              f"(n={len(vals)} mice)  vs optimum {t_opt:.2f} s  "
              f"-> undershoot {t_opt - np.mean(vals):.2f} s")
    return pd.DataFrame(rows), per_mouse, session_note


def plot_empirical_waits(summary, per_mouse, opt_tab, session_note):
    """Per-mouse waits (dots) with group mean ± SEM, optimum line per group."""
    fig, ax = plt.subplots(figsize=(6, 5))
    rng = np.random.default_rng(C.RANDOM_SEED)
    for i, g in enumerate(C.GROUP_ORDER):
        vals = per_mouse.loc[per_mouse['group'] == g, 'time_waited'].values
        x = i + (rng.random(len(vals)) - 0.5) * 0.25
        ax.scatter(x, vals, color=C.PALETTE[g], alpha=0.6, s=35, zorder=3,
                   edgecolor='none')
        row = summary[summary['group'] == g].iloc[0]
        ax.errorbar(i, row['mean_wait_s'], yerr=row['sem_wait_s'], fmt=C.MARKERS[g],
                    color='k', ms=10, capsize=5, zorder=4,
                    markerfacecolor=C.PALETTE[g])
        ax.hlines(row['t_opt_s'], i - 0.35, i + 0.35, color=C.PALETTE[g],
                  ls='--', lw=2)
        ax.text(i + 0.38, row['t_opt_s'], f"opt {row['t_opt_s']:.2f}s",
                va='center', fontsize=8, color=C.PALETTE[g])
    ax.set_xticks(range(len(C.GROUP_ORDER)))
    ax.set_xticklabels([C.GROUP_LABELS[g] for g in C.GROUP_ORDER])
    ax.set_ylabel('Mean wait per mouse (s)')
    ax.set_title(f'Empirical waits vs optimum\n{session_note}')
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    out = os.path.join(C.FIG_DIR, 'task1_empirical_waits.png')
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    opt_tab = derive_optima()
    opt_tab.to_csv(os.path.join(C.RESULTS_DIR, 'task1_optima.csv'), index=False)
    plot_reward_model(opt_tab)

    trials = C.load_trials()
    summary, per_mouse, session_note = empirical_waits(trials, opt_tab)
    summary.to_csv(os.path.join(C.RESULTS_DIR, 'task1_empirical_waits.csv'), index=False)
    plot_empirical_waits(summary, per_mouse, opt_tab, session_note)


if __name__ == '__main__':
    main()
