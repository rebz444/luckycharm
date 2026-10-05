"""Figure 1 — Group difference in wait time (Short vs Long BG).

Key Figure-1 claim: the Short and Long groups wait significantly different amounts
even though the reward function is identical (only the background differs). This is
the result that motivates Figure 2 (mice adapt wait time to background context).

Design (between-subjects: 14 Short vs 17 Long mice -> the *mouse* is the unit of
evidence, never the trial/session, per brief §0.1). One 3-panel figure:

  Panel A (the claim):     per-mouse mean wait on each mouse's LATE sessions (last
      1/3), box + individual mouse dots, Short vs Long, with a significance bracket.
      Optimal-wait values overlaid faintly (preview of the Fig-2 undershoot point).
  Panel B (robustness):    per-session mean ± SEM across mice over the FULL training
      progression (all sessions) — shows the gap is stable, not a late-session artifact.
  Panel C (distribution):  pooled-trial wait KDE per group (late sessions, descriptive,
      n=trials) over a faint histogram — the trial-level shift behind the group means.

Statistics (matched to the plotted unit): the bracket uses a per-mouse Mann-Whitney
U test and a Welch t-test on the per-mouse means; group_stats reports both the late
and all-session windows (nearly identical -> robustness). The trial-level LMEM in
7_LMEM.ipynb (time_waited ~ group * session + ..., mouse random effect) corroborates
this controlling for the learning trajectory.

Run:  python analysis/fig1/group_difference.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import common as C

MIN_MICE_PER_SESSION = 3   # drop noisy time-course tail where few mice contribute


def per_mouse_means(trials):
    """Per-mouse mean wait over the given sessions (miss trials at the 60 s cap)."""
    return (trials.groupby(['group', 'mouse'])['time_waited']
            .mean().reset_index(name='mean_wait'))


def per_session_curve(trials):
    """Per (group, session): mean ± SEM ACROSS MICE of each mouse's session-mean wait."""
    ms = (trials.groupby(['group', 'mouse', 'session'])['time_waited']
          .mean().reset_index(name='mw'))
    agg = (ms.groupby(['group', 'session'])['mw']
           .agg(mean='mean', sem=C.sem, n_mice='count').reset_index())
    return agg[agg['n_mice'] >= MIN_MICE_PER_SESSION]


def group_stats(pm, label='all sessions'):
    """Per-mouse Mann-Whitney U + Welch t-test on the two groups' mean waits."""
    s = pm.loc[pm['group'] == 's', 'mean_wait'].values
    l = pm.loc[pm['group'] == 'l', 'mean_wait'].values
    u, p_mw = stats.mannwhitneyu(s, l, alternative='two-sided')
    t, p_t = stats.ttest_ind(s, l, equal_var=False)
    rec = {
        'window': label,
        'n_short': len(s), 'n_long': len(l),
        'mean_short': s.mean(), 'sem_short': C.sem(s),
        'mean_long': l.mean(), 'sem_long': C.sem(l),
        'mannwhitney_U': u, 'mannwhitney_p': p_mw,
        'welch_t': t, 'welch_p': p_t,
    }
    print(f"\n=== Group difference in wait (per-mouse means, {label}) ===")
    print(f"  Short: {rec['mean_short']:.2f} ± {rec['sem_short']:.2f} s (n={len(s)})")
    print(f"  Long : {rec['mean_long']:.2f} ± {rec['sem_long']:.2f} s (n={len(l)})")
    print(f"  Mann-Whitney U={u:.0f}, p={p_mw:.3g} ({C.stars(p_mw)})")
    print(f"  Welch t={t:.2f}, p={p_t:.3g} ({C.stars(p_t)})")
    return rec


KDE_VIEW_MAX = 15.0     # KDE display range (s); decision waits live well below this
KDE_MAX_TRIALS = 60000  # subsample cap per group for KDE speed
KDE_BW = 0.03           # gaussian_kde bw factor (smaller = sharper; default Scott ~0.11)


def _box_panel(ax, pm, rec, optima, rng):
    """Panel A: per-mouse mean wait (late sessions), box + dots + sig bracket."""
    ymax = pm['mean_wait'].max()
    for i, g in enumerate(C.GROUP_ORDER):
        vals = pm.loc[pm['group'] == g, 'mean_wait'].values
        bp = ax.boxplot([vals], positions=[i], widths=0.55, patch_artist=True,
                        showfliers=False, zorder=2)
        bp['boxes'][0].set_facecolor(C.PALETTE[g]); bp['boxes'][0].set_alpha(0.45)
        bp['medians'][0].set_color('k')
        x = i + (rng.random(len(vals)) - 0.5) * 0.28
        ax.scatter(x, vals, color=C.PALETTE[g], s=34, alpha=0.85, zorder=3,
                   edgecolor='k', linewidth=0.4)
        ax.hlines(optima[g], i - 0.32, i + 0.32, color=C.PALETTE[g], ls=':', lw=1.4,
                  alpha=0.7, zorder=1)
        ax.text(i + 0.34, optima[g], f"opt {optima[g]:.2f}s", va='center',
                fontsize=7.5, color=C.PALETTE[g], alpha=0.8)
    yb = ymax * 1.08
    ax.plot([0, 1], [yb, yb], 'k-', lw=1)
    ax.text(0.5, yb, C.stars(rec['mannwhitney_p']), ha='center', va='bottom', fontsize=12)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([C.GROUP_LABELS[g] for g in C.GROUP_ORDER])
    ax.set_ylabel('Mean wait per mouse (s)')
    ax.set_ylim(bottom=0, top=ymax * 1.20)
    ax.set_title(f"Per-mouse wait, late sessions\nMann-Whitney p={rec['mannwhitney_p']:.2g} "
                 f"({C.stars(rec['mannwhitney_p'])})", fontsize=10)


def _line_panel(ax, curve):
    """Panel B: per-session mean ± SEM across mice, full training progression."""
    for g in C.GROUP_ORDER:
        d = curve[curve['group'] == g]
        ax.plot(d['session'], d['mean'], marker=C.MARKERS[g], ms=3,
                color=C.PALETTE[g], label=C.GROUP_LABELS[g])
        ax.fill_between(d['session'], d['mean'] - d['sem'], d['mean'] + d['sem'],
                        color=C.PALETTE[g], alpha=0.22)
    ax.set_xlabel('Training session')
    ax.set_ylabel('Mean wait across mice (s)')
    ax.set_ylim(bottom=0)
    ax.set_title('Wait by session (mean ± SEM across mice)', fontsize=10)
    ax.legend(frameon=False, fontsize=9)


def _kde_panel(ax, trials, rng):
    """Panel C: pooled-trial wait distribution per group (descriptive, n=trials).

    Sharp KDE (bw=KDE_BW) over a faint fine-binned histogram so the reactive
    (short) vs timed (longer) mode structure is visible, not smoothed away.
    """
    grid = np.linspace(0, KDE_VIEW_MAX, 600)
    bins = np.arange(0, KDE_VIEW_MAX + 0.25, 0.25)
    for g in C.GROUP_ORDER:
        w = trials.loc[(trials['group'] == g) & (trials['time_waited'] < C.MAX_WAIT_S),
                       'time_waited'].values
        if len(w) > KDE_MAX_TRIALS:
            w = rng.choice(w, KDE_MAX_TRIALS, replace=False)
        ax.hist(w, bins=bins, density=True, color=C.PALETTE[g], alpha=0.18)
        dens = stats.gaussian_kde(w, bw_method=KDE_BW)(grid)
        ax.plot(grid, dens, color=C.PALETTE[g], lw=1.8, label=C.GROUP_LABELS[g])
    ax.set_xlim(0, KDE_VIEW_MAX)
    ax.set_xlabel('Wait (s)')
    ax.set_ylabel('Density')
    ax.set_title('Pooled trial waits (all trials)', fontsize=10)
    ax.legend(frameon=False, fontsize=9)


def plot(pm_late, curve_all, rec_late, optima, trials_late, out_name):
    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(16, 4.8),
                                        gridspec_kw={'width_ratios': [1, 1.7, 1.2]})
    rng = np.random.default_rng(C.RANDOM_SEED)
    _box_panel(axA, pm_late, rec_late, optima, rng)
    _line_panel(axB, curve_all)
    _kde_panel(axC, trials_late, rng)
    fig.suptitle('Figure 1 — Short vs Long groups wait different amounts '
                 '(same reward function)', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(C.FIG_DIR, out_name)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    trials = C.load_trials()
    optima = {g: C.optimal_wait(C.BG_MEAN_S[g])[0] for g in C.GROUP_ORDER}
    trials_late = C.late_sessions(trials)

    # Box + KDE describe settled behavior (late 1/3); line shows full progression.
    pm_late = per_mouse_means(trials_late)
    pm_late.to_csv(os.path.join(C.RESULTS_DIR, 'group_wait_per_mouse_late.csv'), index=False)
    curve_all = per_session_curve(trials)
    rec_late = group_stats(pm_late, 'late sessions (last 1/3)')
    rec_all = group_stats(per_mouse_means(trials), 'all sessions')   # reported for reference

    plot(pm_late, curve_all, rec_late, optima, trials_late, 'group_wait_difference.png')

    pd.DataFrame([rec_late, rec_all]).to_csv(
        os.path.join(C.RESULTS_DIR, 'group_wait_stats.csv'), index=False)


if __name__ == '__main__':
    main()
