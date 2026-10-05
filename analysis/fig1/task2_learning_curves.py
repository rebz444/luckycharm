"""Figure 1 — Task 2: Learning curves.

Per mouse, per session (ordered by `session` = training-day index), compute:
    median time_waited
    CV of time_waited    (std/mean across trials in the session)
    fraction rewarded    (mean of reward > 0)
    miss-trial rate      (mean of miss_trial)
    BG-violation rate    (mean bg_repeats per trial; restarts caused by BG licks)
    reward rate          (session reward / session_time, from sessions_cleaned)

Two figures, both aggregated PER MOUSE then across mice (brief §0.1):
  (1) task2_learning_curves.png    — metric vs training session, mean ± SEM per group
  (2) task2_early_vs_late_box.png  — paired box plots, first 5 sessions vs last 1/3,
                                     per group, with per-mouse connecting lines and a
                                     paired Wilcoxon test.

Writes the per-mouse-per-session metric table to results/ so Task 3 reuses it.

Run:  python analysis/fig1/task2_learning_curves.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C

PER_SESSION_CSV = os.path.join(C.RESULTS_DIR, 'task2_session_metrics.csv')

N_EARLY = 5   # "early" = first 5 sessions; "late" = last 1/3 of each mouse's sessions

# (column, y-axis label, panel title) — order: strongest learning signals grouped first
METRICS = [
    ('median_wait',  'Median wait (s)',     'Median time waited'),
    ('cv_wait',      'CV of wait',          'CV of time waited'),
    ('reward_rate',  'Reward rate (rew/s)', 'Reward rate'),
    ('bg_violation', 'BG restarts / trial', 'BG-violation rate'),
    ('miss_rate',    'Miss-trial rate',     'Miss-trial rate'),
    ('frac_rewarded', 'Fraction rewarded',  'Fraction rewarded'),
]

# Compact Fig 1 learning panel: the four metrics that cleanly show acquisition,
# in one row (median wait moves to the group-difference figure; fraction rewarded
# is redundant with reward rate). Order as requested.
ROW_METRICS = [
    ('bg_violation', 'BG restarts / trial', 'BG-violation rate'),
    ('reward_rate',  'Reward rate (rew/s)', 'Reward rate'),
    ('miss_rate',    'Miss-trial rate',     'Miss-trial rate'),
    ('cv_wait',      'CV of wait',          'CV of time waited'),
]


def _cv(x):
    x = np.asarray(x, dtype=float)
    m = np.nanmean(x)
    return np.nanstd(x, ddof=1) / m if m else np.nan


def compute_session_metrics(trials):
    """One row per (mouse, session) with the trial-derived Task 2 metrics."""
    trials = trials.copy()
    trials['miss_trial'] = trials['miss_trial'].astype(bool)
    # Wait-based metrics include miss trials at the 60 s cap (time_waited = 60.0).
    wait = (trials.groupby(['group', 'mouse', 'session'])['time_waited']
            .agg(median_wait='median', cv_wait=_cv))
    rates = trials.groupby(['group', 'mouse', 'session']).agg(
        n_trials=('time_waited', 'size'),
        frac_rewarded=('reward', lambda r: np.mean(np.asarray(r) > 0)),
        miss_rate=('miss_trial', 'mean'),
        bg_violation=('bg_repeats', 'mean'),
    )
    return rates.join(wait).reset_index()


def add_reward_rate(session_metrics, sessions_log):
    """Merge reward_rate = rewards / session_time (per mouse-session) from the log."""
    if 'reward_rate' in session_metrics.columns:
        return session_metrics
    s = sessions_log.copy()
    s['reward_rate'] = s['rewards'] / s['session_time']
    rr = s[['mouse', 'session', 'reward_rate']].drop_duplicates(['mouse', 'session'])
    return session_metrics.merge(rr, on=['mouse', 'session'], how='left')


def aggregate_across_mice(session_metrics, metric):
    """Mean ± SEM across mice at each session index, per group."""
    return (session_metrics
            .groupby(['group', 'session'])[metric]
            .agg(mean='mean', sem=C.sem, n_mice='count')
            .reset_index())


def early_late_table(session_metrics, metric, n_early=N_EARLY):
    """Per mouse: mean of metric over first `n_early` sessions vs last 1/3 of sessions."""
    rows = []
    for (g, mo), d in session_metrics.groupby(['group', 'mouse']):
        d = d.sort_values('session')
        n = len(d)
        n_late = int(np.ceil(n / 3))
        rows.append({
            'group': g, 'mouse': mo,
            'early': d[metric].iloc[:n_early].mean(),
            'late': d[metric].iloc[-n_late:].mean(),
        })
    return pd.DataFrame(rows)


# =============================================================================
# Figure 1: learning curves over sessions
# =============================================================================

def plot_learning_curves(session_metrics, session_cap=None):
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    axes = axes.ravel()
    for ax, (key, ylabel, title) in zip(axes, METRICS):
        agg = aggregate_across_mice(session_metrics, key)
        if session_cap is not None:
            agg = agg[agg['session'] <= session_cap]
        for grp in C.GROUP_ORDER:
            d = agg[agg['group'] == grp]
            ax.plot(d['session'], d['mean'], marker=C.MARKERS[grp], ms=3,
                    color=C.PALETTE[grp], label=C.GROUP_LABELS[grp])
            ax.fill_between(d['session'], d['mean'] - d['sem'], d['mean'] + d['sem'],
                            color=C.PALETTE[grp], alpha=0.22)
        ax.set_title(title)
        ax.set_xlabel('Training session')
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=8)

    # n-mice context panel
    ax = axes[len(METRICS)]
    for grp in C.GROUP_ORDER:
        d = aggregate_across_mice(session_metrics, 'median_wait')
        d = d[d['group'] == grp]
        if session_cap is not None:
            d = d[d['session'] <= session_cap]
        ax.plot(d['session'], d['n_mice'], color=C.PALETTE[grp], label=C.GROUP_LABELS[grp])
    ax.set_title('Mice contributing per session')
    ax.set_xlabel('Training session'); ax.set_ylabel('# mice')
    ax.legend(frameon=False, fontsize=8)
    for ax in axes[len(METRICS) + 1:]:
        ax.set_visible(False)

    fig.suptitle('Figure 1 — Task 2: Learning curves (mean ± SEM across mice)', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = os.path.join(C.FIG_DIR, 'task2_learning_curves.png')
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# Figure: paired early-vs-late box plots
# =============================================================================

def plot_paired_boxplots(session_metrics, metrics=METRICS,
                         out_name='task2_early_vs_late_box.png', ncols=3):
    """Per metric: first-`N_EARLY`-sessions vs last-1/3 paired boxes, per group.

    Per-mouse early/late values (connecting lines + dots), boxes per group, and a
    per-group phase-LMM significance star (mouse random effect). Laid out in a grid
    of `ncols` columns over `metrics`; the Figure-1 panel uses ROW_METRICS, ncols=4.
    """
    from task2_stats import tag_phase, fit_phase   # lazy import (avoids circular import)
    tagged = tag_phase(session_metrics)

    nrows = int(np.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.3 * ncols, 4.7 * nrows))
    axes = np.atleast_1d(axes).ravel()
    pos = {'s': (1, 2), 'l': (4, 5)}   # (early, late) x-positions per group

    for ax, (key, ylabel, title) in zip(axes, metrics):
        el = early_late_table(session_metrics, key)
        ymax = np.nanmax(el[['early', 'late']].values)
        for grp in C.GROUP_ORDER:
            sub = el[el['group'] == grp].dropna(subset=['early', 'late'])
            pe, pl = pos[grp]
            # per-mouse connecting lines
            for _, r in sub.iterrows():
                ax.plot([pe, pl], [r['early'], r['late']], color='gray',
                        alpha=0.35, lw=0.6, zorder=1)
            bp = ax.boxplot([sub['early'], sub['late']], positions=[pe, pl],
                            widths=0.6, patch_artist=True, showfliers=False, zorder=2)
            for i, patch in enumerate(bp['boxes']):
                patch.set_facecolor(C.PALETTE[grp])
                patch.set_alpha(0.35 if i == 0 else 0.85)
            for med in bp['medians']:
                med.set_color('k')
            ax.scatter([pe] * len(sub), sub['early'], color=C.PALETTE[grp],
                       s=12, alpha=0.7, zorder=3, edgecolor='none')
            ax.scatter([pl] * len(sub), sub['late'], color=C.PALETTE[grp],
                       s=12, alpha=0.7, zorder=3, edgecolor='none')
            # LMM phase test (early vs late, mouse as random effect)
            phase_data = tagged[(tagged['group'] == grp) & (tagged['phase'].notna())]
            try:
                _, p = fit_phase(phase_data, key)
            except Exception:
                p = np.nan
            yb = ymax * 1.05
            ax.plot([pe, pl], [yb, yb], 'k-', lw=0.8)
            ax.text((pe + pl) / 2, yb, C.stars(p), ha='center', va='bottom', fontsize=10)
            # group label under the pair
            ax.text((pe + pl) / 2, -0.13, C.GROUP_LABELS[grp], ha='center', va='top',
                    transform=ax.get_xaxis_transform(), fontsize=9,
                    color=C.PALETTE[grp])
        ax.set_xticks([1, 2, 4, 5])
        ax.set_xticklabels(['early', 'late', 'early', 'late'], fontsize=8)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(top=ymax * 1.15)

    for ax in axes[len(metrics):]:   # hide any unused grid cells
        ax.set_visible(False)

    fig.suptitle(f'Task 2 — early (first {N_EARLY} sessions) vs late (last 1/3) per mouse '
                 '(LMM phase test, mouse random effect: *** p<.001, ** p<.01, * p<.05)',
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = os.path.join(C.FIG_DIR, out_name)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    trials = C.load_trials()
    session_metrics = compute_session_metrics(trials)
    session_metrics = add_reward_rate(session_metrics, C.load_sessions())
    session_metrics.to_csv(PER_SESSION_CSV, index=False)
    print(f"Saved {PER_SESSION_CSV}  ({len(session_metrics)} mouse-sessions)")
    plot_learning_curves(session_metrics)
    plot_paired_boxplots(session_metrics)                       # full 6-metric grid
    plot_paired_boxplots(session_metrics, metrics=ROW_METRICS,  # Fig 1 compact 1x4
                         out_name='task2_early_vs_late_box_4panel.png', ncols=4)
    return session_metrics


if __name__ == '__main__':
    main()
