"""Figure 1 — Task 2: Learning curves.

Per mouse, per session (ordered by `session` = training-day index), compute:
    median time_waited
    CV of time_waited    (std/mean across trials in the session)
    fraction rewarded    (mean of reward > 0)
    miss-trial rate      (mean of miss_trial)
    BG-violation rate    (mean bg_repeats per trial; restarts caused by BG licks)
    reward rate          (session reward / session_time, from sessions_cleaned)

Three figures, all aggregated PER MOUSE then across mice (brief §0.1):
  (1) task2_learning_curves.png    — metric vs training session, mean ± SEM per group
  (2) task2_early_vs_late_box.png  — paired box plots, first 5 sessions vs last 1/3,
                                     per group, with per-mouse connecting lines and a
                                     per-group phase-LMM star (mouse random effect).
  (3) task2_early_vs_late_box_4panel.png — the Fig 1 panel: the four ROW_METRICS as
                                     columns, boxes as in (2) on top, the learning curves
                                     underneath (each mouse smoothed with a 5-session rolling
                                     mean, then mean ± SEM across mice per group; first 5
                                     sessions shaded).

Writes the per-mouse-per-session metric table to results/ so Task 3 reuses it.

Run:  python analysis/fig1/task2_learning_curves.py        (recompute + all figures)
      python analysis/fig1/task2_learning_curves.py plot   (redraw (3) from the cached table)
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
    ('reward_rate',  'Reward rate (µl/s)', 'Reward rate'),
    ('bg_violation', 'BG restarts / trial', 'BG-violation rate'),
    ('miss_rate',    'Miss-trial rate',     'Miss-trial rate'),
    ('frac_rewarded', 'Fraction rewarded',  'Fraction rewarded'),
]

# Compact Fig 1 learning panel: the four metrics that cleanly show acquisition,
# in one row (median wait moves to the group-difference figure; fraction rewarded
# is redundant with reward rate). Order as requested.
ROW_METRICS = [
    ('bg_violation', 'BG restarts / trial', 'BG-violation rate'),
    ('reward_rate',  'Reward rate (µl/s)', 'Reward rate'),
    ('cv_wait',      'CV of wait',          'CV of time waited'),
    ('miss_rate',    'Miss-trial rate',     'Miss-trial rate'),
]


def _cv(x):
    x = np.asarray(x, dtype=float)
    m = np.nanmean(x)
    return np.nanstd(x, ddof=1) / m if m else np.nan


def compute_session_metrics(trials):
    """One row per (mouse, session) with the trial-derived Task 2 metrics."""
    trials = trials.copy()
    trials['miss_trial'] = trials['miss_trial'].astype(bool)
    # Wait-based metrics use completed trials only: a miss is not a 60 s wait (until 2026-11-16 they
    # were counted at the 60 s cap). Misses still count in miss_rate and frac_rewarded below, and in
    # reward_rate (rewards / session_time); end-of-run disengagement misses are already dropped by
    # 6_data_cleaning.
    hits = trials.loc[~trials['miss_trial']]
    wait = (hits.groupby(['group', 'mouse', 'session'])['time_waited']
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

BOX_SUPTITLE = (f'Task 2 — early (first {N_EARLY} sessions) vs late (last 1/3) per mouse '
                '(LMM phase test, mouse random effect: *** p<.001, ** p<.01, * p<.05)')


def _box_panel(ax, session_metrics, tagged, key, ylabel, title):
    """One metric: first-`N_EARLY`-sessions vs last-1/3 paired boxes, per group.

    Per-mouse early/late values (connecting lines + dots), boxes per group, and a
    per-group phase-LMM significance star (mouse random effect).
    """
    from task2_stats import fit_phase   # lazy import (avoids circular import)
    pos = {'s': (1, 2), 'l': (4, 5)}   # (early, late) x-positions per group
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


def plot_paired_boxplots(session_metrics, metrics=METRICS,
                         out_name='task2_early_vs_late_box.png', ncols=3):
    """Grid of `_box_panel`s, `ncols` columns over `metrics`."""
    from task2_stats import tag_phase   # lazy import (avoids circular import)
    tagged = tag_phase(session_metrics)

    nrows = int(np.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.3 * ncols, 4.7 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (key, ylabel, title) in zip(axes, metrics):
        _box_panel(ax, session_metrics, tagged, key, ylabel, title)
    for ax in axes[len(metrics):]:   # hide any unused grid cells
        ax.set_visible(False)

    fig.suptitle(BOX_SUPTITLE, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = os.path.join(C.FIG_DIR, out_name)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# Figure 1 learning panel: early-vs-late boxes (top) + learning curves (bottom)
# =============================================================================

MIN_MICE_CURVE = 5   # draw a group's mean only at sessions with >= this many mice (as sb4)
SMOOTH = 5           # per-mouse curves: centered rolling mean over this many sessions...
SMOOTH_MIN = 3       # ...needing at least this many sessions in the window (edges, gaps)


def smoothed_by_mouse(session_metrics, key):
    """session x mouse table: each mouse's `SMOOTH`-session centered rolling mean of `key`."""
    out = {}
    for m, d in session_metrics.groupby('mouse'):
        s = d.set_index('session')[key].sort_index()
        s = s.reindex(np.arange(s.index.min(), s.index.max() + 1))   # a gap stays a gap
        out[m] = s.rolling(SMOOTH, center=True, min_periods=SMOOTH_MIN).mean()
    return pd.DataFrame(out)


def _curve_panel(ax, session_metrics, key, ylabel, xmax):
    """Both groups' learning curves on one axis: each mouse's values smoothed with a
    `SMOOTH`-session centered rolling mean, then mean ± SEM across mice (sessions with
    >= MIN_MICE_CURVE mice), in the group color. First `N_EARLY` sessions shaded (the 'early'
    window). Display only: the stars in the box row come from the phase LMM on raw values.
    """
    ax.axvspan(-0.5, N_EARLY - 0.5, color='0.9', lw=0, zorder=0)
    for grp in C.GROUP_ORDER:
        piv = smoothed_by_mouse(session_metrics[session_metrics['group'] == grp], key)
        n = piv.notna().sum(1)
        mu = piv.mean(1).where(n >= MIN_MICE_CURVE)
        se = (piv.std(1, ddof=1) / np.sqrt(n)).where(n >= MIN_MICE_CURVE)
        ax.fill_between(mu.index, mu - se, mu + se, color=C.PALETTE[grp], alpha=0.25, lw=0,
                        zorder=1)
        ax.plot(mu.index, mu, color=C.PALETTE[grp], lw=1.8, zorder=2)
    if key in ('miss_rate', 'bg_violation'):
        ax.set_ylim(bottom=0)
    ax.set_xlim(-0.5, xmax)
    ax.set_xlabel('Training session')
    ax.set_ylabel(ylabel)


def plot_box_and_curves(session_metrics, metrics=ROW_METRICS,
                        out_name='task2_early_vs_late_box_4panel.png'):
    """Fig 1 learning panel, one column per metric: early-vs-late paired boxes on top, the
    smoothed learning curves of both groups (mean ± SEM across mice) underneath."""
    from task2_stats import tag_phase   # lazy import (avoids circular import)
    tagged = tag_phase(session_metrics)

    ncols = len(metrics)
    fig, axes = plt.subplots(2, ncols, figsize=(5.3 * ncols, 9.0),
                             gridspec_kw={'height_ratios': [1.0, 0.85]})
    xmax = session_metrics['session'].max()
    for j, (key, ylabel, title) in enumerate(metrics):
        _box_panel(axes[0, j], session_metrics, tagged, key, ylabel, title)
        _curve_panel(axes[1, j], session_metrics, key, ylabel, xmax)

    fig.suptitle(BOX_SUPTITLE, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=2.5)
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
    plot_box_and_curves(session_metrics)                        # Fig 1 panel: boxes + curves
    return session_metrics


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'plot':   # redraw the Fig 1 panel from the cache
        plot_box_and_curves(pd.read_csv(PER_SESSION_CSV))
    else:
        main()
