"""Learning-metric candidates: the four Fig 1 learning metrics next to a-priori alternatives, for
choosing the learning panel. Same layout as task2_early_vs_late_box.png (per-mouse early = first
N_EARLY sessions vs late = last 1/3), with BOTH tests printed above each group:
    trend  per-group LMM  metric ~ log(session + 1), mouse random intercept + slope (task2_stats)
    e/l    per-group LMM  metric ~ phase (early vs late)                           (task2_stats)
    n/N    mice whose late value moved in the learning direction
Every panel is shown whatever its result. Trials: stall trials dropped (loader); end-of-run
disengagement misses are already out of trials_cleaned; wait metrics use completed trials only.

Candidates (computed here from trials, not in task2_session_metrics.csv):
    p_violation   fraction of trials with >= 1 background restart (rule compliance per trial)
    sd_log_wait   SD of log(wait) on completed trials (timing spread in log space, Fig 2 convention)
    reactive_frac fraction of completed trials with wait < 0.5 s (the rate model's REACT cut)

Run:  python task2_metric_candidates.py   -> figures/fig1/task2_metric_candidates.png
"""

import os
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C
from task2_learning_curves import N_EARLY, PER_SESSION_CSV, early_late_table
from task2_stats import tag_phase, fit_phase, fit_logsession

REACT = 0.5
# (key, y label, title, learning direction: +1 up, -1 down, 0 none expected, current pick?)
PANELS = [
    ('bg_violation', 'BG restarts / trial', 'BG restarts / trial', -1, True),
    ('p_violation', 'P(trial has a BG lick)', 'Trials with any BG lick', -1, False),
    ('reward_rate', 'Reward rate (µl/s)', 'Reward rate', +1, True),
    ('cv_wait', 'CV of wait', 'CV of wait', -1, True),
    ('sd_log_wait', 'SD of log wait', 'SD of log wait', -1, False),
    ('reactive_frac', f'P(wait < {REACT} s)', 'Reactive waits', -1, False),
    ('miss_rate', 'Miss-trial rate', 'Miss rate', -1, True),
    ('median_wait', 'Median wait (s)', 'Median wait', 0, False),
    ('frac_rewarded', 'Fraction rewarded', 'Fraction rewarded', 0, False),
]


def session_metrics():
    m = pd.read_csv(PER_SESSION_CSV)
    t = C.load_trials(cols=['mouse', 'group', 'session', 'time_waited', 'miss_trial', 'bg_repeats'],
                      verify_scale=False)
    t['miss_trial'] = t['miss_trial'].astype(bool)
    h = t[~t['miss_trial']]
    keys = ['group', 'mouse', 'session']
    extra = pd.concat([
        t.groupby(keys)['bg_repeats'].apply(lambda x: (x > 0).mean()).rename('p_violation'),
        h.groupby(keys)['time_waited'].apply(lambda x: np.log(x.clip(lower=0.05)).std()).rename('sd_log_wait'),
        h.groupby(keys)['time_waited'].apply(lambda x: (x < REACT).mean()).rename('reactive_frac'),
    ], axis=1).reset_index()
    return m.merge(extra, on=keys, how='left')


def _p(x):
    return 'n/a' if not np.isfinite(x) else (f'{x:.0e}' if x < 1e-3 else f'{x:.2g}')


def panel(ax, sm, tagged, key, ylabel, title, sign, current):
    pos = {'s': (1, 2), 'l': (4, 5)}
    el = early_late_table(sm, key)
    vals = el[['early', 'late']].values
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    span = hi - lo
    for grp in C.GROUP_ORDER:
        sub = el[el['group'] == grp].dropna(subset=['early', 'late'])
        pe, pl = pos[grp]
        for _, r in sub.iterrows():
            ax.plot([pe, pl], [r['early'], r['late']], color='0.6', alpha=0.45, lw=0.6, zorder=1)
        bp = ax.boxplot([sub['early'], sub['late']], positions=[pe, pl], widths=0.6,
                        patch_artist=True, showfliers=False, zorder=2)
        for i, patch in enumerate(bp['boxes']):
            patch.set_facecolor(C.PALETTE[grp]); patch.set_alpha(0.35 if i == 0 else 0.85)
        for med in bp['medians']:
            med.set_color('k')
        for x, col in ((pe, 'early'), (pl, 'late')):
            ax.scatter([x] * len(sub), sub[col], color=C.PALETTE[grp], s=10, alpha=0.75,
                       zorder=3, edgecolor='none')
        d = sm[sm['group'] == grp].dropna(subset=[key]).copy()
        ph = tagged[(tagged['group'] == grp) & tagged['phase'].notna()].dropna(subset=[key])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                _, slope, p_tr = fit_logsession(d, key)
            except Exception:
                slope, p_tr = np.nan, np.nan
            try:
                _, p_el = fit_phase(ph, key)
            except Exception:
                p_el = np.nan
        delta = sub['late'] - sub['early']
        n_dir = int((np.sign(delta) == sign).sum()) if sign else int((delta > 0).sum())
        dir_lab = 'improve' if sign else 'rise'
        sig = (p_tr < 0.05) or (p_el < 0.05)
        ax.text((pe + pl) / 2, hi + 0.08 * span,
                f'trend {_p(p_tr)}\ne/l {_p(p_el)}\n{n_dir}/{len(sub)} {dir_lab}',
                ha='center', va='bottom', fontsize=7.2, linespacing=1.15,
                color='k' if sig else '0.45', fontweight='bold' if sig else 'normal')
        ax.text((pe + pl) / 2, -0.10, C.GROUP_LABELS[grp], ha='center', va='top',
                transform=ax.get_xaxis_transform(), fontsize=8.5, color=C.PALETTE[grp])
    ax.set_xticks([1, 2, 4, 5]); ax.set_xticklabels(['early', 'late'] * 2, fontsize=8)
    ax.set_ylim(lo - 0.05 * span, hi + 0.42 * span)
    ax.set_ylabel(ylabel)
    ax.set_title(title + ('  [current]' if current else ''), fontsize=11,
                 fontweight='bold' if current else 'normal')
    ax.spines[['top', 'right']].set_visible(False)


def main():
    sm = session_metrics()
    tagged = tag_phase(sm)
    fig, axes = plt.subplots(3, 3, figsize=(14, 12.5))
    for ax, (key, yl, title, sign, cur) in zip(axes.ravel(), PANELS):
        panel(ax, sm, tagged, key, yl, title, sign, cur)
    fig.suptitle(f'Learning-metric candidates, {sm["mouse"].nunique()} mice: early (first {N_EARLY} '
                 f'sessions) vs late (last 1/3). Bold = p < 0.05 on either test.', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = os.path.join(C.FIG_DIR, 'task2_metric_candidates.png')
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f'Saved {out}')


if __name__ == '__main__':
    main()
