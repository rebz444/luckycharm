"""Test 3 (figure2_v3.md) — Where does the clean-timed target sit, per group?  [A vs B]

The decisive unknown: does Short's CLEAN-TIMED wait aim short (A: genuinely short target) or
only look short because the group mean is diluted by cue_off-timers (B: dilution)?

K = 2 (committed: Test 4 anchor-distinctness + stability favor K=2 over K=3).

Trials: timed-state (GLM-HMM K=2, the longer-wait state), good_trial, last-1/3, per mouse, BOTH
outcomes (do NOT restrict to reward-anchored). Report in the cue_off frame (time_waited) vs the
reward-rate optimum (Short 3.86 s, Long 5.03 s). Descriptive — we do NOT assume rate-optimization.

Readout per mouse: MEDIAN and MEAN timed-state time_waited (the wait is heavily right-skewed, so
the two can disagree — both reported). Compared to (a) the optimum and (b) the all-trials
undershoot baseline (per-mouse median over all non-miss last-1/3 trials).

Verdict: Short timed target ≈ 3.86 -> undershoot was dilution (B). ≈ 2.1 (well short) -> genuinely
short target (A), at least for Short. Long expected near 5.03 either way.

Outputs (PNG only + tables + note) under figures/fig2_v3/ and results/fig2_v3/.
Run:  python analysis/fig2_v3/test3_timed_target.py
"""

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import common_v3 as V

K = int(sys.argv[1]) if len(sys.argv) > 1 else 2   # K=2 committed; pass 3 to inspect K=3
SUFFIX = '' if K == 2 else f'_k{K}'
LABEL_FILE = f'trial_modes_k{K}_alltrials.csv'
LABEL_KEYS = ['mouse', 'dir', 'block_num', 'session_trial_num']
TRIAL_COLS = ['mouse', 'group', 'session', 'dir', 'block_num', 'session_trial_num',
              'time_waited', 'good_trial', 'miss_trial', 'previous_trial_reward']
MIN_TRIALS = 15          # min timed good trials for a per-mouse estimate


def load():
    df = pd.read_csv(V.TRIALS_PATH, usecols=TRIAL_COLS)
    df['session_trial_num'] = df['session_trial_num'].astype(int)
    df = V.SESSION_SETS['last_third'](df)
    lab = pd.read_csv(os.path.join(V.A.RESULTS_DIR, LABEL_FILE), usecols=LABEL_KEYS + ['mode'])
    lab['session_trial_num'] = lab['session_trial_num'].astype(int)
    df = df.merge(lab.rename(columns={'mode': 'state'}), on=LABEL_KEYS, how='left')
    df['prev_rew'] = np.where(df['previous_trial_reward'] > 0, 'rewarded', 'omission')
    return df


def timed_state(df):
    """The longer-mean-wait GLM-HMM K=2 state = the reward-timing (timed) state."""
    nm = df[~df['miss_trial'].astype(bool)]
    return int(nm.groupby('state')['time_waited'].mean().idxmax())


def per_mouse(df, timed):
    """Per-mouse timed-state good-trial target (median & mean), + by-outcome, + baseline."""
    nm = df[~df['miss_trial'].astype(bool)]
    sub = nm[(nm['state'] == timed) & (nm['good_trial'].astype(bool))]
    rows = []
    for (g, m), gm in sub.groupby(['group', 'mouse']):
        if len(gm) < MIN_TRIALS:
            continue
        base = nm[nm['mouse'] == m]['time_waited']          # all non-miss = undershoot baseline
        rec = dict(mouse=m, group=g, n=len(gm),
                   med=gm['time_waited'].median(), mean=gm['time_waited'].mean(),
                   baseline_med=base.median(), optimum=V.OPTIMA[g])
        for oc in ['rewarded', 'omission']:
            v = gm.loc[gm['prev_rew'] == oc, 'time_waited']
            rec[f'med_{oc}'] = v.median() if len(v) >= 8 else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def summarize(pm):
    out = []
    for g in V.GROUP_ORDER:
        s = pm[pm['group'] == g]
        opt = V.OPTIMA[g]
        n_below = int((s['med'] < opt).sum())
        p_med = wilcoxon(s['med'] - opt)[1] if len(s) >= 5 else np.nan
        p_mean = wilcoxon(s['mean'] - opt)[1] if len(s) >= 5 else np.nan
        out.append(dict(group=g, n_mice=len(s), optimum=opt,
                        grp_med=s['med'].median(), grp_mean=s['mean'].mean(),
                        baseline=s['baseline_med'].median(),
                        n_below_opt=n_below, p_med_vs_opt=p_med, p_mean_vs_opt=p_mean))
        print(f"  {V.GROUP_LABELS[g]}: timed target median {s['med'].median():.2f} / mean "
              f"{s['mean'].mean():.2f}  (optimum {opt:.2f}; baseline med {s['baseline_med'].median():.2f})"
              f"  | {n_below}/{len(s)} mice below optimum (median)  "
              f"p(med vs opt)={p_med:.1e}, p(mean vs opt)={p_mean:.1e}")
        # outcome split
        for oc in ['rewarded', 'omission']:
            v = s[f'med_{oc}'].dropna()
            print(f"       after {oc:8s}: median target {v.median():.2f} (n={len(v)})")
    return pd.DataFrame(out)


def fig_target(pm):
    """Per-mouse timed target by group: median (left) and mean (right) vs optimum + baseline."""
    rng = np.random.default_rng(V.RANDOM_SEED)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharex=True)
    for ci, stat in enumerate(['med', 'mean']):
        ax = axes[ci]
        for xi, g in enumerate(V.GROUP_ORDER):
            s = pm[pm['group'] == g]
            x = xi + (rng.random(len(s)) - 0.5) * 0.22
            ax.scatter(x, s[stat], color=V.PALETTE[g], alpha=0.8, s=34, zorder=3)
            gm = s[stat].median() if stat == 'med' else s[stat].mean()
            ax.plot([xi - 0.28, xi + 0.28], [gm, gm], color='k', lw=2.5, zorder=4)
            ax.plot([xi - 0.3, xi + 0.3], [V.OPTIMA[g]] * 2, color=V.PALETTE[g], ls='--', lw=2,
                    label='optimum' if xi == 0 else None)
            ax.plot([xi - 0.3, xi + 0.3], [s['baseline_med'].median()] * 2, color='gray',
                    ls=':', lw=1.5, label='all-trials baseline' if xi == 0 else None)
        ax.set_xticks([0, 1]); ax.set_xticklabels([V.GROUP_LABELS[g] for g in V.GROUP_ORDER])
        ax.set_ylabel(f'timed-state {"median" if stat == "med" else "mean"} wait (s)')
        ax.set_title(f'per-mouse {"median" if stat == "med" else "mean"}')
        ax.set_ylim(0, max(6.5, pm[stat].max() * 1.05))
        ax.legend(fontsize=7, loc='upper left'); V.despine(ax)
    fig.suptitle(f'Test 3 (K={K}) — clean-timed target per group vs reward-rate optimum (A vs B)\n'
                 'dashed = optimum, dotted = all-trials undershoot baseline, black bar = group',
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    V.savefig(fig, 'test3_timed_target' + SUFFIX); plt.close(fig)


def fig_dist(df, timed):
    """Timed-state good-trial wait distribution (pooled per group) vs optimum."""
    fig, ax = plt.subplots(figsize=(7, 4.4))
    nm = df[~df['miss_trial'].astype(bool)]
    sub = nm[(nm['state'] == timed) & (nm['good_trial'].astype(bool))]
    for g in V.GROUP_ORDER:
        v = sub.loc[sub['group'] == g, 'time_waited']
        v = v[v < v.quantile(0.99)]
        ax.hist(v, bins=80, density=True, histtype='step', lw=2, color=V.PALETTE[g],
                label=f'{V.GROUP_LABELS[g]} (med {v.median():.2f}, mean {v.mean():.2f})')
        ax.axvline(V.OPTIMA[g], color=V.PALETTE[g], ls='--', lw=1.8)
    ax.set_xlim(0, 12); ax.set_xlabel('timed-state good-trial wait (s)')
    ax.set_ylabel('density')
    ax.set_title(f'Test 3 (K={K}) — timed-state wait distribution (dashed = optimum)')
    ax.legend(fontsize=8); V.despine(ax)
    fig.tight_layout()
    V.savefig(fig, 'test3_timed_dist' + SUFFIX); plt.close(fig)


def main():
    V.apply_style()
    df = load()
    timed = timed_state(df)
    print(f"[test3] {len(df):,} last-1/3 trials, {df['mouse'].nunique()} mice; K={K}, "
          f"timed state = {timed}; optima {V.OPTIMA}\n=== timed-state clean target (good trials) ===")
    pm = per_mouse(df, timed)
    pm.to_csv(os.path.join(V.RESULTS_V3, f'test3_timed_target{SUFFIX}.csv'), index=False)
    summary = summarize(pm)
    fig_target(pm)
    fig_dist(df, timed)

    note = [f'Test 3 — clean-timed target per group (A vs B for the group gap). K={K}.',
            f'Timed state = longest-wait GLM-HMM K={K} state ({timed}); good trials, last-1/3, both '
            f'outcomes. Optima: Short {V.OPTIMA["s"]:.2f}s, Long {V.OPTIMA["l"]:.2f}s. Wait is '
            'right-skewed -> median AND mean reported.', '']
    for _, r in summary.iterrows():
        note.append(f"{V.GROUP_LABELS[r['group']]}: target median {r['grp_med']:.2f} / mean "
                    f"{r['grp_mean']:.2f} vs optimum {r['optimum']:.2f} (baseline {r['baseline']:.2f}); "
                    f"{r['n_below_opt']}/{r['n_mice']} below opt (median); "
                    f"p_med={r['p_med_vs_opt']:.1e}, p_mean={r['p_mean_vs_opt']:.1e}")
    if K == 2:
        note += ['',
                 'VERDICT (K=2, committed) — the group gap splits A vs B BY GROUP:',
                 '- SHORT = A (genuinely short target). The clean-timed target is well short of '
                 'optimum (median 1.73 / mean 2.72 vs 3.86; 14/14 mice below by both). Restricting '
                 'to the timed good-trial state barely moves it up from the all-trials baseline '
                 '(1.34), so the undershoot is NOT dilution -- Short really aims short. Matches '
                 'Test 1 (no censored cue_off-aiming mass in Short to dilute).',
                 '- LONG = B (dilution). The clean-timed target jumps from baseline 1.83 to '
                 '~optimum (mean 5.82 ~ 5.03, n.s.; median 3.01), so most of Long\'s all-trials '
                 'undershoot was dilution by the censored cue_off-aiming subpopulation.',
                 'Caveat: waits are right-skewed; Long reaches optimum by MEAN but stays below by '
                 'MEDIAN (3.01). The robust contrast is relative: dilution moves Long a lot but '
                 'Short barely, so Short is genuinely short and Long is largely diluted.']
    else:
        note += ['',
                 f'K={K} INSPECTION (committed K=2 is the canonical run). Splitting off satiety '
                 'raises both timed targets vs K=2 (memo prediction). But the MEAN is unreliable '
                 'here -- Long overshoots the optimum by mean (skew) -- so read the MEDIAN: both '
                 'groups still undershoot, Short more so. Verdict (Short=A, Long=B) is unchanged '
                 'by the robust median; the gap just narrows.']
    V.write_note('test3_timed_target' + SUFFIX, note)


if __name__ == '__main__':
    main()
