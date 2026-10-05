"""Item 4 — Target-interval identification: what interval do the mice time?

Two parts:

  PART A (cue_off frame) — the undershoot test. Using the timed (deliberate) component of
    the wait-from-cue_off mixture (Item 2), is its location at the reward-rate optimum while
    the OVERALL mean undershoots (undershoot = mixture artifact), or does the timed component
    itself undershoot (undershoot is real)? Per-mouse Wilcoxon of (timed_loc - optimum) and
    (overall_mean - optimum).

  PART B (last-BG-lick / restart frame) — the user's 4a vs 4b. For trials timed from the last
    background restart lick, does the waited interval peak at the MEAN BG length (4a: "wait
    1 s / 5 s") or the MINIMUM BG length (4b: uncertainty-averse "wait 0.8 s / 4 s so the
    lick lands before cue_off and the timer simply restarts")? We also include the optimum
    expressed in the restart frame (optimum + mean residual-BG). Each mouse's timed-component
    location on time_since_last_BG_lick is assigned to its nearest candidate (log distance),
    with a per-candidate Wilcoxon across mice.

Output: results/target_interval_*.csv + figure target_interval.png

Run:  python analysis/fig2/target_interval.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import common as C
import anchors as A
from task4_wait_distribution import decompose_mouse

SESSION_KEY = 'last_third'
MIN_TRIALS = 200

# Candidate timed intervals (per group), restart-frame uses BG mean / min directly.
BG_MEAN = {'s': 1.0, 'l': 5.0}
BG_MIN = {'s': 0.8, 'l': 4.0}        # mean - 20% (lowest drawn BG)


def _timed_loc(res):
    """Dominant non-reactive component location (s) from a decompose_mouse result."""
    locs = np.array([float(x) for x in res['comp_locs_s'].split(';')])
    weights = np.array([float(x) for x in res['comp_weights'].split(';')])
    order = np.argsort(locs)
    locs, weights = locs[order], weights[order]
    nonreact = locs >= 0.5
    if not nonreact.any():
        return float(locs[np.argmax(weights)])
    li, wi = locs[nonreact], weights[nonreact]
    return float(li[np.argmax(wi)])


def part_a(df):
    """Undershoot test in the cue_off frame.

    Uses each mouse's DOMINANT NON-REACTIVE component on time_waited (not a gate near
    the optimum — that would be circular), so every mouse contributes.
    """
    hits = C.TRIAL_FILTERS['all_trials'](C.SESSION_SETS[SESSION_KEY](df))
    rows = []
    for (group, mouse), g in hits.groupby(['group', 'mouse']):
        wait = g['time_waited'].values
        if wait.size < MIN_TRIALS:
            continue
        res = decompose_mouse(wait, C.OPTIMA[group])
        res.pop('_lw'); res.pop('_gm')
        # transparent multi-component view (task4 philosophy): the undershoot verdict
        # depends on WHICH component you call "the timed mode", so we expose all of them.
        reaches_opt = (res['near_opt_frac'] >= 0.05 and
                       abs(np.log(res['near_opt_loc_s']) - np.log(C.OPTIMA[group])) < np.log(1.5))
        rows.append({'mouse': mouse, 'group': group, 'optimum_s': C.OPTIMA[group],
                     'overall_mean_s': res['overall_mean_s'],
                     'dominant_loc_s': _timed_loc(res),       # principal non-reactive mode
                     'slow_loc_s': res['slow_loc_s'],         # patient (slowest) mode
                     'near_opt_loc_s': res['near_opt_loc_s'],
                     'near_opt_frac': res['near_opt_frac'],
                     'reaches_opt': bool(reaches_opt)})
    tp = pd.DataFrame(rows)
    tp['timed_minus_opt'] = tp['dominant_loc_s'] - tp['optimum_s']
    tp['mean_minus_opt'] = tp['overall_mean_s'] - tp['optimum_s']
    tp['slow_minus_opt'] = tp['slow_loc_s'] - tp['optimum_s']

    print("=== PART A — undershoot test (cue_off frame; transparent multi-component) ===")
    for g in C.GROUP_ORDER:
        s = tp[tp['group'] == g]
        def wp(col):
            d = s[col].dropna()
            return d.mean(), (wilcoxon(d)[1] if len(d) >= 5 else np.nan)
        md, pm = wp('mean_minus_opt')
        dd, pd_ = wp('dominant_minus' if False else 'timed_minus_opt')
        sd, ps = wp('slow_minus_opt')
        print(f"{C.GROUP_LABELS[g]} (n={len(s)}):")
        print(f"    overall mean   - opt = {md:+.2f}s (p={pm:.3f})  [robust undershoot]")
        print(f"    dominant mode  - opt = {dd:+.2f}s (p={pd_:.3f})")
        print(f"    slow mode      - opt = {sd:+.2f}s (p={ps:.3f})")
        print(f"    mice with a component reaching the optimum: "
              f"{int(s['reaches_opt'].sum())}/{len(s)}")
    return tp


def part_b(df):
    """Restart-frame target: mean-BG (4a) vs min-BG (4b) vs optimum-in-frame."""
    filt = A.filter_trials(C.SESSION_SETS[SESSION_KEY](df))
    col = A.TIMING_REFS['last_BG_lick']

    rows = []
    for (group, mouse), g in filt.groupby(['group', 'mouse']):
        sub = g[[col, 'time_waited']].dropna()
        if len(sub) < MIN_TRIALS:
            continue
        res = decompose_mouse(sub[col].values, BG_MEAN[group])
        res.pop('_lw'); res.pop('_gm')
        loc = _timed_loc(res)
        residual = float((sub[col] - sub['time_waited']).mean())   # cue_off - last_BG_lick
        cand = {'min_BG': BG_MIN[group], 'mean_BG': BG_MEAN[group],
                'optimum_frame': C.OPTIMA[group] + residual}
        winner = min(cand, key=lambda k: abs(np.log(loc) - np.log(cand[k])))
        rows.append({'mouse': mouse, 'group': group, 'timed_loc_s': loc,
                     'residual_bg_s': residual, 'winner': winner,
                     **{f'loc_minus_{k}': loc - v for k, v in cand.items()},
                     **{f'cand_{k}': v for k, v in cand.items()}})
    tb = pd.DataFrame(rows)

    print("\n=== PART B — restart-frame target (time since last BG lick) ===")
    for g in C.GROUP_ORDER:
        s = tb[tb['group'] == g]
        print(f"{C.GROUP_LABELS[g]} (n={len(s)}): nearest-candidate counts")
        print("   ", s['winner'].value_counts().to_dict())
        for cand in ['min_BG', 'mean_BG', 'optimum_frame']:
            d = s[f'loc_minus_{cand}'].dropna()
            p = wilcoxon(d)[1] if len(d) >= 5 else np.nan
            print(f"    timed_loc - {cand:14s} = {d.mean():+.2f}s (p={p:.3f})")
    return tb


def plot(tp, tb):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    rng = np.random.default_rng(C.RANDOM_SEED)
    # Part A: timed mode vs overall mean vs optimum
    ax = axes[0]
    for i, g in enumerate(C.GROUP_ORDER):
        s = tp[tp['group'] == g]
        for col, dx, mk, lab in [('timed_loc_s', -0.18, 'o', 'timed mode'),
                                 ('overall_mean_s', 0.18, 'x', 'overall mean')]:
            v = s[col].dropna().values
            x = i + dx + (rng.random(len(v)) - 0.5) * 0.12
            ax.scatter(x, v, color=C.PALETTE[g], marker=mk, alpha=0.7, s=32,
                       label=lab if i == 0 else None)
        ax.hlines(C.OPTIMA[g], i - 0.35, i + 0.35, color='red', ls='--', lw=2)
    ax.set_xticks(range(2)); ax.set_xticklabels([C.GROUP_LABELS[g] for g in C.GROUP_ORDER])
    ax.set_ylabel('time waited (s, cue_off frame)'); ax.set_ylim(bottom=0)
    ax.set_title('Part A — timed mode vs mean vs optimum (red)')
    ax.legend(frameon=False, fontsize=8)
    # Part B: restart-frame timed loc vs candidates
    ax = axes[1]
    for i, g in enumerate(C.GROUP_ORDER):
        s = tb[tb['group'] == g]
        v = s['timed_loc_s'].values
        x = i + (rng.random(len(v)) - 0.5) * 0.2
        ax.scatter(x, v, color=C.PALETTE[g], alpha=0.7, s=32)
        ax.hlines(BG_MIN[g], i - 0.35, i + 0.35, color='green', ls=':', lw=2)
        ax.hlines(BG_MEAN[g], i - 0.35, i + 0.35, color='black', ls='--', lw=2)
        if len(s):
            ax.hlines(s['cand_optimum_frame'].mean(), i - 0.35, i + 0.35,
                      color='red', ls='-.', lw=1.5)
    ax.set_xticks(range(2)); ax.set_xticklabels([C.GROUP_LABELS[g] for g in C.GROUP_ORDER])
    ax.set_ylabel('time since last BG lick (s)')
    ax.set_title('Part B — restart-frame timed mode\n'
                 'green: = min-BG (4b)  black -- mean-BG (4a)  red -. optimum')
    fig.tight_layout()
    out = os.path.join(A.FIG_DIR, 'target_interval.png')
    fig.savefig(out, dpi=200); plt.close(fig)
    print(f"\n  saved {out}")


def main():
    df = A.load_anchor_trials()
    tp = part_a(df)
    tb = part_b(df)
    tp.to_csv(os.path.join(A.RESULTS_DIR, 'target_interval_partA.csv'), index=False)
    tb.to_csv(os.path.join(A.RESULTS_DIR, 'target_interval_partB.csv'), index=False)
    plot(tp, tb)


if __name__ == '__main__':
    main()
