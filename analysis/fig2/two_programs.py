"""Item 2 — Two programs: a reactive (go-cue) component + a timed (reward-seeking) component.

Thesis: wait-from-cue_off is a mixture of (a) a REACTIVE program — respond to cue_off as a
go signal, near-zero latency — and (b) a TIMED program — wait a deliberate interval landing
near the reward-rate optimum. We test this on `time_waited` (the correct variable: the
reactive program is defined relative to cue_off), reusing the per-mouse Gaussian-mixture-on-
log-wait already implemented in task4_wait_distribution.decompose_mouse.

Per mouse we label mixture components:
  reactive : location < TAU_REACTIVE (0.5 s, the system-error / reaction-time floor)
  timed    : location within a factor TIMED_TOL (1.5) of the group optimum (log axis)
and corroborate with the cue_off response-hazard shape from Item 1 (a reactive program
implies a first-bin spike: cueoff_edge_ratio high).

Falsifier (committed): if wait-from-cue_off has no separable near-zero component (dip
unimodal AND BIC K=1) in a group's majority, the reactive program is unsupported.

Output: results/two_programs_per_mouse.csv + figure two_programs.png

Run:  python analysis/fig2/two_programs.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C
import anchors as A
from task4_wait_distribution import decompose_mouse

TAU_REACTIVE = 0.5        # s; component below this = reactive (go-cue) latency
TIMED_TOL = 1.5           # factor on the log axis for "near the optimum"
REACTIVE_WEIGHT_FLOOR = 0.02
MIN_TRIALS = 200
SESSION_KEY = 'last_third'


def label_components(res, optimum):
    """Add reactive/timed labels to a decompose_mouse result dict."""
    locs = np.array([float(x) for x in res['comp_locs_s'].split(';')])
    weights = np.array([float(x) for x in res['comp_weights'].split(';')])
    # comp_weights are ordered by ascending log-mean (same order as sorted locs)
    order = np.argsort(locs)
    locs, weights = locs[order], weights[order]

    reactive_mask = locs < TAU_REACTIVE
    timed_mask = np.abs(np.log(locs) - np.log(optimum)) < np.log(TIMED_TOL)

    reactive_frac = float(weights[reactive_mask].sum())
    timed_frac = float(weights[timed_mask].sum())
    timed_loc = float(locs[timed_mask][np.argmax(weights[timed_mask])]) if timed_mask.any() else np.nan
    return {
        'has_reactive': bool(reactive_frac > REACTIVE_WEIGHT_FLOOR),
        'reactive_frac': reactive_frac,
        'has_timed': bool(timed_mask.any()),
        'timed_frac': timed_frac,
        'timed_loc_s': timed_loc,
    }


def main():
    df = C.load_trials()
    sset = C.SESSION_SETS[SESSION_KEY](df)
    hits = C.TRIAL_FILTERS['all_trials'](sset)

    rows = []
    for (group, mouse), g in hits.groupby(['group', 'mouse']):
        wait = g['time_waited'].values
        if wait.size < MIN_TRIALS:
            continue
        res = decompose_mouse(wait, C.OPTIMA[group])
        res.pop('_lw'); res.pop('_gm')
        lab = label_components(res, C.OPTIMA[group])
        rows.append({'mouse': mouse, 'group': group, 'optimum_s': C.OPTIMA[group],
                     'best_k': res['best_k'], 'dip_p': res['dip_p'],
                     'multimodal': res['multimodal'],
                     'overall_mean_s': res['overall_mean_s'],
                     'reactive_loc_s': res['reactive_loc_s'], **lab})
    out = pd.DataFrame(rows)

    # corroborate with the cue_off hazard shape from Item 1
    aid_path = os.path.join(A.RESULTS_DIR, 'anchor_id_per_mouse.csv')
    if os.path.exists(aid_path):
        aid = pd.read_csv(aid_path)[['mouse', 'cueoff_edge_ratio', 'cueoff_reactive']]
        out = out.merge(aid, on='mouse', how='left')

    path = os.path.join(A.RESULTS_DIR, 'two_programs_per_mouse.csv')
    out.to_csv(path, index=False)
    print(f"Saved {path}\n")

    print("=== Two-programs summary ===")
    for g in C.GROUP_ORDER:
        s = out[out['group'] == g]
        no_sep = (~s['multimodal'] & (s['best_k'] == 1))
        print(f"{C.GROUP_LABELS[g]} (n={len(s)}): "
              f"has reactive comp {int(s['has_reactive'].sum())}/{len(s)}; "
              f"has timed-near-opt comp {int(s['has_timed'].sum())}/{len(s)}; "
              f"mean reactive frac {s['reactive_frac'].mean():.2f}; "
              f"K>=2 {(s['best_k'] >= 2).sum()}/{len(s)}")
        print(f"    FALSIFIER no-separable-reactive (unimodal & K=1): "
              f"{int(no_sep.sum())}/{len(s)} "
              f"-> reactive program {'UNSUPPORTED' if no_sep.mean() > 0.5 else 'SUPPORTED'}")
        if 'cueoff_reactive' in s:
            print(f"    cue_off hazard reactive-shaped (corroboration): "
                  f"{int(s['cueoff_reactive'].sum())}/{s['cueoff_reactive'].notna().sum()}")

    # figure: reactive fraction + reactive vs timed component locations
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    rng = np.random.default_rng(C.RANDOM_SEED)
    ax = axes[0]
    for i, g in enumerate(C.GROUP_ORDER):
        v = out.loc[out['group'] == g, 'reactive_frac'].values
        x = i + (rng.random(len(v)) - 0.5) * 0.25
        ax.scatter(x, v, color=C.PALETTE[g], alpha=0.7, s=35)
        ax.errorbar(i, np.mean(v), yerr=C.sem(v), fmt='o', color='k', ms=9, capsize=5,
                    markerfacecolor=C.PALETTE[g])
    ax.set_xticks(range(2)); ax.set_xticklabels([C.GROUP_LABELS[g] for g in C.GROUP_ORDER])
    ax.set_ylabel('reactive-component fraction'); ax.set_ylim(0, 1)
    ax.set_title('Reactive program weight (wait-from-cue_off)')

    ax = axes[1]
    for g in C.GROUP_ORDER:
        s = out[out['group'] == g]
        ax.scatter(s['reactive_loc_s'], s['timed_loc_s'], color=C.PALETTE[g],
                   alpha=0.7, s=35, label=C.GROUP_LABELS[g])
        ax.axhline(C.OPTIMA[g], color=C.PALETTE[g], ls='--', lw=1, alpha=0.6)
    ax.axvline(TAU_REACTIVE, color='gray', ls=':', lw=1)
    ax.set_xscale('log')
    ax.set_xlabel('reactive component loc (s, log)'); ax.set_ylabel('timed component loc (s)')
    ax.set_title('Reactive (<0.5s) vs timed (~optimum) components')
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fpath = os.path.join(A.FIG_DIR, 'two_programs.png')
    fig.savefig(fpath, dpi=200); plt.close(fig)
    print(f"\n  saved {fpath}")


if __name__ == '__main__':
    main()
