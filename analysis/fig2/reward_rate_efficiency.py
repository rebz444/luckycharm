"""Are the mice rate-EFFICIENT (near the flat maximum), even though they undershoot the wait?

They do NOT maximize reward rate (they undershoot the rate-optimal wait — the undershoot
finding). But rate(t_w) = p(t_w)*R / (t_bg + t_w + t_c) is flat near its peak, so undershooting
the optimal WAIT can cost little RATE. We quantify, per mouse:

  - rate at the per-mouse mean wait, as a fraction of the maximal rate (operating-point efficiency);
  - the REALIZED rate of the actual wait distribution,
        realized = mean_i p(w_i) * R / (t_bg + mean_i w_i + t_c),
    as a fraction of max (this debits the reactive trials, where p(w)~0);
  - the same EXCLUDING reactive trials (w >= 0.5 s) — the deliberate program's efficiency;
  - the 95%-of-max tolerance band of waits, and whether the empirical wait lands in it.

Idealized rate function (brief's t_bg = drawn mean) is the benchmark; we also report the
optimum/efficiency under the EXPERIENCED background (mean bg_length, incl. restarts), which
shifts the optimum UP (so the nominal undershoot grows) but leaves the peak flat.

Output: results/reward_rate_efficiency.csv + figure reward_rate_efficiency.png

Run:  python analysis/fig2/reward_rate_efficiency.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C
import anchors as A

R = 5.0                  # reward volume (brief §1)
TC = 3.0                 # consumption period (s)
REACT = 0.5              # s; below this = reactive trial


def rate(t_w, t_bg):
    return C.reward_prob(t_w) * R / (t_bg + t_w + TC)


def tolerance_band(t_bg, frac=0.95):
    grid = np.linspace(0.01, 30, 30000)
    r = rate(grid, t_bg)
    rmax = r.max()
    inside = grid[r >= frac * rmax]
    return inside.min(), inside.max(), rmax, grid[np.argmax(r)]


def main():
    df = A.load_anchor_trials(merge_state=False)
    late = C.SESSION_SETS['last_third'](df)
    late = late[~late['miss_trial'].astype(bool)]

    rows = []
    for (mouse, group), d in late.groupby(['mouse', 'group']):
        w = d['time_waited'].values
        t_bg = C.BG_MEAN_S[group]
        t_bg_exp = d['bg_length'].mean()         # experienced bg (incl. restarts)
        opt, rmax = C.optimal_wait(t_bg)
        opt_e, rmax_e = C.optimal_wait(t_bg_exp)
        mean_w = w.mean()
        # realized rate of the actual policy (debits reactive trials via mean p)
        realized = np.mean(C.reward_prob(w)) * R / (t_bg + mean_w + TC)
        delib = w[w >= REACT]
        realized_delib = (np.mean(C.reward_prob(delib)) * R /
                          (t_bg + delib.mean() + TC)) if len(delib) > 50 else np.nan
        rows.append({
            'mouse': mouse, 'group': group, 'mean_wait': mean_w, 'optimum': opt,
            'eff_at_meanwait': rate(mean_w, t_bg) / rmax,
            'eff_realized': realized / rmax,
            'eff_realized_delib': realized_delib / rmax,
            'eff_realized_exp_bg': (np.mean(C.reward_prob(w)) * R /
                                    (t_bg_exp + mean_w + TC)) / rmax_e,
            'reactive_frac': np.mean(w < REACT),
        })
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(A.RESULTS_DIR, 'reward_rate_efficiency.csv'), index=False)

    print("=== Reward-rate efficiency (fraction of the MAXIMAL rate) ===\n")
    for g in C.GROUP_ORDER:
        s = res[res['group'] == g]
        lo, hi, rmax, opt = tolerance_band(C.BG_MEAN_S[g])
        print(f"{C.GROUP_LABELS[g]} (n={len(s)})  optimum {opt:.2f}s, "
              f"95%-of-max band = [{lo:.2f}, {hi:.2f}] s")
        print(f"  mean wait {s['mean_wait'].mean():.2f}s "
              f"({'IN' if lo <= s['mean_wait'].mean() <= hi else 'OUTSIDE'} the 95% band)")
        print(f"  efficiency at mean wait      : {100*s['eff_at_meanwait'].mean():.1f}% of max")
        print(f"  realized efficiency (policy) : {100*s['eff_realized'].mean():.1f}% of max")
        print(f"  realized, deliberate trials  : {100*s['eff_realized_delib'].mean():.1f}% of max")
        print(f"  realized, experienced-bg opt : {100*s['eff_realized_exp_bg'].mean():.1f}% of max")
        print()

    # figure: rate curve + optimum + 95% band + per-mouse operating points
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    grid = np.linspace(0.01, 15, 2000)
    for ax, g in zip(axes, C.GROUP_ORDER):
        t_bg = C.BG_MEAN_S[g]
        r = rate(grid, t_bg)
        lo, hi, rmax, opt = tolerance_band(t_bg)
        ax.plot(grid, r / rmax, color=C.PALETTE[g], lw=2)
        ax.axvspan(lo, hi, color='green', alpha=0.12, label='95%-of-max band')
        ax.axvline(opt, color='red', ls='--', lw=1.5, label=f'optimum {opt:.2f}s')
        s = res[res['group'] == g]
        ax.scatter(s['mean_wait'], [rate(x, t_bg) / rmax for x in s['mean_wait']],
                   color='k', s=30, zorder=5, label='per-mouse operating point')
        ax.axhline(0.95, color='gray', ls=':', lw=1)
        ax.set_xlabel('mean wait (s)'); ax.set_ylabel('reward rate (fraction of max)')
        ax.set_ylim(0, 1.02)
        ax.set_title(f'{C.GROUP_LABELS[g]} — flat maximum: undershoot costs little rate')
        ax.legend(fontsize=8, loc='lower center')
    fig.suptitle('Mice undershoot the optimal WAIT but operate near the maximal RATE '
                 '(the rate function is flat near its peak)', fontsize=11)
    fig.tight_layout()
    out = os.path.join(A.FIG_DIR, 'reward_rate_efficiency.png')
    fig.savefig(out, dpi=200); plt.close(fig)
    print(f"  saved {out}")


if __name__ == '__main__':
    main()
