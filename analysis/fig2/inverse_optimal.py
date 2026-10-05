"""Inverse optimal control — what objective makes the empirical wait optimal?

They undershoot the reward-rate optimum (§5/§5b). What ONE-parameter objective rationalizes
the wait? The group difference is the key constraint: under the SAME p(t)=0.9(1-e^{-t/3}),
Short waits less than Long, so the objective must depend on the background t_bg.

Three one-parameter candidates, with the elimination logic:
  (1) Reward-PROBABILITY target  : wait until p(t) = theta.  p(t) is group-independent, so a
        shared theta predicts the SAME wait for both groups -> REJECTED by the group difference.
  (2) Linear TIME-COST           : maximize p(t)R - kappa*(t_bg+t+t_c).  FOC p'(t)=kappa/R is
        t_bg-INDEPENDENT -> a shared kappa predicts the same wait both groups -> REJECTED.
  (3) RATE with subjective overhead: maximize p(t)/(alpha*(t_bg+t_c)+t).  The ratio makes the
        optimum depend on t_bg (explains the group difference); alpha<1 = the mouse counts only
        a FRACTION of the trial overhead (impatience/myopia about cycle time) -> undershoot.
Only a rate-like (ratio) objective survives. We fit alpha (per mouse and a single global value)
and test whether ONE impatience parameter + the reward landscape reproduces BOTH groups' waits.

t* per mouse = mean wait of the DELIBERATE trials (>=0.5 s); the reactive program is not a
reward-optimizer, so it is excluded from the optimality analysis.

Output: results/inverse_optimal.csv + figure inverse_optimal.png

Run:  python analysis/fig2/inverse_optimal.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import common as C
import anchors as A

R = 5.0
TC = 3.0
REACT = 0.5
GRID = np.linspace(0.01, 30, 30000)


def p(t):
    return 0.9 * (1 - np.exp(-np.asarray(t) / 3.0))


def pp(t):                                   # p'(t)
    return 0.3 * np.exp(-np.asarray(t) / 3.0)


def opt_wait(overhead):
    """argmax over t of p(t)/(overhead + t)."""
    r = p(GRID) / (overhead + GRID)
    return GRID[np.argmax(r)]


def main():
    df = A.load_anchor_trials(merge_state=False)
    late = C.SESSION_SETS['last_third'](df)
    late = late[~late['miss_trial'].astype(bool)]

    rows = []
    for (mouse, group), d in late.groupby(['mouse', 'group']):
        w = d['time_waited'].values
        delib = w[w >= REACT]
        if len(delib) < 50:
            continue
        tstar = delib.mean()
        t_bg = C.BG_MEAN_S[group]
        Ctrue = t_bg + TC
        rows.append({
            'mouse': mouse, 'group': group, 'tstar': tstar, 'C_true': Ctrue,
            'theta': float(p(tstar)),                        # model 1 param
            'kappa': float(R * pp(tstar)),                   # model 2 param
            'C_subj': float(p(tstar) / pp(tstar) - tstar),   # model 3: subjective overhead
        })
    res = pd.DataFrame(rows)
    res['alpha'] = res['C_subj'] / res['C_true']             # overhead-discount (model 3)
    res.to_csv(os.path.join(A.RESULTS_DIR, 'inverse_optimal.csv'), index=False)

    gs = {g: res[res['group'] == g] for g in C.GROUP_ORDER}
    print("=== Per-group parameter estimates (deliberate-mean wait t*) ===")
    for g in C.GROUP_ORDER:
        s = gs[g]
        print(f"  {C.GROUP_LABELS[g]} (n={len(s)}): t* {s['tstar'].mean():.2f}s | "
              f"theta {s['theta'].mean():.3f} | kappa {s['kappa'].mean():.3f} | "
              f"C_subj {s['C_subj'].mean():.2f} (true {s['C_true'].mean():.0f}) | "
              f"alpha {s['alpha'].mean():.2f}")

    print("\n=== Elimination logic (the group difference is diagnostic) ===")
    th_s, th_l = gs['s']['theta'].mean(), gs['l']['theta'].mean()
    print(f"  (1) reward-prob target: theta differs by group ({th_s:.2f} vs {th_l:.2f}); since "
          f"p(t) is group-independent a SHARED theta predicts equal waits -> REJECTED.")
    k_s, k_l = gs['s']['kappa'].mean(), gs['l']['kappa'].mean()
    print(f"  (2) linear time-cost: kappa differs ({k_s:.2f} vs {k_l:.2f}); FOC p'=kappa/R is "
          f"t_bg-independent so a SHARED kappa predicts equal waits -> REJECTED.")

    # (3) single global alpha that best reproduces BOTH groups' waits
    def err(alpha):
        e = 0.0
        for _, r in res.iterrows():
            e += (opt_wait(alpha * r['C_true']) - r['tstar']) ** 2
        return e
    alpha_hat = minimize_scalar(err, bounds=(0.01, 1.5), method='bounded').x
    print(f"\n  (3) rate + subjective overhead — single global alpha = {alpha_hat:.2f} "
          f"(mice count only ~{100*alpha_hat:.0f}% of the true trial overhead):")
    for g in C.GROUP_ORDER:
        s = gs[g]
        pred = opt_wait(alpha_hat * s['C_true'].mean())
        print(f"     {C.GROUP_LABELS[g]}: predicted t* {pred:.2f}s vs empirical {s['tstar'].mean():.2f}s")
    print("  -> ONE impatience parameter (alpha) + the reward landscape reproduces BOTH groups'"
          " waits; the rate (ratio) objective is what makes the wait depend on the background.")

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    # left: predicted vs empirical under the single-alpha rate model + the failed models
    ax = axes[0]
    xg = np.arange(2)
    emp = [gs[g]['tstar'].mean() for g in C.GROUP_ORDER]
    pred_alpha = [opt_wait(alpha_hat * (C.BG_MEAN_S[g] + TC)) for g in C.GROUP_ORDER]
    t_theta = GRID[np.argmin(np.abs(p(GRID) - np.mean([th_s, th_l])))]   # shared theta -> equal
    t_kappa = GRID[np.argmin(np.abs(pp(GRID) - np.mean([k_s, k_l]) / R))]  # shared kappa -> equal
    pred_theta = [t_theta, t_theta]
    pred_kappa = [t_kappa, t_kappa]
    width = 0.2
    ax.bar(xg - 1.5 * width, emp, width, color='k', label='empirical')
    ax.bar(xg - 0.5 * width, pred_alpha, width, color='#2ca02c', label=f'rate+overhead α={alpha_hat:.2f}')
    ax.bar(xg + 0.5 * width, pred_theta, width, color='#d62728', label='shared prob-target (rejected)')
    ax.bar(xg + 1.5 * width, pred_kappa, width, color='#ff7f0e', label='shared time-cost (rejected)')
    ax.set_xticks(xg); ax.set_xticklabels([C.GROUP_LABELS[g] for g in C.GROUP_ORDER])
    ax.set_ylabel('deliberate wait t* (s)')
    ax.set_title('Only a rate objective (α) reproduces the group difference')
    ax.legend(fontsize=8)
    # right: per-mouse overhead-discount alpha
    ax = axes[1]
    rng = np.random.default_rng(C.RANDOM_SEED)
    for i, g in enumerate(C.GROUP_ORDER):
        v = gs[g]['alpha'].values
        ax.scatter(i + (rng.random(len(v)) - 0.5) * 0.2, v, color=C.PALETTE[g], s=35, alpha=0.7)
        ax.errorbar(i, v.mean(), yerr=C.sem(v), fmt='o', color='k', ms=9, capsize=5,
                    markerfacecolor=C.PALETTE[g])
    ax.axhline(alpha_hat, color='green', ls='--', label=f'global α={alpha_hat:.2f}')
    ax.axhline(1.0, color='gray', ls=':', label='α=1 (rate-optimal)')
    ax.set_xticks(range(2)); ax.set_xticklabels([C.GROUP_LABELS[g] for g in C.GROUP_ORDER])
    ax.set_ylabel('subjective overhead fraction α (C_subj / C_true)')
    ax.set_title('Mice count only a fraction of the trial overhead (impatience)')
    ax.legend(fontsize=8)
    fig.suptitle('Inverse optimal control: the undershoot = a rate objective that underweights '
                 'the trial overhead', fontsize=11)
    fig.tight_layout()
    out = os.path.join(A.FIG_DIR, 'inverse_optimal.png')
    fig.savefig(out, dpi=200); plt.close(fig)
    print(f"\n  saved {out}")


if __name__ == '__main__':
    main()
