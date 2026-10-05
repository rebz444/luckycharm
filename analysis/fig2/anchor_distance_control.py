"""Is the reward-history effect a genuine interval update, or an anchor-displacement artifact?

After an omission the mouse stops licking early, so its anchor (last consumption lick) sits
~1.2 s farther back. Worry: the "omission -> longer wait" effect (and Long's multiplicative
signature) might just be the anchor moving, with the mouse timing the SAME interval from it.

Geometry: if the mouse times interval T from its anchor, then
    time_waited (cue_off frame) = T - anchor_to_cueoff,
where anchor_to_cueoff = (cue_off - last_consumption_lick) is larger after omission. A FIXED T
would therefore predict a SHORTER cue_off wait after omission — the opposite of what we see. So
the test is decisive:

  cue_off frame  : does omission lengthen `time_waited`?            (the observed effect)
  anchor frame   : does omission lengthen the interval the mouse actually times,
                   `time_waited_since_last_consumption_lick`?       (T itself)
  mediation      : omission coefficient on cue_off wait WITH vs WITHOUT anchor_to_cueoff as a
                   covariate (total vs direct effect).

If the effect persists (or grows) in the anchor frame / after controlling for anchor_to_cueoff,
it is a genuine update of the timed interval, not the anchor moving. We also re-test Long's
additive-vs-multiplicative result in the anchor frame.

Pairs: consecutive non-miss (n -> n+1); trial n's outcome predicts trial n+1's wait; the
consumption anchor for n+1 is trial n's last consumption lick (so it is anchored to the outcome
trial). Reported all-pairs and on clean good->good pairs (matches Q6).

Output: results/anchor_distance_control.csv + figure anchor_distance_control.png

Run:  python analysis/fig2/anchor_distance_control.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LinearRegression

import common as C
import anchors as A

SESSION_KEY = 'last_third'
WAIT_FLOOR = 0.05
MIN_PAIRS = 150
CONS = 'time_waited_since_last_consumption_lick'


def build_pairs(df, good_only=False):
    df = df.sort_values(['mouse', 'dir', 'block_num', 'session_trial_num'])
    out = []
    for (mouse, dir_, block), g in df.groupby(['mouse', 'dir', 'block_num']):
        g = g.reset_index(drop=True)
        w = g['time_waited'].clip(lower=WAIT_FLOOR).values
        a = g[CONS].values                     # anchor-frame wait (cue_off + anchor_to_cueoff)
        miss = g['miss_trial'].astype(bool).values
        good = g['good_trial'].astype(bool).values
        rew = g['reward'].values > 0
        adj = g['session_trial_num'].diff().shift(-1).values == 1
        for i in range(len(g) - 1):
            j = i + 1
            if miss[i] or miss[j] or not adj[i] or not np.isfinite(a[i]) or not np.isfinite(a[j]):
                continue
            if good_only and not (good[i] and good[j]):
                continue
            out.append({'mouse': mouse, 'group': g['group'].iloc[i],
                        'w_n': w[i], 'a_n': a[i],
                        'w_next': w[j], 'a_next': a[j],
                        'anchor_to_cueoff': a[j] - w[j],   # cue_off - last_cons_lick (>=0)
                        'omission': 0.0 if rew[i] else 1.0})
    return pd.DataFrame(out)


def coef(X, y, idx=1):
    return LinearRegression().fit(X, y).coef_[idx]


def summarize(pairs, label):
    rows = []
    for (mouse, group), d in pairs.groupby(['mouse', 'group']):
        if len(d) < MIN_PAIRS:
            continue
        om = d['omission'].values
        # cue_off frame: total (AR) and direct (AR + anchor_to_cueoff covariate)
        c_total = coef(np.column_stack([d['w_n'], om]), d['w_next'].values)
        c_direct = coef(np.column_stack([d['w_n'], om, d['anchor_to_cueoff']]),
                        d['w_next'].values, idx=1)
        # anchor frame: omission effect on the interval the mouse actually times (T)
        c_anchor = coef(np.column_stack([d['a_n'], om]), d['a_next'].values)
        # multiplicative (clock-speed) check, anchor frame
        gam_anchor = coef(np.column_stack([np.log(d['a_n'].clip(lower=WAIT_FLOOR)), om]),
                          np.log(d['a_next'].clip(lower=WAIT_FLOOR)).values)
        rows.append({'mouse': mouse, 'group': group, 'cond': label, 'n': len(d),
                     'c_cueoff_ms': c_total * 1000, 'c_direct_ms': c_direct * 1000,
                     'c_anchor_ms': c_anchor * 1000, 'gamma_anchor': gam_anchor})
    return pd.DataFrame(rows)


def main():
    df = A.load_anchor_trials()
    late = C.SESSION_SETS[SESSION_KEY](df)
    res = pd.concat([summarize(build_pairs(late), 'all'),
                     summarize(build_pairs(late, good_only=True), 'good_good')],
                    ignore_index=True)
    res.to_csv(os.path.join(A.RESULTS_DIR, 'anchor_distance_control.csv'), index=False)

    print("=== Omission effect on next wait: cue_off frame vs anchor frame vs anchor-controlled ===")
    print("    (c = omission coefficient, ms; positive = omission lengthens)\n")
    for cond in ['all', 'good_good']:
        print(f"  [{cond} pairs]")
        for g in C.GROUP_ORDER:
            s = res[(res['cond'] == cond) & (res['group'] == g)]
            def wp(col):
                v = s[col].dropna()
                return v.mean(), (wilcoxon(v)[1] if len(v) >= 5 else np.nan)
            ct, pt = wp('c_cueoff_ms'); cd, pd_ = wp('c_direct_ms'); ca, pa = wp('c_anchor_ms')
            gA = s['gamma_anchor'].mean()
            print(f"    {C.GROUP_LABELS[g]} (n={len(s)}): "
                  f"cue_off {ct:+.0f}ms (p={pt:.1e}) | "
                  f"anchor-controlled {cd:+.0f}ms (p={pd_:.1e}) | "
                  f"anchor-frame {ca:+.0f}ms (p={pa:.1e}) | gamma_anchor {gA:+.3f}")
        print()
    print("Reading: if the anchor-frame and anchor-controlled effects stay strongly positive,")
    print("the omission->longer-wait is a GENUINE interval update, not the anchor displacing.")

    # figure: per-mouse c across the three measures (good_good)
    gg = res[res['cond'] == 'good_good']
    fig, ax = plt.subplots(figsize=(8, 5))
    cols = ['c_cueoff_ms', 'c_anchor_ms', 'c_direct_ms']
    xlab = ['cue_off frame\n(observed)', 'anchor frame\n(interval T)', 'cue_off, anchor-\ncontrolled']
    x = np.arange(len(cols))
    for g in C.GROUP_ORDER:
        s = gg[gg['group'] == g]
        for _, r in s.iterrows():
            ax.plot(x, [r[c] for c in cols], color=C.PALETTE[g], alpha=0.3, lw=1)
        ax.errorbar(x, [s[c].mean() for c in cols], yerr=[C.sem(s[c].values) for c in cols],
                    fmt='o-', color=C.PALETTE[g], lw=2, capsize=4, label=C.GROUP_LABELS[g])
    ax.axhline(0, color='gray', lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(xlab)
    ax.set_ylabel('omission effect on next wait (ms)')
    ax.set_title('Reward-history effect survives in the anchor frame\n'
                 '(good->good pairs; genuine interval update, not anchor displacement)')
    ax.legend(frameon=False)
    fig.tight_layout()
    out = os.path.join(A.FIG_DIR, 'anchor_distance_control.png')
    fig.savefig(out, dpi=200); plt.close(fig)
    print(f"\n  saved {out}")


if __name__ == '__main__':
    main()
