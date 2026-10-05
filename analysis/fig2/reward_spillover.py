"""Is the reward->more-bad-trials asymmetry consummatory SPILLOVER or timing probes?

Observation: after a rewarded trial the next trial is far more likely to be "bad" (have a
background restart lick). Apparent tension with the anchor grid (after reward -> time from the
REWARD, even on bad trials, rather than from the more recent bg lick).

Resolution hypothesis: the post-reward background licks are CONSUMMATORY SPILLOVER (the mouse
keeps licking from the reward and it bleeds into the next background), not deliberate timing
probes. Prediction: after a reward, the first background lick lands ~immediately at cue_on
(continuous with consumption); after an omission, background licks are fresh and land LATER
(closer to the expected cue_off). If true, the post-reward bg licks are motor noise and the
real clock stays the reward -> no contradiction.

Tests (per mouse, then aggregate):
  A  P(next trial bad | rewarded) vs P(... | omission).
  B  On BAD trials, the first background lick time from cue_on (= first_lick), split by
     previous outcome. Spillover -> after-reward first bg lick is EARLIER and nearer 0.
  C  On BAD trials, the LAST bg lick time as a fraction of bg_length (do after-reward licks
     sit at the start, after-omission licks nearer the end / cue_off?).

Output: results/reward_spillover.csv + figure reward_spillover.png

Run:  python analysis/fig2/reward_spillover.py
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

SESSION_KEY = 'last_third'


def main():
    df = A.load_anchor_trials(merge_state=False)
    fl = pd.read_csv(C.TRIALS_PATH, usecols=['dir', 'session_trial_num', 'first_lick', 'last_lick'])
    fl['session_trial_num'] = fl['session_trial_num'].astype(int)
    df = df.merge(fl, on=['dir', 'session_trial_num'], how='left')

    late = C.SESSION_SETS[SESSION_KEY](df)
    late = late[~late['miss_trial'].astype(bool)].copy()
    late['bad'] = ~late['good_trial'].astype(bool)
    late['prev_outcome'] = np.where(late['previous_trial_reward'] > 0, 'rewarded', 'omission')

    # first bg lick phase within the background (0=cue_on, 1=cue_off). On a bad trial the
    # first lick is a restart lick during the background; first_lick / bg_length is its phase.
    late['first_bg_phase'] = (late['first_lick'] / late['bg_length']).clip(0, 1)
    bad = late[late['bad']].copy()

    rows = []
    for (group, mouse), g in late.groupby(['group', 'mouse']):
        gb = g[g['bad']]
        rows.append({
            'mouse': mouse, 'group': group,
            'p_bad_rew': g.loc[g['prev_outcome'] == 'rewarded', 'bad'].mean(),
            'p_bad_omi': g.loc[g['prev_outcome'] == 'omission', 'bad'].mean(),
            'firstbg_rew': gb.loc[gb['prev_outcome'] == 'rewarded', 'first_lick'].median(),
            'firstbg_omi': gb.loc[gb['prev_outcome'] == 'omission', 'first_lick'].median(),
            'phase_rew': gb.loc[gb['prev_outcome'] == 'rewarded', 'first_bg_phase'].median(),
            'phase_omi': gb.loc[gb['prev_outcome'] == 'omission', 'first_bg_phase'].median(),
        })
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(A.RESULTS_DIR, 'reward_spillover.csv'), index=False)

    def paired(col_a, col_b, label):
        for g in C.GROUP_ORDER:
            s = res[res['group'] == g][[col_a, col_b]].dropna()
            p = wilcoxon(s[col_a], s[col_b])[1] if len(s) >= 5 else np.nan
            print(f"    {C.GROUP_LABELS[g]}: {label} rew {s[col_a].mean():.3f} vs "
                  f"omi {s[col_b].mean():.3f} (paired p={p:.1e})")

    print("=== A — P(next trial bad) by previous outcome ===")
    paired('p_bad_rew', 'p_bad_omi', 'P(bad)')
    print("\n=== B — first background lick time from cue_on (s), bad trials ===")
    paired('firstbg_rew', 'firstbg_omi', 'first bg lick')
    print("\n=== C — first bg lick PHASE within background (0=cue_on,1=cue_off), bad trials ===")
    paired('phase_rew', 'phase_omi', 'first bg phase')

    # ---- figure ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    # A: P(bad) paired
    ax = axes[0]
    for g in C.GROUP_ORDER:
        s = res[res['group'] == g]
        for _, r in s.iterrows():
            ax.plot([0, 1], [r['p_bad_rew'], r['p_bad_omi']], color=C.PALETTE[g], alpha=0.4, lw=1)
        ax.scatter([0] * len(s), s['p_bad_rew'], color=C.PALETTE[g], s=20)
        ax.scatter([1] * len(s), s['p_bad_omi'], color=C.PALETTE[g], s=20)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['after\nreward', 'after\nomission'])
    ax.set_ylabel('P(next trial is bad)'); ax.set_title('A — reward -> more restart trials')

    # B: first bg lick distribution, rew vs omi (pooled for shape, both groups)
    ax = axes[1]
    for oc, col, ls in [('rewarded', '#2c7fb8', '-'), ('omission', '#d95f0e', '-')]:
        v = bad.loc[bad['prev_outcome'] == oc, 'first_lick']
        v = v[(v > 0) & (v < v.quantile(0.97))]
        ax.hist(v, bins=80, density=True, histtype='step', lw=2, color=col,
                label=f'after {oc} (med {v.median():.2f}s)')
    ax.set_xlabel('first background lick from cue_on (s)'); ax.set_xlim(0, 6)
    ax.set_ylabel('density'); ax.set_title('B — when does the first bg lick land?')
    ax.legend(fontsize=8)

    # C: first bg phase distribution
    ax = axes[2]
    for oc, col in [('rewarded', '#2c7fb8'), ('omission', '#d95f0e')]:
        v = bad.loc[bad['prev_outcome'] == oc, 'first_bg_phase'].dropna()
        ax.hist(v, bins=40, density=True, histtype='step', lw=2, color=col,
                label=f'after {oc} (med {v.median():.2f})')
    ax.set_xlabel('first bg lick phase (0=cue_on, 1=cue_off)')
    ax.set_ylabel('density'); ax.set_title('C — phase within background')
    ax.legend(fontsize=8)
    fig.suptitle('Reward -> next-trial background licks: spillover (early) vs probe (late)?',
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = os.path.join(A.FIG_DIR, 'reward_spillover.png')
    fig.savefig(out, dpi=200); plt.close(fig)
    print(f"\n  saved {out}")


if __name__ == '__main__':
    main()
