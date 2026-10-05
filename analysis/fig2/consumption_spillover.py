"""Is the post-reward background lick part of the SAME bout as reward consumption?

The task-design worry: if the 3 s consumption period is too short, the mouse is still in one
continuous lick bout when the next trial's background starts, so the "background lick" is just
the tail of consumption. We test this directly from raw events:

  G  GAP = first background lick (trial n) - last consumption lick (trial n-1), for trials
     where n-1 was REWARDED and adjacent. If GAP < a within-bout ILI (~0.25-0.5 s) it is one
     uninterrupted bout (the worry is real for that trial).
  E  Was the mouse still licking at the END of the 3 s consumption window? last consumption
     lick time minus consumption start (n-1); fraction with the last lick in the final 200 ms.
  D  in_consumption window duration (sanity: is it ~3 s?).

Reports the fraction of rewarded trials whose licking is continuous into the next background,
overall and per mouse, with the gap distribution. Reuses the build_state_anchors event-reading
pattern.

Output: results/consumption_spillover.csv + figure consumption_spillover.png

Run:  python analysis/fig2/consumption_spillover.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C
import anchors as A

SESSION_KEY = 'last_third'
WITHIN_BOUT = [0.25, 0.5]      # s; gap below this = same bout
EVENT_COLS = ['session_time', 'state', 'value', 'key', 'session_trial_num', 'block_num']


def _events_path(d):
    return os.path.join(C.DATA_FOLDER, d, f'events_processed_{d}.csv')


def session_landmarks(ev):
    licks = ev[(ev['key'] == 'lick') & (ev['value'] == 1)]
    last_cons = (licks[licks['state'] == 'in_consumption']
                 .groupby('session_trial_num')['session_time'].max())
    first_bg = (licks[licks['state'] == 'in_background']
                .groupby('session_trial_num')['session_time'].min())
    cons_start = (ev[(ev['key'] == 'consumption') & (ev['value'] == 1)]
                  .groupby('session_trial_num')['session_time'].min())
    cons_end = (ev[ev['state'] == 'in_consumption']
                .groupby('session_trial_num')['session_time'].max())
    block = ev.groupby('session_trial_num')['block_num'].first()
    out = pd.DataFrame({'last_cons': last_cons, 'first_bg': first_bg,
                        'cons_start': cons_start, 'cons_end': cons_end, 'block': block})
    out.index.name = 'session_trial_num'
    return out.reset_index()


def main():
    info = pd.read_csv(C.TRIALS_PATH, usecols=[
        'dir', 'session_trial_num', 'mouse', 'group', 'session', 'reward',
        'previous_trial_reward', 'good_trial', 'miss_trial'])
    info['session_trial_num'] = info['session_trial_num'].astype(int)
    info = C.SESSION_SETS[SESSION_KEY](info)

    rows = []
    dirs = info['dir'].unique()
    for i, d in enumerate(dirs):
        path = _events_path(d)
        if not os.path.exists(path):
            continue
        lm = session_landmarks(pd.read_csv(path, usecols=EVENT_COLS))
        lm['dir'] = d
        rows.append(lm)
        if (i + 1) % 150 == 0:
            print(f"  {i + 1}/{len(dirs)} sessions")
    lm = pd.concat(rows, ignore_index=True)

    t = info.merge(lm, on=['dir', 'session_trial_num'], how='left')
    t = t.sort_values(['dir', 'block', 'session_trial_num'])
    g = t.groupby(['dir', 'block'], sort=False)
    t['prev_last_cons'] = g['last_cons'].shift(1)
    t['prev_tnum'] = g['session_trial_num'].shift(1)
    t['adjacent'] = (t['session_trial_num'] - t['prev_tnum']) == 1

    # consumption licking duration (rewarded trials): last cons lick after consumption start
    t['cons_lick_dur'] = t['last_cons'] - t['cons_start']
    t['cons_window'] = t['cons_end'] - t['cons_start']

    # spillover gap: this trial has a bg lick, prev trial rewarded & adjacent
    spill = t[(t['previous_trial_reward'] > 0) & t['adjacent'] &
              t['first_bg'].notna() & t['prev_last_cons'].notna()].copy()
    spill['gap'] = spill['first_bg'] - spill['prev_last_cons']
    spill = spill[spill['gap'] >= 0]

    print(f"\n=== Consumption window (sanity) ===")
    print(f"  in_consumption window duration: median {t['cons_window'].median():.2f}s "
          f"(should be ~3 s)")
    print(f"\n=== G — gap: last consumption lick (n-1, rewarded) -> first bg lick (n) ===")
    rep = []
    for grp in C.GROUP_ORDER:
        s = spill[spill['group'] == grp]
        line = {'group': grp, 'median_gap': s['gap'].median()}
        print(f"  {C.GROUP_LABELS[grp]}: median gap {s['gap'].median():.3f}s; "
              f"fraction same-bout: " +
              ", ".join(f"<{thr}s {100*(s['gap'] < thr).mean():.0f}%" for thr in WITHIN_BOUT))
        for thr in WITHIN_BOUT:
            line[f'frac_under_{thr}'] = (s['gap'] < thr).mean()
        rep.append(line)

    # as a fraction of ALL rewarded trials (how often does continuous spillover happen)
    print(f"\n=== Spillover prevalence (of all rewarded trials) ===")
    for grp in C.GROUP_ORDER:
        rew = t[(t['previous_trial_reward'] > 0) & (t['group'] == grp) &
                ~t['miss_trial'].astype(bool)]
        s = spill[spill['group'] == grp]
        for thr in WITHIN_BOUT:
            cont = (s['gap'] < thr).sum()
            print(f"  {C.GROUP_LABELS[grp]}: {100*cont/len(rew):.1f}% of post-reward trials "
                  f"are a continuous bout into the next background (gap<{thr}s)")

    print(f"\n=== E — still licking at the end of the 3 s window? (rewarded trials) ===")
    for grp in C.GROUP_ORDER:
        rew = t[(t['reward'] > 0) & (t['group'] == grp)]
        near_end = (rew['cons_window'] - rew['cons_lick_dur'] < 0.2).mean()
        print(f"  {C.GROUP_LABELS[grp]}: last consumption lick within 200 ms of window end "
              f"in {100*near_end:.0f}% of rewarded trials "
              f"(median lick duration {rew['cons_lick_dur'].median():.2f}s of "
              f"{rew['cons_window'].median():.2f}s window)")

    # per-mouse table
    pm = (spill.groupby(['group', 'mouse'])
          .apply(lambda s: pd.Series({
              'median_gap': s['gap'].median(),
              **{f'frac_under_{thr}': (s['gap'] < thr).mean() for thr in WITHIN_BOUT}}))
          .reset_index())
    pm.to_csv(os.path.join(A.RESULTS_DIR, 'consumption_spillover.csv'), index=False)

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    for grp in C.GROUP_ORDER:
        s = spill[spill['group'] == grp]['gap']
        s = s[s < 3]
        ax.hist(s, bins=120, density=True, histtype='step', lw=2, color=C.PALETTE[grp],
                label=f'{C.GROUP_LABELS[grp]} (med {s.median():.2f}s)')
    for thr in WITHIN_BOUT:
        ax.axvline(thr, color='gray', ls=':', lw=1)
    ax.set_xlim(0, 3); ax.set_xlabel('gap: last consumption lick -> first bg lick (s)')
    ax.set_ylabel('density'); ax.set_title('G — is the spillover lick the same bout?')
    ax.legend(fontsize=8)

    ax = axes[1]
    x = np.arange(len(C.GROUP_ORDER)); w = 0.35
    for k, thr in enumerate(WITHIN_BOUT):
        ax.bar(x + (k - 0.5) * w, [pm[pm['group'] == grp][f'frac_under_{thr}'].mean()
                                   for grp in C.GROUP_ORDER], w, label=f'gap<{thr}s')
    ax.set_xticks(x); ax.set_xticklabels([C.GROUP_LABELS[g] for g in C.GROUP_ORDER])
    ax.set_ylabel('frac of post-reward bg licks that are same-bout')
    ax.set_title('Per-mouse same-bout fraction'); ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(A.FIG_DIR, 'consumption_spillover.png')
    fig.savefig(out, dpi=200); plt.close(fig)
    print(f"\n  saved {out}")


if __name__ == '__main__':
    main()
