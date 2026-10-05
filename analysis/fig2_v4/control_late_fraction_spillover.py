"""Control for 2.2's outcome modulation of the LATE FRACTION.

The claim (NOTES.md / behavior_summary_v2 §2.2): among background bout onsets,
the fraction landing at phase > 0.6 is reward-modulated in Long
(22.3% after reward -> 48.4% after omission) and flat in Short (26.7% -> 28.8%).

The worry (§2.6): after a reward, 32-49% of "background" licks are the SAME
continuous bout as the previous trial's consumption -- the fixed 3 s window
truncates it -- and those land at phase ~0.045. That spillover mass sits in the
DENOMINATOR of the late fraction. So a post-reward late fraction can be pushed
down mechanically, with no change whatsoever in the anticipation program.

This script recomputes the same per-mouse statistic on progressively
spillover-free onset sets:

    all           every bout onset  (the published number, replication check)
    nonspill      phase >= 0.2      (the EARLY cut already used by 2.2's slope test)
    rank2plus     rank >= 2         (drops the whole first-onset population)
    both          phase >= 0.2 AND rank >= 2

Conventions copied verbatim from plot_arg2_ABCE.py: last-1/3 sessions, misses
excluded, bg_repeats cap {s:7, l:15}, BOUT_GAP = 0.25 s, per-mouse statistic
then a paired test across mice.

Run:  conda activate LUCKYCHARM && python analysis/fig2_v4/control_late_fraction_spillover.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'fig2_v3'))
import common_v3 as V   # noqa: E402

RES = os.path.join(V.RESULTS_V3, '..', 'fig2_v4')
os.makedirs(RES, exist_ok=True)

BOUT_GAP = 0.25
BG_REPEAT_CAP = {'s': 7, 'l': 15}
EARLY, LATE = 0.2, 0.6
GNAME = V.GROUP_LABELS

TRIAL_COLS = ['dir', 'mouse', 'group', 'session', 'session_trial_num', 'bg_drawn', 'bg_repeats',
              'good_trial', 'miss_trial', 'first_lick', 'previous_trial_reward']
BOUTS_CACHE = os.path.join(V.RESULTS_V3, 'test1_bg_bouts.csv')


def load():
    """Identical to plot_arg2_ABCE.load()."""
    tr = pd.read_csv(V.TRIALS_PATH, usecols=TRIAL_COLS)
    tr['session_trial_num'] = tr['session_trial_num'].astype(int)
    tr = V.SESSION_SETS['last_third'](tr)
    tr = tr[~tr['miss_trial'].astype(bool)]
    tr = tr[tr['bg_repeats'] <= tr['group'].map(BG_REPEAT_CAP)]

    licks = pd.read_csv(BOUTS_CACHE)
    licks['session_trial_num'] = licks['session_trial_num'].astype(int)
    licks['is_onset'] = (licks['lick_idx'] == 0) | (licks['isi'] > BOUT_GAP)
    on = licks[licks['is_onset']].merge(tr, on=['dir', 'session_trial_num'], how='inner')
    on['phase'] = (on['isi'] / on['bg_drawn']).clip(0, 1)
    on['prev_rew'] = np.where(on['previous_trial_reward'] > 0, 'rewarded', 'omission')
    on = on.sort_values(['dir', 'session_trial_num', 'trial_time'])
    on['rank'] = on.groupby(['dir', 'session_trial_num']).cumcount() + 1
    return tr, on


# Spillover cut, two ways. `nonspill` is the phase cut 2.2's slope test already
# uses; it is defensible but it is a cut on the SAME axis the statistic scores,
# so it is worth a non-circular partner. `nonspill_t` cuts on absolute trial time
# instead: the previous trial's consumption window closes exactly at cue_on
# (3.000 s, hard-coded), so a bout onset within SPILL_T of cue_on is the tail of
# that bout. It removes the same population without touching the phase axis.
SPILL_T = 0.5

SUBSETS = {
    'all':        lambda d: d,
    'nonspill':   lambda d: d[d['phase'] >= EARLY],
    'nonspill_t': lambda d: d[d['trial_time'] >= SPILL_T],
    'rank2plus':  lambda d: d[d['rank'] >= 2],
    'both':       lambda d: d[(d['phase'] >= EARLY) & (d['rank'] >= 2)],
}


def late_fraction_table(on, min_onsets=20):
    """Per-mouse late fraction by (subset, group, previous outcome) + paired test."""
    rows, per_mouse = [], []
    for sub_name, sub_fn in SUBSETS.items():
        d_sub = sub_fn(on)
        for g in ['s', 'l']:
            d = d_sub[d_sub['group'] == g]
            wide = {}
            for oc in ['rewarded', 'omission']:
                dd = d[d['prev_rew'] == oc]
                cnt = dd.groupby('mouse')['phase'].size()
                frac = dd.groupby('mouse')['phase'].apply(lambda x: (x > LATE).mean())
                wide[oc] = frac[cnt >= min_onsets]
            paired = pd.concat(wide, axis=1).dropna()
            if paired.empty:
                continue
            diff = paired['omission'] - paired['rewarded']
            p = stats.wilcoxon(diff)[1] if len(diff) >= 5 else np.nan
            rows.append(dict(
                subset=sub_name, group=g, n_mice=len(paired),
                n_onsets=len(d),
                late_rew=float(paired['rewarded'].median()),
                late_omi=float(paired['omission'].median()),
                delta=float(diff.median()),
                n_pos=int((diff > 0).sum()), p_wilcoxon=p))
            for m, r in paired.iterrows():
                per_mouse.append(dict(subset=sub_name, group=g, mouse=m,
                                      late_rew=r['rewarded'], late_omi=r['omission'],
                                      delta=r['omission'] - r['rewarded']))
    return pd.DataFrame(rows), pd.DataFrame(per_mouse)


def spillover_ladder(on, min_onsets=20):
    """The decisive analysis: rank-1 onsets only, cutting spillover ever harder.

    The whole modulation lives at rank 1 (see rank_profile), and at rank 1 the
    post-reward onsets are 75.5% spillover in Long. Cutting on absolute trial
    time from cue_on -- where the previous consumption window closed -- and
    tightening the cut traces how much of the effect is that carry-over.
    A genuine anticipation effect should plateau; an artifact should decay."""
    cuts = [('rank1_all', lambda d: d),
            ('t>=0.5s', lambda d: d[d['trial_time'] >= 0.5]),
            ('t>=1.0s', lambda d: d[d['trial_time'] >= 1.0]),
            ('t>=2.0s', lambda d: d[d['trial_time'] >= 2.0]),
            ('phase>=0.2', lambda d: d[d['phase'] >= EARLY])]
    rows = []
    r1 = on[on['rank'] == 1]
    for cut_name, cut_fn in cuts:
        for g in ['s', 'l']:
            d = cut_fn(r1[r1['group'] == g])
            wide = {}
            for oc in ['rewarded', 'omission']:
                dd = d[d['prev_rew'] == oc]
                cnt = dd.groupby('mouse').size()
                wide[oc] = (dd.groupby('mouse')['phase']
                              .apply(lambda x: (x > LATE).mean())[cnt >= min_onsets])
            paired = pd.concat(wide, axis=1).dropna()
            if len(paired) < 5:
                continue
            diff = paired['omission'] - paired['rewarded']
            rows.append(dict(cut=cut_name, group=g, n_mice=len(paired), n_onsets=len(d),
                             late_rew=float(paired['rewarded'].median()),
                             late_omi=float(paired['omission'].median()),
                             delta=float(diff.median()), n_pos=int((diff > 0).sum()),
                             p_wilcoxon=stats.wilcoxon(diff)[1]))
    return pd.DataFrame(rows)


def rank_profile(on, max_rank=8):
    """Late and spillover fraction by restart rank x outcome -- shows WHERE the
    published effect lives (rank 1) and that rank >= 2 carries none of it."""
    out = []
    for g in ['s', 'l']:
        d = on[(on['group'] == g) & (on['rank'] <= max_rank)]
        t = (d.groupby(['rank', 'prev_rew'])['phase']
               .agg(late=lambda x: (x > LATE).mean(),
                    spill=lambda x: (x < EARLY).mean(), n='size').reset_index())
        t['group'] = g
        out.append(t)
    return pd.concat(out, ignore_index=True)


def rank_matched_table(on, max_rank=6, min_cell=10):
    """Late fraction computed WITHIN restart rank, then averaged over ranks.

    `rank2plus` conditions on there being a second onset, and after an omission
    there are more restarts -- so the rank composition differs by outcome and a
    pooled fraction confounds composition with phase. Averaging equally over
    ranks 1..max_rank removes that."""
    rows = []
    for g in ['s', 'l']:
        d = on[(on['group'] == g) & (on['rank'] <= max_rank)]
        cell = (d.groupby(['mouse', 'prev_rew', 'rank'])['phase']
                  .agg(late=lambda x: (x > LATE).mean(), n='size').reset_index())
        cell = cell[cell['n'] >= min_cell]
        # keep only (mouse, rank) cells present for BOTH outcomes
        both = (cell.groupby(['mouse', 'rank'])['prev_rew'].nunique() == 2)
        cell = cell.merge(both[both].rename('ok'), on=['mouse', 'rank'])
        pm = cell.groupby(['mouse', 'prev_rew'])['late'].mean().unstack()
        if pm.shape[1] < 2 or len(pm) < 5:
            continue
        diff = (pm['omission'] - pm['rewarded']).dropna()
        rows.append(dict(group=g, n_mice=len(diff),
                         late_rew=float(pm['rewarded'].median()),
                         late_omi=float(pm['omission'].median()),
                         delta=float(diff.median()), n_pos=int((diff > 0).sum()),
                         p_wilcoxon=stats.wilcoxon(diff)[1]))
    return pd.DataFrame(rows)


def spillover_table(on):
    """How much low-phase mass each outcome actually contributes (the mechanism)."""
    rows = []
    for g in ['s', 'l']:
        d = on[on['group'] == g]
        for oc in ['rewarded', 'omission']:
            dd = d[d['prev_rew'] == oc]
            pm_spill = dd.groupby('mouse')['phase'].apply(lambda x: (x < EARLY).mean())
            pm_first = (dd[dd['rank'] == 1].groupby('mouse')['phase'].median())
            rows.append(dict(group=g, prev=oc, n_onsets=len(dd),
                             frac_spillover=float(pm_spill.median()),
                             median_phase_rank1=float(pm_first.median())))
    return pd.DataFrame(rows)


def main():
    tr, on = load()
    print(f"loaded {len(tr):,} trials / {len(on):,} bout onsets "
          f"({on['mouse'].nunique()} mice)\n")

    sp = spillover_table(on)
    print("── spillover mass by outcome (phase < %.1f), per-mouse median ──" % EARLY)
    print(sp.to_string(index=False))

    tab, per_mouse = late_fraction_table(on)
    tab.to_csv(os.path.join(RES, 'control_late_fraction_spillover.csv'), index=False)
    per_mouse.to_csv(os.path.join(RES, 'control_late_fraction_per_mouse.csv'), index=False)

    print("\n── late fraction (phase > %.1f) by previous outcome, per-mouse median ──" % LATE)
    for sub in SUBSETS:
        for g in ['s', 'l']:
            r = tab[(tab.subset == sub) & (tab.group == g)]
            if r.empty:
                continue
            r = r.iloc[0]
            print(f"  {sub:10s} {GNAME[g]:9s} n={r.n_mice:2d} mice  "
                  f"rew {r.late_rew:5.1%} -> omi {r.late_omi:5.1%}  "
                  f"Δ={r.delta:+5.1%}  {r.n_pos}/{r.n_mice} +ve  p={r.p_wilcoxon:.2g}")
    print("\n── between-group test on the per-mouse Δ (omission − reward) ──")
    for sub in SUBSETS:
        a = per_mouse[(per_mouse.subset == sub) & (per_mouse.group == 's')]['delta']
        b = per_mouse[(per_mouse.subset == sub) & (per_mouse.group == 'l')]['delta']
        if len(a) < 5 or len(b) < 5:
            continue
        print(f"  {sub:10s} Short Δ={a.median():+5.1%}  Long Δ={b.median():+5.1%}  "
              f"Mann-Whitney p={stats.mannwhitneyu(a, b)[1]:.2g}")

    lad = spillover_ladder(on)
    lad.to_csv(os.path.join(RES, 'control_late_fraction_ladder.csv'), index=False)
    print("\n── RANK-1 ONSETS ONLY, cutting spillover harder (the decisive ladder) ──")
    for _, r in lad.iterrows():
        print(f"  {r.cut:11s} {GNAME[r.group]:9s} n={r.n_mice:2d}  "
              f"rew {r.late_rew:5.1%} -> omi {r.late_omi:5.1%}  Δ={r.delta:+6.1%}  "
              f"{r.n_pos}/{r.n_mice} +ve  p={r.p_wilcoxon:.2g}   (n={r.n_onsets:,})")

    rp = rank_profile(on)
    rp.to_csv(os.path.join(RES, 'control_late_fraction_rankprofile.csv'), index=False)
    print("\n── late / spillover fraction by rank (Long) ──")
    print(rp[rp.group == 'l'].pivot(index='rank', columns='prev_rew',
                                    values=['late', 'spill', 'n']).round(3).to_string())

    rm = rank_matched_table(on)
    rm.to_csv(os.path.join(RES, 'control_late_fraction_rankmatched.csv'), index=False)
    print("\n── rank-matched (within rank 1-6, then averaged over ranks) ──")
    for _, r in rm.iterrows():
        print(f"  {GNAME[r.group]:9s} n={r.n_mice:2d} mice  rew {r.late_rew:5.1%} -> "
              f"omi {r.late_omi:5.1%}  Δ={r.delta:+5.1%}  {r.n_pos}/{r.n_mice} +ve  "
              f"p={r.p_wilcoxon:.2g}")

    print(f"\n-> {os.path.join(RES, 'control_late_fraction_spillover.csv')}")


if __name__ == '__main__':
    main()
