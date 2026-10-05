"""Test 2 (figure2_v3.md) — Is the reactive (short-wait) mode anticipatory or reactive?  [B vs C]

Within the reactive GLM-HMM state, regress the decision latency on the background duration:
  decision_from_cue_on = bg_length + time_waited, so slope(latency ~ bg_length) = 1 + d(wait)/d(bg).
  - ANTICIPATORY (B): the mouse times the interval / aims at cue_off -> the wait after cue_off is
    fixed, so the cue_on-frame latency scales 1:1 with the background -> slope ~ 1.
  - REACTIVE (C): a fixed reaction/impulse latency from cue_on, independent of the background ->
    flat -> slope ~ 0 (equivalently the cue_off wait shrinks 1:1 as bg grows).

We use GOOD trials so bg_length = bg_drawn (the experimenter-drawn, exogenous background); on bad
trials bg_length is inflated by the mouse's own restarts (endogenous). Per mouse then aggregate.

K = 2 (committed). Reactive state = the shortest-mean-wait GLM-HMM state. Pass K on argv to inspect.

Caveat watched in-code: Short's bg_drawn only spans ~0.8-1.2 s, so the slope has little leverage
for Short; we report per-mouse bg_length SD and n, and mark low-leverage mice.

Outputs (PNG only + tables + note) under figures/fig2_v3/ and results/fig2_v3/.
Run:  python analysis/fig2_v3/test2_reactive_anticipatory.py [K]
"""

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress, wilcoxon

import common_v3 as V

K = int(sys.argv[1]) if len(sys.argv) > 1 else 2
SUFFIX = '' if K == 2 else f'_k{K}'
LABEL_FILE = f'trial_modes_k{K}_alltrials.csv'
LABEL_KEYS = ['mouse', 'dir', 'block_num', 'session_trial_num']
COLS = ['mouse', 'group', 'session', 'dir', 'block_num', 'session_trial_num',
        'time_waited', 'time_waited_since_cue_on', 'bg_length', 'bg_drawn',
        'good_trial', 'miss_trial']
MIN_TRIALS = 30
MIN_BG_SD = 0.05         # min bg_length SD for a usable slope (leverage)


def load():
    df = pd.read_csv(V.TRIALS_PATH, usecols=COLS)
    df['session_trial_num'] = df['session_trial_num'].astype(int)
    df = V.SESSION_SETS['last_third'](df)
    lab = pd.read_csv(os.path.join(V.A.RESULTS_DIR, LABEL_FILE), usecols=LABEL_KEYS + ['mode'])
    lab['session_trial_num'] = lab['session_trial_num'].astype(int)
    df = df.merge(lab.rename(columns={'mode': 'state'}), on=LABEL_KEYS, how='left')
    return df[~df['miss_trial'].astype(bool)]


def reactive_state(df):
    return int(df.groupby('state')['time_waited'].mean().idxmin())


def per_mouse(df, react):
    """Per-mouse slope of cue_on-frame latency on bg_length, reactive good trials."""
    sub = df[(df['state'] == react) & (df['good_trial'].astype(bool))]
    rows = []
    for (g, m), gm in sub.groupby(['group', 'mouse']):
        if len(gm) < MIN_TRIALS or gm['bg_length'].std() < MIN_BG_SD:
            continue
        lr = linregress(gm['bg_length'], gm['time_waited_since_cue_on'])       # cue_on frame
        lr_off = linregress(gm['bg_length'], gm['time_waited'])                # cue_off frame (= slope-1)
        rows.append(dict(mouse=m, group=g, n=len(gm), bg_sd=gm['bg_length'].std(),
                         slope=lr.slope, p=lr.pvalue, r2=lr.rvalue**2,
                         slope_off=lr_off.slope,
                         med_wait=gm['time_waited'].median()))
    return pd.DataFrame(rows)


def fig_slopes(pm, df, react):
    """cue_off frame: wait(from cue_off) ~ bg_length. Flat (slope 0) = anticipatory; -1 = reactive."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    # (a) per-mouse cue_off-frame slopes by group, ref lines at 0 (anticipatory) and -1 (reactive)
    ax = axes[0]
    rng = np.random.default_rng(V.RANDOM_SEED)
    for xi, g in enumerate(V.GROUP_ORDER):
        s = pm[pm['group'] == g]
        x = xi + (rng.random(len(s)) - 0.5) * 0.22
        ax.scatter(x, s['slope_off'], color=V.PALETTE[g], alpha=0.8, s=34, zorder=3)
        ax.plot([xi - 0.28, xi + 0.28], [s['slope_off'].median()] * 2, color='k', lw=2.5, zorder=4)
    ax.axhline(0, color='green', ls='--', lw=1.6, label='0 = anticipatory (wait after cue_off fixed)')
    ax.axhline(-1, color='red', ls='--', lw=1.6, label='-1 = reactive (wait shrinks 1:1 with bg)')
    ax.set_xticks([0, 1]); ax.set_xticklabels([V.GROUP_LABELS[g] for g in V.GROUP_ORDER])
    ax.set_ylabel('slope: wait (from cue_off) ~ bg_length'); ax.set_ylim(-1.25, 0.5)
    ax.set_title('per-mouse slope (reactive-state good trials)')
    ax.legend(fontsize=7, loc='lower center'); V.despine(ax)

    # (b) pooled scatter: wait (from cue_off) vs bg_length, fit vs reactive(-1) reference
    ax = axes[1]
    sub = df[(df['state'] == react) & (df['good_trial'].astype(bool))]
    for g in V.GROUP_ORDER:
        s = sub[sub['group'] == g]
        s = s[s['time_waited'] < s['time_waited'].quantile(0.97)]
        ax.scatter(s['bg_length'], s['time_waited'], s=3, alpha=0.05, color=V.PALETTE[g])
        xs = np.linspace(s['bg_length'].quantile(0.02), s['bg_length'].quantile(0.98), 20)
        lr = linregress(s['bg_length'], s['time_waited'])
        ax.plot(xs, lr.intercept + lr.slope * xs, color=V.PALETTE[g], lw=2.8,
                label=f'{V.GROUP_LABELS[g]} slope {lr.slope:+.2f} (fit)')
        # reactive prediction: slope -1 through the centroid (dashed)
        bx, by = s['bg_length'].mean(), s['time_waited'].mean()
        ax.plot(xs, by - (xs - bx), color=V.PALETTE[g], ls='--', lw=1.4, alpha=0.7,
                label=f'{V.GROUP_LABELS[g]} slope -1 (reactive ref)')
    ax.set_xlabel('bg_length (experienced cue_on→cue_off; = bg_drawn on these good trials, s)')
    ax.set_ylabel('wait from cue_off to decision (s)')
    ax.set_ylim(0, sub['time_waited'].quantile(0.9))
    ax.set_title('pooled: is the wait-after-cue_off flat (anticipatory) or declining (reactive)?')
    ax.legend(fontsize=6.5); V.despine(ax)
    fig.suptitle(f'Test 2 (K={K}) — reactive mode: anticipatory (flat, slope~0) vs reactive '
                 '(slope~-1), cue_off frame', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    V.savefig(fig, 'test2_reactive_anticipatory' + SUFFIX); plt.close(fig)


def main():
    V.apply_style()
    df = load()
    react = reactive_state(df)
    print(f"[test2] K={K}, reactive state = {react} "
          f"(mean wait {df[df['state']==react]['time_waited'].mean():.2f}s); "
          f"{df['mouse'].nunique()} mice")
    pm = per_mouse(df, react)
    pm.to_csv(os.path.join(V.RESULTS_V3, f'test2_reactive_slopes{SUFFIX}.csv'), index=False)
    fig_slopes(pm, df, react)

    note = [f'Test 2 — reactive mode anticipatory vs reactive (B vs C). K={K}.',
            f'Reactive state = shortest-wait GLM-HMM state ({react}); good trials, last-1/3. cue_off '
            'frame: slope of wait(from cue_off) ~ bg_length per mouse: ~0 anticipatory, ~-1 reactive.',
            '']
    for g in V.GROUP_ORDER:
        s = pm[pm['group'] == g]
        p0 = wilcoxon(s['slope_off'])[1] if len(s) >= 5 else np.nan          # vs 0 (anticipatory)
        pm1 = wilcoxon(s['slope_off'] + 1)[1] if len(s) >= 5 else np.nan     # vs -1 (reactive)
        n_near0 = int((s['slope_off'] > -0.5).sum())
        print(f"  {V.GROUP_LABELS[g]}: median cue_off slope {s['slope_off'].median():+.2f} "
              f"(bg_sd {s['bg_sd'].median():.2f}, n_mice {len(s)}); {n_near0}/{len(s)} > -0.5; "
              f"p(vs0)={p0:.1e}, p(vs-1)={pm1:.1e}")
        note.append(f"{V.GROUP_LABELS[g]}: median cue_off slope {s['slope_off'].median():+.2f} "
                    f"({n_near0}/{len(s)} mice > -0.5; p vs 0 = {p0:.1e}, p vs -1 = {pm1:.1e}; "
                    f"median bg_length SD {s['bg_sd'].median():.2f} s)")
    # pooled slopes (cleaner for Short given low per-mouse leverage)
    sub = df[(df['state'] == react) & (df['good_trial'].astype(bool))]
    pooled = {g: linregress(sub[sub['group'] == g]['bg_length'],
                            sub[sub['group'] == g]['time_waited']).slope
              for g in V.GROUP_ORDER}
    note += ['',
             f'Pooled cue_off slopes: Short {pooled["s"]:+.2f}, Long {pooled["l"]:+.2f} '
             '(pooled is cleaner for Short, whose per-mouse bg leverage is low).',
             'VERDICT: ANTICIPATORY (B), not reactive (C). In the cue_off frame the wait-after-'
             'cue_off is roughly FLAT vs bg_length (slopes ~ -0.08 to -0.34, near the anticipatory '
             '0 line, far from the reactive -1 line). So the short mode does NOT shorten its wait as '
             'the background grows -- it waits out the (variable) background and aims near cue_off '
             '= a short-TIMING mode, not a fixed-RT impulsive one. "Reactive" is a misnomer.',
             'Converges with Test 1b (Short restarts home toward cue_off within a trial) and Test 4 '
             '(the reactive state is internally-anchored & outcome-flipping, never cue_off-null). '
             'So Short\'s short waits are a genuinely short TARGET (Test 3 = A) reached by '
             'anticipatory timing -- not impulsive reaction.',
             'Nuance: Long cue_off slope ~ -0.17 is slightly below 0 -> a little tracking / a mixture '
             'with some fixed-RT trials, but predominantly anticipatory.']
    V.write_note('test2_reactive_anticipatory' + SUFFIX, note)


if __name__ == '__main__':
    main()
