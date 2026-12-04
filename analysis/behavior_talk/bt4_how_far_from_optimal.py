"""bt4 -- How far from optimal is the behavior? Short + Long, late sessions (last third).

    python analysis/behavior_talk/bt4_how_far_from_optimal.py

Reward rate for a fixed wait t: rate(t) = p(t) R / (t_bg + t + t_c), p(t) = 0.9 (1 - e^(-t/3)),
R = 5 ul, t_c = 3 s (consumption). t_bg = the background the mouse sits through before cue off.

  a, b  rate vs wait, Short / Long. Gray dashed: the nominal curve (t_bg = drawn mean, 1 / 5 s).
        Thin group-color lines: each mouse's experienced curve (t_bg = its mean realized background,
        cue on to cue off, restarts included). Vertical line = the optimum at the group's mean
        experienced background. Per mouse: open circle = its own curve at its mean wait (its
        operating point); filled dot = the rate it actually earned (session rewards / session
        time), at the same wait.
  c     where the reward goes, as % of the task's maximum (nominal optimum, no restarts), per mouse:
          at mean wait     rate(mean wait, nominal t_bg)              -- choosing the mean wait
          + wait spread    mean p(w) R / (t_bg_nom + mean w + t_c)    -- the waits vary
          + restarts       mean p(w) R / (t_bg_exp + mean w + t_c)    -- background restarts
          earned           session rewards / session time             -- + misses, overhead
        (renewal-reward: long-run rate = expected reward per trial / expected trial length.)

Completed trials for the waits; stall trials excluded; misses count in "earned".
Optimum per mouse = argmax of rate on a 0.0001 s grid at that mouse's own experienced t_bg.
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import bt_common as C

OUT_CSV = os.path.join(C.RESULTS_DIR, 'bt4_how_far_from_optimal.csv')
R, TC = 5.0, 3.0
GRID = np.linspace(0.001, 40, 400001)
XMAX = 12


def rate(t, tbg):
    return C.reward_prob(t) * R / (tbg + t + TC)


def optimum(tbg):
    r = rate(GRID, tbg)
    i = int(r.argmax())
    band = GRID[r >= 0.95 * r[i]]
    return GRID[i], r[i], band.min(), band.max()


def build():
    t = C.late_sessions(C.load_trials(['bg_length', 'bg_drawn'], verbose=False))
    t = t[~t.stall]
    s = pd.read_csv(C.C1.SESSIONS_PATH)
    rows = []
    for (g, m), d in t.groupby(['group', 'mouse']):
        hits = d[~d.miss_trial]
        w = hits.time_waited.to_numpy()
        tb_nom, tb_exp = C.C1.BG_MEAN_S[g], d.bg_length.mean()
        o_nom, r_nom, _, _ = optimum(tb_nom)
        o_exp, r_exp, lo, hi = optimum(tb_exp)
        ss = s[(s.mouse == m) & s.session.isin(d.session.unique())]
        earned = ss.rewards.sum() / ss.session_time.sum()
        rows.append({
            'group': g, 'mouse': m, 'bg_exp': tb_exp, 'mean_wait': w.mean(),
            'opt_nom': o_nom, 'rmax_nom': r_nom, 'opt_exp': o_exp, 'rmax_exp': r_exp,
            'band_lo': lo, 'band_hi': hi,
            'rate_at_mean_exp': rate(w.mean(), tb_exp),
            'step_mean_wait': rate(w.mean(), tb_nom) / r_nom,
            'step_spread': np.mean(C.reward_prob(w)) * R / (tb_nom + w.mean() + TC) / r_nom,
            'step_restarts': np.mean(C.reward_prob(w)) * R / (tb_exp + w.mean() + TC) / r_nom,
            'earned': earned, 'step_earned': earned / r_nom,
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    return df


STEPS = [('optimal', None), ('at mean\nwait', 'step_mean_wait'), ('+ wait\nspread', 'step_spread'),
         ('+ restarts', 'step_restarts'), ('earned', 'step_earned')]


def plot(df):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5), gridspec_kw={'width_ratios': [1, 1, 1.15],
                                                                      'wspace': 0.38})
    tt = np.linspace(0.01, XMAX, 600)
    for ax, g, L in zip(axes[:2], C.GROUPS, 'ab'):
        x = df[df.group == g]
        col = C.GROUP_COL[g]
        tb_nom, tb_exp = C.C1.BG_MEAN_S[g], x.bg_exp.mean()
        ax.plot(tt, rate(tt, tb_nom), color='0.6', lw=1.2, ls='--', zorder=1)
        for r in x.itertuples():          # each mouse's own experienced curve
            ax.plot(tt, rate(tt, r.bg_exp), color=C.tint(col, 0.35), lw=0.8, zorder=1)
        o_exp, r_exp, _, _ = optimum(tb_exp)
        ax.plot([o_exp, o_exp], [0, r_exp], color=C.GRAND, lw=1.0, zorder=1)
        for r in x.itertuples():
            ax.plot([r.mean_wait] * 2, [r.earned, r.rate_at_mean_exp], color=C.tint(col, 0.5),
                    lw=0.7, zorder=2)
            ax.plot(r.mean_wait, r.rate_at_mean_exp, 'o', ms=4, mfc='white', mec=col, mew=0.9,
                    zorder=3)
            ax.plot(r.mean_wait, r.earned, 'o', ms=4, mfc=col, mec='white', mew=0.4, zorder=3)
        ax.set_xlim(0, XMAX)
        ax.set_ylim(0, rate(tt, tb_nom).max() * 1.12)
        ax.set_xlabel('wait (s)')
        ax.set_ylabel('reward rate (µl/s)')
        ax.text(0.02, 1.02, C.GROUP_NAME[g], transform=ax.transAxes, color=col, fontsize=9,
                fontweight='bold', ha='left', va='bottom')
        ax.text(o_exp, r_exp * 1.03, f'{o_exp:.1f} s', ha='center', va='bottom', fontsize=7)
        C.panel(ax, L, offset=(-34, 6))

    ax = axes[2]
    xs = np.arange(len(STEPS))
    for k, g in enumerate(C.GROUPS):
        x = df[df.group == g]
        col = C.GROUP_COL[g]
        off = (k - 0.5) * 0.16
        vals = np.column_stack([np.ones(len(x))] + [x[c].to_numpy() for _, c in STEPS[1:]]) * 100
        for v in vals:
            ax.plot(xs + off, v, '-', color=C.tint(col, 0.6), lw=0.6, zorder=1)
        ax.plot(xs + off, vals.mean(0), '-o', color=col, lw=2.0, ms=5, zorder=3)
        ax.text(xs[-1] + 0.25, vals.mean(0)[-1], f'{vals.mean(0)[-1]:.0f}%', color=col,
                fontsize=8, va='center', ha='left')
    ax.set_xticks(xs)
    ax.set_xticklabels([s for s, _ in STEPS], fontsize=7.5)
    ax.set_ylim(0, 105)
    ax.set_xlim(-0.4, len(STEPS) - 0.2)
    ax.set_ylabel('% of maximal reward rate')
    C.panel(ax, 'c', offset=(-34, 6))
    C.save(fig, 'bt4_how_far_from_optimal')


def report(df):
    print('\n=== NUMBERS (late third) ===')
    for g in C.GROUPS:
        x = df[df.group == g]
        n = len(x)
        print(f'{C.GROUP_NAME[g]} ({n} mice): experienced background {x.bg_exp.mean():.2f} s '
              f'(drawn {C.C1.BG_MEAN_S[g]:.0f} s) -> optimum {x.opt_nom.iloc[0]:.2f} -> '
              f'{x.opt_exp.mean():.2f} ± {x.opt_exp.sem():.2f} s')
        gap = x.opt_exp - x.mean_wait
        print(f'   mean wait {x.mean_wait.mean():.2f} s = {100 * (x.mean_wait / x.opt_exp).mean():.0f} % '
              f'of own optimum; short by {gap.mean():.2f} ± {gap.sem():.2f} s; below own optimum in '
              f'{int((gap > 0).sum())}/{n}, p = {C.one_sample_wilcoxon(gap)[1]:.2g}; inside own 95 % '
              f'band ({x.band_lo.mean():.2f}-{x.band_hi.mean():.2f} s) in '
              f'{int(((x.mean_wait >= x.band_lo) & (x.mean_wait <= x.band_hi)).sum())}/{n}')
        print(f'   rate at mean wait = {100 * (x.rate_at_mean_exp / x.rmax_exp).mean():.1f} % of own '
              f'(experienced) max; earned {x.earned.mean():.3f} ul/s = '
              f'{100 * (x.earned / x.rmax_exp).mean():.1f} % of own max, '
              f'{100 * x.step_earned.mean():.1f} % of the task max')
        print('   ladder (% of task max, mean [range]): ' + ' -> '.join(
            f'{s.replace(chr(10), " ")} {100 * x[c].mean():.0f} [{100 * x[c].min():.0f}-{100 * x[c].max():.0f}]'
            for s, c in STEPS[1:]))


if __name__ == '__main__':
    d = build()
    report(d)
    plot(d)
