"""sb2 -- Reward function and the optimum (Short BG).

Brief: SHORT_BEHAVIOR_TALK.md, sb2.
  a  p(t) = 0.9 (1 - exp(-t/3)), t = wait from cue off, 0-15 s
  b  reward rate rate(t) = p(t) R / (t_bg + t + t_c), R = 5 ul, t_bg = 1.0 s, t_c = 3 s, with the
     optimum (numerical argmax, 200,001-point grid on [0, 60] s). Fig 1 task1_reward_model with
     Long removed (2026-09-29: the band + mouse-rug version was too busy; its numbers are still
     printed below).

Prints (all of them feed the notes):
  - optimum (asserted 3.859 +/- 0.004 s) and the 95 % band (computed here; Long's [3.35, 7.47]
    is re-derived only as a check of the method)
  - late per-mouse mean waits (misses at cap), group mean +/- SEM (expected 2.13 +/- 0.20 s)
  - rate(mean wait) / max under every definition in play, to locate behavior_summary_v2's
    "85 % of max": group mean vs per-mouse ratios averaged, misses at cap vs excluded, drawn vs
    realized background; `analysis/fig2/reward_rate_efficiency.py` (eff_at_meanwait: misses
    EXCLUDED, per-mouse ratio, averaged over mice) is reproduced and checked against its CSV
  - the optimum computed from each mouse's realized mean background (mean bg_length = cue on ->
    cue off including restarts, late sessions), per mouse and summarized

Run:  python sb2_reward_function.py run | plot
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import so_common as C

NAME = 'sb2_reward_function'
CACHE = os.path.join(C.RESULTS_DIR, 'sb2_per_mouse.csv')
EFF_CSV = os.path.join(C.C1.RESULTS_DIR, 'reward_rate_efficiency.csv')   # fig2 script output
OPT_EXPECT, OPT_TOL = 3.859, 0.004
N_GRID = 200001


def rel_rate(t, t_bg):
    """rate(t) / max rate, same t_bg."""
    _, rmax = C.optimal_wait(t_bg, n=N_GRID)
    return C.reward_rate(t, t_bg) / rmax


def band95(t_bg, frac=0.95):
    grid = np.linspace(0.0, C.MAX_WAIT, N_GRID)
    r = C.reward_rate(grid, t_bg)
    inside = grid[r >= frac * r.max()]
    # the rate function is unimodal, so the band is one interval
    assert np.allclose(np.diff(inside), grid[1] - grid[0])
    return float(inside.min()), float(inside.max())


# =============================================================================================
def build():
    t = C.load_short_trials(['mouse', 'group', 'dir', 'session', 'time_waited', 'miss_trial',
                             'bg_length', 'bg_drawn', 'reward'])
    late = C.late_sessions(t)
    miss = late['miss_trial'].astype(bool)
    assert (late.loc[miss, 'time_waited'] == C.MAX_WAIT).all(), 'misses not at the 60 s cap'
    rows = []
    for m, d in late.groupby('mouse'):
        hit = ~d['miss_trial'].astype(bool)
        rows.append({
            'mouse': m, 'n_sessions': d['dir'].nunique(), 'n_trials': len(d),
            'n_miss': int((~hit).sum()),
            'mean_wait_cap': d['time_waited'].mean(),
            'mean_wait_excl': d.loc[hit, 'time_waited'].mean(),
            'median_wait_excl': d.loc[hit, 'time_waited'].median(),
            'mean_bg_length': d['bg_length'].mean(),          # realized background, all trials
            'mean_bg_length_excl': d.loc[hit, 'bg_length'].mean(),   # the fig2 script's choice
            'mean_bg_drawn': d['bg_drawn'].mean(),
            'frac_rewarded': (d['reward'] > 0).mean(),
        })
    pm = pd.DataFrame(rows)
    pm['opt_realized'] = [C.optimal_wait(b, n=N_GRID)[0] for b in pm['mean_bg_length']]
    pm.to_csv(CACHE, index=False)
    print(f'  cached {CACHE}')
    # pooled-trial means kept only as a labeled diagnostic (the mouse is the unit)
    pooled = {'pooled_mean_cap': late['time_waited'].mean(),
              'pooled_mean_excl': late.loc[~miss, 'time_waited'].mean(),
              'n_late_trials': len(late), 'n_late_miss': int(miss.sum())}
    pd.Series(pooled).to_csv(os.path.join(C.RESULTS_DIR, 'sb2_pooled.csv'))
    return pm


# =============================================================================================
def numbers(pm):
    pooled = pd.read_csv(os.path.join(C.RESULTS_DIR, 'sb2_pooled.csv'), index_col=0).iloc[:, 0]
    N = {}
    opt, rmax = C.optimal_wait(C.T_BG, n=N_GRID)
    print(f'\n--- optimum (t_bg = {C.T_BG} s, t_c = {C.T_C} s, {N_GRID:,}-point grid on '
          f'[0, {C.MAX_WAIT:.0f}] s) ---')
    print(f'  optimum = {opt:.4f} s; max rate = {rmax:.5f} uL/s (R = 5 uL)')
    assert abs(opt - OPT_EXPECT) <= OPT_TOL, f'optimum {opt} != {OPT_EXPECT} +/- {OPT_TOL}'
    print(f'  assert optimum = {OPT_EXPECT} +/- {OPT_TOL} s: OK')
    lo, hi = band95(C.T_BG)
    lo_l, hi_l = band95(5.0)
    N.update(opt=opt, lo=lo, hi=hi)
    print(f'  Short 95 %-of-max band: [{lo:.3f}, {hi:.3f}] s (width {hi - lo:.2f} s)')
    print(f'  method check, Long (t_bg = 5 s) band: [{lo_l:.2f}, {hi_l:.2f}] s '
          f'(behavior_summary_v2: [3.35, 7.47])')
    print(f'  p(optimum) = {C.reward_prob(opt):.3f}')

    print('\n--- late per-mouse waits (last third of sessions) ---')
    print(pm[['mouse', 'n_sessions', 'n_trials', 'n_miss', 'mean_wait_cap', 'mean_wait_excl',
              'mean_bg_length', 'opt_realized']].round(3).to_string(index=False))
    w = pm['mean_wait_cap'].values
    N['mean_cap'], N['sem_cap'], N['sd_cap'] = w.mean(), C.sem(w), w.std(ddof=1)
    N['mean_excl'] = pm['mean_wait_excl'].mean()
    N['sem_excl'] = C.sem(pm['mean_wait_excl'])
    print(f'  misses at cap: group mean of per-mouse means {N["mean_cap"]:.3f} +/- '
          f'{N["sem_cap"]:.3f} s (SEM; SD {N["sd_cap"]:.3f}); range {w.min():.2f}-{w.max():.2f} s')
    print(f'  misses excluded: {N["mean_excl"]:.3f} +/- {N["sem_excl"]:.3f} s (SEM)')
    print(f'  late misses: {int(pooled["n_late_miss"])} of {int(pooled["n_late_trials"]):,} trials; '
          f'per mouse {pm["n_miss"].min()}-{pm["n_miss"].max()}')
    print(f'  expected 2.13 +/- 0.20 s: '
          f'{"OK" if abs(N["mean_cap"] - 2.13) < 0.005 and abs(N["sem_cap"] - 0.20) < 0.005 else "DIFFERS"}')
    N['n_below_opt'] = int((w < opt).sum())
    N['n_in_band'] = int(((w >= lo) & (w <= hi)).sum())
    print(f'  mice below the optimum: {N["n_below_opt"]}/14; inside the 95 % band: '
          f'{N["n_in_band"]}/14 ({", ".join(pm.loc[(w >= lo) & (w <= hi), "mouse"])})')
    print(f'  group mean inside the band: {lo <= N["mean_cap"] <= hi}')

    print('\n--- rate(mean wait) / max: every definition ---')
    V = {}
    V['A  group mean wait, misses at cap, t_bg 1.0'] = rel_rate(N['mean_cap'], C.T_BG)
    V['B  per-mouse ratio averaged, misses at cap, t_bg 1.0'] = \
        np.mean([rel_rate(x, C.T_BG) for x in pm['mean_wait_cap']])
    V['C  group mean wait, misses excluded, t_bg 1.0'] = rel_rate(N['mean_excl'], C.T_BG)
    V['D  per-mouse ratio averaged, misses excluded, t_bg 1.0 (fig2 eff_at_meanwait)'] = \
        np.mean([rel_rate(x, C.T_BG) for x in pm['mean_wait_excl']])
    V['E  per-mouse ratio averaged, misses at cap, realized bg (mean bg_length)'] = \
        np.mean([rel_rate(x, b) for x, b in zip(pm['mean_wait_cap'], pm['mean_bg_length'])])
    V['F  per-mouse ratio averaged, misses excluded, realized bg'] = \
        np.mean([rel_rate(x, b) for x, b in zip(pm['mean_wait_excl'],
                                                 pm['mean_bg_length_excl'])])
    V['G  group mean wait (cap) at group mean realized bg'] = \
        rel_rate(N['mean_cap'], pm['mean_bg_length'].mean())
    V['H  median of per-mouse ratios, misses at cap, t_bg 1.0'] = \
        np.median([rel_rate(x, C.T_BG) for x in pm['mean_wait_cap']])
    V['I  pooled-trial mean wait, misses at cap, t_bg 1.0 (not mouse-level)'] = \
        rel_rate(pooled['pooled_mean_cap'], C.T_BG)
    V['J  pooled-trial mean wait, misses excluded, t_bg 1.0 (not mouse-level)'] = \
        rel_rate(pooled['pooled_mean_excl'], C.T_BG)
    for k, v in V.items():
        print(f'  {k}: {100 * v:.1f} %')
    N['ratio_A'] = V['A  group mean wait, misses at cap, t_bg 1.0']
    N['ratio_B'] = V['B  per-mouse ratio averaged, misses at cap, t_bg 1.0']
    N['ratio_D'] = V['D  per-mouse ratio averaged, misses excluded, t_bg 1.0 (fig2 eff_at_meanwait)']
    N['V'] = V
    ratios_cap = np.array([rel_rate(x, C.T_BG) for x in pm['mean_wait_cap']])
    N['ratio_min'] = ratios_cap.min()
    N['ratio_min_mouse'] = pm['mouse'].values[ratios_cap.argmin()]
    print(f'  per-mouse ratios (cap, t_bg 1.0): min {100 * ratios_cap.min():.1f} % '
          f'({N["ratio_min_mouse"]}), max {100 * ratios_cap.max():.1f} %; '
          f'without {N["ratio_min_mouse"]}: mean {100 * np.delete(ratios_cap, ratios_cap.argmin()).mean():.1f} %')
    if os.path.exists(EFF_CSV):
        e = pd.read_csv(EFF_CSV)
        e = e[e['group'] == 's']
        chk = e.merge(pm, on='mouse')
        dmax = (chk['mean_wait'] - chk['mean_wait_excl']).abs().max()
        print(f'  fig2 reward_rate_efficiency.csv (Short, {len(e)} mice): mean eff_at_meanwait '
              f'{100 * e["eff_at_meanwait"].mean():.1f} %; its per-mouse mean_wait matches '
              f'misses-excluded here to {dmax:.1e} s')
        N['eff_csv'] = e['eff_at_meanwait'].mean()

    print('\n--- optimum at each mouse\'s realized mean background (mean bg_length, late) ---')
    b = pm['mean_bg_length']
    o = pm['opt_realized']
    N.update(bg_real_mean=b.mean(), bg_real_sem=C.sem(b), bg_real_min=b.min(),
             bg_real_max=b.max(), opt_real_mean=o.mean(), opt_real_sem=C.sem(o),
             opt_real_min=o.min(), opt_real_max=o.max(),
             opt_at_mean_bg=C.optimal_wait(b.mean(), n=N_GRID)[0])
    print(f'  realized background: mean {b.mean():.3f} +/- {C.sem(b):.3f} s (SEM), range '
          f'{b.min():.2f}-{b.max():.2f} s (drawn mean {pm["mean_bg_drawn"].mean():.3f} s)')
    print(f'  optimum at realized background: mean {o.mean():.3f} +/- {C.sem(o):.3f} s, range '
          f'{o.min():.2f}-{o.max():.2f} s; at the group mean realized background '
          f'{N["opt_at_mean_bg"]:.3f} s')
    N['n_below_opt_real'] = int((pm['mean_wait_cap'] < o).sum())
    print(f'  mice whose mean wait (cap) is below their own realized-bg optimum: '
          f'{N["n_below_opt_real"]}/14')
    lo_r, hi_r = band95(b.mean())
    N['lo_r'], N['hi_r'] = lo_r, hi_r
    print(f'  95 % band at the group mean realized background: [{lo_r:.2f}, {hi_r:.2f}] s')
    return N


def print_numbers(N, pm):
    V = N['V']
    print('\n=== NUMBERS ===')
    print(f'sb2 optimum (t_bg 1.0 s, t_c 3 s): {N["opt"]:.3f} s (assert 3.859 +/- 0.004: OK)')
    print(f'sb2 Short 95 %-of-max band: [{N["lo"]:.2f}, {N["hi"]:.2f}] s  '
          f'(NOT Long\'s [3.35, 7.47])')
    print(f'sb2 late mean wait, misses at 60 s cap: {N["mean_cap"]:.2f} +/- {N["sem_cap"]:.2f} s '
          f'(mean +/- SEM across 14 mice; range {pm["mean_wait_cap"].min():.2f}-'
          f'{pm["mean_wait_cap"].max():.2f} s); misses excluded {N["mean_excl"]:.2f} +/- '
          f'{N["sem_excl"]:.2f} s')
    print(f'sb2 mice below the optimum: {N["n_below_opt"]}/14; inside the 95 % band: '
          f'{N["n_in_band"]}/14')
    print(f'sb2 rate(group mean wait, misses at cap)/max: {100 * N["ratio_A"]:.1f} %  <- on the slide')
    for k, v in V.items():
        print(f'sb2   {k}: {100 * v:.1f} %')
    print(f'sb2 the "85 %" of behavior_summary_v2 = definition D (fig2 reward_rate_efficiency '
          f'eff_at_meanwait: misses EXCLUDED, per-mouse ratio averaged over mice, t_bg 1.0): '
          f'{100 * N["ratio_D"]:.1f} %' +
          (f' (its CSV: {100 * N["eff_csv"]:.1f} %)' if 'eff_csv' in N else ''))
    print(f'sb2 per-mouse ratio (cap) lowest: {100 * N["ratio_min"]:.1f} % ({N["ratio_min_mouse"]})')
    print(f'sb2 realized background (mean bg_length, late): {N["bg_real_mean"]:.2f} +/- '
          f'{N["bg_real_sem"]:.2f} s, range {N["bg_real_min"]:.2f}-{N["bg_real_max"]:.2f} s')
    print(f'sb2 optimum at each mouse\'s realized background: {N["opt_real_mean"]:.2f} +/- '
          f'{N["opt_real_sem"]:.2f} s, range {N["opt_real_min"]:.2f}-{N["opt_real_max"]:.2f} s; '
          f'at the group mean realized bg {N["opt_at_mean_bg"]:.2f} s (band [{N["lo_r"]:.2f}, '
          f'{N["hi_r"]:.2f}] s); mice below their own: {N["n_below_opt_real"]}/14')
    for _, r in pm.iterrows():
        print(f'sb2   {r["mouse"]}: mean wait {r["mean_wait_cap"]:.2f} s (cap) / '
              f'{r["mean_wait_excl"]:.2f} s (excl), realized bg {r["mean_bg_length"]:.2f} s, '
              f'optimum there {r["opt_realized"]:.2f} s')


# =============================================================================================
def plot(pm, N):
    """Fig 1 task1_reward_model, Short only: p(t) and the absolute reward rate with its optimum.
    The band, the mouse rug and rate(mean wait) are printed, not drawn."""
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), gridspec_kw=dict(wspace=0.32))
    t = np.linspace(0, 15, 3001)

    ax = axes[0]
    ax.plot(t, C.reward_prob(t), color=C.GRAND, lw=1.8)
    ax.axhline(0.9, color=C.NLIGHT, lw=0.9, ls='--', zorder=0)
    ax.text(15, 0.915, 'asymptote 0.9', ha='right', va='bottom', fontsize=7, color='0.45')
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 1.0)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xlabel('wait from cue off (s)')
    ax.set_ylabel('P(reward)')
    C.header(ax, r'$p(t) = 0.9\,(1 - e^{-t/3})$', size=8)
    C.panel(ax, 'a')

    ax = axes[1]
    r = C.reward_rate(t, C.T_BG)
    ropt = float(C.reward_rate(N['opt'], C.T_BG))
    ax.plot(t, r, color=C.GRAND, lw=1.8, zorder=3)
    ax.plot([N['opt']] * 2, [0, ropt], color='0.35', lw=1.0, ls='--', zorder=2)
    ax.plot(N['opt'], ropt, 'o', ms=6, mfc=C.GRAND, mec='white', mew=0.8, zorder=4)
    ax.text(N['opt'] + 0.35, ropt + 0.004, f'optimum {N["opt"]:.2f} s', ha='left', va='bottom',
            fontsize=7.5, color=C.GRAND)
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 0.45)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xlabel('wait from cue off (s)')
    ax.set_ylabel('reward rate (µl/s)')
    C.header(ax, r'rate $= p(t)\,R\,/\,(t_{bg} + t + t_c)$,  $R$ = 5 µl, $t_{bg}$ = 1 s, $t_c$ = 3 s',
             size=7)
    C.panel(ax, 'b')
    C.save(fig, NAME)


def main(mode):
    pm = build() if mode == 'run' else pd.read_csv(CACHE)
    N = numbers(pm)
    plot(pm, N)
    print_numbers(N, pm)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'plot')
