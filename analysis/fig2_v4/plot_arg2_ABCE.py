"""Argument 2 — the remaining panels.  (Panel D is plot_arg2_D_aim.py.)

  arg2_A_first_lick.png   2.1  first lick vs the background duration   [NEGATIVE -- see below]
  arg2_B_phase.png        2.2  per-cycle phase density + the outcome modulation + the SLOPE test
  arg2_C_homing.png       2.3  within-trial homing across restart attempts
  arg2_E_retiming.png     2.5  inter-bout intervals across restarts (re-time vs integrate)

Conventions: last-1/3 sessions; misses excluded; bg_repeats cap {s:7, l:15}; bout onsets
(BOUT_GAP = 0.25 s).  Per-mouse statistic, then aggregate.  Figures carry data + labels only;
the messages live in NOTES.md.

Run:  conda activate LUCKYCHARM && python analysis/fig2_v4/plot_arg2_ABCE.py
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'fig2_v3'))
import common_v3 as V   # noqa: E402

FIGS = os.path.join(os.path.dirname(V.FIG_V3), 'fig2_v4')
RES = os.path.join(V.RESULTS_V3, '..', 'fig2_v4')
os.makedirs(FIGS, exist_ok=True)
os.makedirs(RES, exist_ok=True)

BOUT_GAP = 0.25
BG_REPEAT_CAP = {'s': 7, 'l': 15}
EARLY, LATE = 0.2, 0.6
PALETTE, GNAME, BG_MEAN = V.PALETTE, V.GROUP_LABELS, V.BG_MEAN_S
RANK_MAX = 6                       # matched rank window for the homing test (both groups)

TRIAL_COLS = ['dir', 'mouse', 'group', 'session', 'session_trial_num', 'bg_drawn', 'bg_repeats',
              'good_trial', 'miss_trial', 'first_lick', 'previous_trial_reward']
BOUTS_CACHE = os.path.join(V.RESULTS_V3, 'test1_bg_bouts.csv')


def load():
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


# ===================================================================== A — first lick
def fig_a(tr):
    """2.1: the FIRST LICK OF THE TRIAL (any state), from cue_on -- the quantity the claim is about.

    The pooled density is the primary line. Underneath it, the same variable split by good/bad,
    because `good_trial` is DEFINED as 'no background licks' = no lick before cue_off. So the split
    cuts the first-lick distribution exactly at cue_off, and with ~50% good trials the pooled median
    is forced to land at the background duration. The decomposition is shown so the reader can see
    that neither sub-population sits at bg."""
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.5))
    rows = []
    for ax, g in zip(axes, ['s', 'l']):
        d = tr[tr['group'] == g]
        bg = BG_MEAN[g]
        allf = d['first_lick'].values
        good = d[d['good_trial'].astype(bool)]['first_lick'].values
        bad = d[~d['good_trial'].astype(bool)]['first_lick'].values
        bw = 0.05 * bg
        edges = np.arange(0, 4 * bg + bw, bw)
        ctr = 0.5 * (edges[:-1] + edges[1:])

        for x, lab, a in [(bad, f'…on bad trials ({len(bad)/len(d):.0%})', 0.28),
                          (good, f'…on good trials ({len(good)/len(d):.0%})', 0.55)]:
            y, _ = np.histogram(x, bins=edges)
            ax.fill_between(ctr, y / (len(d) * bw), step='mid', color=PALETTE[g], alpha=a,
                            lw=0, label=lab)
        y, _ = np.histogram(allf, bins=edges, density=True)
        ax.step(ctr, y, where='mid', color='0.15', lw=1.8, zorder=4, label='all trials')

        med = float(np.median(allf))
        ax.axvline(bg, color='k', ls='--', lw=1.5, zorder=5)
        ax.plot([med], [0], marker='^', color='0.15', ms=8, mec='k', mew=0.6, clip_on=False,
                zorder=6)
        ax.annotate(f'median {med:.2f} s', (med, 0), textcoords='offset points', xytext=(0, -16),
                    ha='center', fontsize=7.5, fontweight='bold')
        ax.set_xlim(0, 4 * bg)
        ax.set_xlabel('first lick of the trial, from cue_on (s)')
        ax.set_ylabel('density')
        ax.set_title(f'{GNAME[g]}   (background {bg:.0f} s, dashed)', loc='left', fontsize=8.5)
        ax.legend(frameon=False, fontsize=6.8, loc='upper right')
        rows.append(dict(group=g, frac_good=len(good) / len(d), median_pooled=med,
                         median_good=float(np.median(good)), median_bad=float(np.median(bad)),
                         bg_mean=bg))
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, 'arg2_A_first_lick.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    r = pd.DataFrame(rows)
    print('\n[A] first lick of the trial (the pooled median tracks bg because ~50% of trials are good):')
    print(r.to_string(index=False))
    return r


# ===================================================================== B — phase density
def fig_b(on):
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.4))
    edges = np.linspace(0, 1, 41)
    ctr = 0.5 * (edges[:-1] + edges[1:])

    # B1/B2 -- phase density per group, split by previous outcome
    for ax, g in zip(axes[:2], ['s', 'l']):
        d = on[on['group'] == g]
        for oc, ls in [('rewarded', '-'), ('omission', '--')]:
            x = d.loc[d['prev_rew'] == oc, 'phase'].values
            y, _ = np.histogram(x, bins=edges, density=True)
            ax.step(ctr, y, where='mid', color=PALETTE[g], lw=1.8, ls=ls,
                    label=f'after {oc}  (n={len(x):,})')
        ax.axvspan(0, EARLY, color='0.85', lw=0, zorder=0)
        ax.axvspan(LATE, 1, color=PALETTE[g], alpha=0.10, lw=0, zorder=0)
        ax.set_xlim(0, 1)
        ax.set_xlabel('per-cycle phase  (ISI / bg_drawn);  1 = cue_off')
        ax.set_ylabel('density')
        ax.set_title(f'{GNAME[g]}', loc='left', fontsize=8.5)
        ax.legend(frameon=False, fontsize=7, loc='upper left')

    # B3 -- the NON-CIRCULAR test: does the density RISE toward cue_off? (per-mouse slope,
    # non-spillover restarts only, so the result cannot be an artifact of the LATE filter)
    ax = axes[2]
    slopes = {}
    for g in ['s', 'l']:
        d = on[(on['group'] == g) & (on['phase'] >= EARLY) & (on['phase'] <= 1.0)]
        sl = []
        for m, dm in d.groupby('mouse'):
            e = np.linspace(EARLY, 1.0, 17)
            c, _ = np.histogram(dm['phase'], bins=e)
            sl.append(np.polyfit(np.arange(len(c)), c / c.sum(), 1)[0])
        slopes[g] = np.array(sl)
    for i, g in enumerate(['s', 'l']):
        jit = np.random.RandomState(0).normal(0, 0.06, len(slopes[g]))
        ax.scatter(i + jit, slopes[g], s=30, color=PALETTE[g], alpha=0.85,
                   edgecolor='k', linewidth=0.4, zorder=3)
        ax.hlines(np.median(slopes[g]), i - 0.28, i + 0.28, color='k', lw=2.2, zorder=4)
    ax.axhline(0, color='0.5', ls='--', lw=1)
    ax.set_xticks([0, 1]); ax.set_xticklabels([GNAME['s'], GNAME['l']])
    ax.set_ylabel('slope of the phase density\ntoward cue_off  (per mouse)')
    ws, wl = stats.wilcoxon(slopes['s']), stats.wilcoxon(slopes['l'])
    mw = stats.mannwhitneyu(slopes['s'], slopes['l'])
    ax.set_title(f"Short {(slopes['s']>0).sum()}/{len(slopes['s'])} rising, p={ws.pvalue:.1e}\n"
                 f"Long {(slopes['l']>0).sum()}/{len(slopes['l'])} rising, p={wl.pvalue:.1e}  ·  "
                 f"between p={mw.pvalue:.1e}", loc='left', fontsize=7.5)

    # late fraction by outcome (the number Test 1a reports)
    lf = []
    for g in ['s', 'l']:
        for oc in ['rewarded', 'omission']:
            d = on[(on['group'] == g) & (on['prev_rew'] == oc)]
            pm = d.groupby('mouse').apply(lambda x: (x['phase'] > LATE).mean())
            lf.append(dict(group=g, prev=oc, late_frac_median=float(pm.median())))
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, 'arg2_B_phase.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('\n[B] late fraction (phase > %.1f), per-mouse median:' % LATE)
    print(pd.DataFrame(lf).to_string(index=False))
    print(f"[B] density slope toward cue_off: Short {(slopes['s']>0).sum()}/{len(slopes['s'])} "
          f"rising (p={ws.pvalue:.2e}); Long {(slopes['l']>0).sum()}/{len(slopes['l'])} "
          f"rising (p={wl.pvalue:.2e}); between-group p={mw.pvalue:.2e}")
    return slopes


# ===================================================================== C — homing
def _rank_window(on, g, min_n=50, min_mice=8):
    """v3's rank filter: keep a rank if it has >= min_n onsets AND >= min_mice contributing mice.
    Gives Short ranks 1-6 and Long ranks 1-12."""
    d = on[on['group'] == g]
    keep = [r for r, dr in d.groupby('rank')
            if len(dr) >= min_n and dr['mouse'].nunique() >= min_mice]
    return d[d['rank'].isin(keep)], sorted(keep)


def _slopes(d, ranks):
    """Per-mouse OLS of mean phase on rank (cells need >= 5 onsets, as in v3)."""
    cell = (d[d['rank'].isin(ranks)].groupby(['mouse', 'rank'])['phase']
            .agg(['mean', 'size']).reset_index())
    cell = cell[cell['size'] >= 5]
    return np.array([np.polyfit(cm['rank'], cm['mean'], 1)[0]
                     for _, cm in cell.groupby('mouse') if len(cm) >= 3])


def fig_c(on):
    """v3's test1b layout (location + spread, native rank windows) with the statistics added.
    v3 computed the per-mouse slopes, printed a raw count, and discarded them -- no test at all."""
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.4),
                             gridspec_kw={'width_ratios': [1.35, 1.35, 1.0]})

    native, sl_native, sl_match = {}, {}, {}
    for j, g in enumerate(['s', 'l']):
        d, ranks = _rank_window(on, g)
        native[g] = ranks
        cell = (d.groupby(['mouse', 'rank'])['phase'].agg(['mean', 'size']).reset_index())
        cell = cell[cell['size'] >= 5]

        # --- top: location (mean +/- SD across trials, per rank) + per-mouse lines ---
        ax = axes[0, j]
        for m, cm in cell.groupby('mouse'):
            ax.plot(cm['rank'], cm['mean'], '-', color=PALETTE[g], alpha=0.22, lw=0.8)
        agg = d.groupby('rank')['phase'].agg(['mean', 'std', 'size'])
        ax.errorbar(agg.index, agg['mean'], yerr=agg['std'], color=PALETTE[g], lw=2.4,
                    marker='o', ms=6, mec='k', mew=0.7, capsize=3, zorder=4,
                    label='mean $\\pm$ SD')
        ax.axhline(1.0, color='k', ls='--', lw=1.2)
        ax.text(ranks[-1], 1.0, ' cue_off', va='bottom', ha='right', fontsize=7)
        ax.set_ylim(0, 1.12)
        ax.set_xticks(ranks)
        ax.set_ylabel('per-cycle phase (ISI / bg_drawn)')
        ax.set_title(f'{GNAME[g]} — location of successive restart attempts', loc='left',
                     fontsize=8.5)
        ax.legend(frameon=False, fontsize=7, loc='lower right')

        # --- bottom: spread (SD of phase, per rank) ---
        ax = axes[1, j]
        ax.plot(agg.index, agg['std'], '-s', color=PALETTE[g], lw=2, ms=6, mec='k', mew=0.6)
        ax.set_ylim(0, 0.42)
        ax.set_xticks(ranks)
        ax.set_xlabel('restart attempt # within trial  (1 = first bg lick)')
        ax.set_ylabel('SD of per-cycle phase')
        ax.set_title(f'{GNAME[g]} — spread across attempts', loc='left', fontsize=8.5)

        sl_native[g] = _slopes(d, ranks)
        sl_match[g] = _slopes(on[on['group'] == g], list(range(1, RANK_MAX + 1)))

    # --- right column: THE STATISTICS (v3 has none) ---
    for i, (sl, lab) in enumerate([
            (sl_native, f"native windows\n(Short 1–{native['s'][-1]}, Long 1–{native['l'][-1]})"),
            (sl_match, f'MATCHED window\n(both groups, ranks 1–{RANK_MAX})')]):
        ax = axes[i, 2]
        for k, g in enumerate(['s', 'l']):
            jit = np.random.RandomState(0).normal(0, 0.06, len(sl[g]))
            ax.scatter(k + jit, sl[g], s=30, color=PALETTE[g], alpha=0.85, edgecolor='k',
                       linewidth=0.4, zorder=3)
            ax.hlines(np.median(sl[g]), k - 0.28, k + 0.28, color='k', lw=2.2, zorder=4)
        ax.axhline(0, color='0.5', ls='--', lw=1)
        ax.set_xticks([0, 1]); ax.set_xticklabels([GNAME['s'], GNAME['l']], fontsize=7.5)
        ax.set_ylabel('slope of phase vs rank\n(per mouse)')
        ws, wl = stats.wilcoxon(sl['s']), stats.wilcoxon(sl['l'])
        mw = stats.mannwhitneyu(sl['s'], sl['l'])
        ax.set_title(f"{lab}\nShort {(sl['s']>0).sum()}/{len(sl['s'])} +ve, p={ws.pvalue:.1e}\n"
                     f"Long {(sl['l']>0).sum()}/{len(sl['l'])} +ve, p={wl.pvalue:.2g}\n"
                     f"between p={mw.pvalue:.1e}", loc='left', fontsize=7)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, 'arg2_C_homing.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)

    print('\n[C] homing — per-mouse slope of phase vs restart rank:')
    for sl, lab in [(sl_native, 'native windows'), (sl_match, f'MATCHED ranks 1-{RANK_MAX}')]:
        print(f'  {lab}:')
        for g in ['s', 'l']:
            print(f"    {GNAME[g]}: {(sl[g]>0).sum()}/{len(sl[g])} positive, mean "
                  f"{sl[g].mean():+.4f}, Wilcoxon p={stats.wilcoxon(sl[g]).pvalue:.2e}")
        print(f"    between: Mann-Whitney p={stats.mannwhitneyu(sl['s'], sl['l']).pvalue:.2e}")
    return sl_match


# ===================================================================== E — re-timing
def fig_e(on):
    """If the mouse INTEGRATES elapsed trial time, the interval it will tolerate should SHRINK
    across successive attempts. If it RE-TIMES from each lick, the inter-bout interval stays flat."""
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    d = on[(on['rank'] >= 2) & (on['rank'] <= RANK_MAX)]     # rank>=2 => a true inter-bout interval
    for g in ['s', 'l']:
        dg = d[d['group'] == g]
        cell = dg.groupby(['mouse', 'rank'])['isi'].median().reset_index()
        for m, cm in cell.groupby('mouse'):
            ax.plot(cm['rank'], cm['isi'], '-', color=PALETTE[g], alpha=0.25, lw=0.8,
                    marker='o', ms=2, mew=0)
        grp = cell.groupby('rank')['isi'].median()
        ax.plot(grp.index, grp.values, '-', color=PALETTE[g], lw=2.4, marker='o', ms=6,
                mec='k', mew=0.7, label=GNAME[g])
        ax.axhline(BG_MEAN[g], color=PALETTE[g], ls='--', lw=1.2)
        ax.text(RANK_MAX, BG_MEAN[g], f'  bg = {BG_MEAN[g]:.0f} s', va='center', fontsize=7,
                color=PALETTE[g])
    ax.set_xlabel('restart attempt within the trial (rank)')
    ax.set_ylabel('inter-bout interval (s, median)')
    ax.set_yscale('log')
    ax.legend(frameon=False, fontsize=7.5, loc='center right')
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, 'arg2_E_retiming.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('\n[E] inter-bout interval (median s) by restart rank:')
    print(d.groupby(['group', 'rank'])['isi'].median().round(2).to_string())


if __name__ == '__main__':
    tr, on = load()
    print(f"[arg2] {len(tr):,} trials, {tr['mouse'].nunique()} mice, {len(on):,} bout onsets")
    fig_a(tr)
    fig_b(on)
    fig_c(on)
    fig_e(on)
    print(f'\nwrote 4 PNGs to {FIGS}')
