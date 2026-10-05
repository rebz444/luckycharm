"""Test 1 (figure2_v3.md) — Is there a censored cue_off-aiming population?  [B existence]

The observation model censors the behavior: a lick BEFORE cue_off restarts the background
and is recorded as a bg restart lick, not a wait. So a population aiming AT cue_off has its
early (undershooting) tail hidden inside the bg restarts; we only see its right tail as small
waits. This test asks whether that censored cue_off-aiming population exists.

AXIS (per Rebekah's call): per-cycle phase = ISI / bg_drawn, where ISI is the time since the
immediately preceding lick (cue_on for the first lick). Because ANY lick resets the background
timer and surviving a full bg_drawn quiet interval IS cue_off, a restart lick necessarily has
phase < 1 -- and phase -> 1 is exactly the censoring boundary:
    phase -> 0  : licked almost immediately  = spillover / impulsive re-lick  (NOT anticipatory)
    phase -> 1  : held ~the full required interval, then fired just before cue_off
                  = anticipatory near-miss of cue_off  (the censored cue_off aim)
This axis is normalized by bg_drawn, so the same thresholds apply to both groups.

  1a  Phase density of restart (bout-onset) licks, split by previous_trial_reward, per group.
      A mode near phase 1 (distinct from the near-0 spillover mode) is the anticipatory signature.
  1b  Within-trial dynamics of successive restart licks (LOCATION homing / SPREAD tightening).
      Lives in its own script: test1b_restart_dynamics.py.
  1c  Per-mouse OLS: time_waited ~ late_count + early_count + prev_reward + bg_length, where
      late_count = # bout onsets with phase > LATE, early_count = # with phase < EARLY.
      B predicts the late_count slope is NEGATIVE (more near-misses of cue_off <-> shorter final
      wait). Run on (i) all non-miss trials (good trials enter with counts 0) and (ii) bad only.
      NOTE: this slope is outlier-driven and does NOT survive the bg_repeats cap -- dropped.
  1d  Aim reconstruction, using the LAST LATE restart lick per trial (final anticipatory approach,
      one per trial). cue_off-relative: pool {ISI - bg_drawn = (phase-1)*bg_drawn} with
      {time_waited for decision licks}; a cue_off-aiming population makes a peak at 0 (censored
      near-misses just below 0 + short waits just above). cue_on-absolute: pool {trial_time of the
      last late restart} with {time_waited_since_cue_on of decisions}; peak near mean BG (= cue_off).

Verdict: B if 1a/1d show a cue_off (phase-1 / bg-mean) peak (1c dropped as outlier-driven);
A/C if late restarts are absent/uniform.

This script computes 1a, 1c, 1d; 1b is test1b_restart_dynamics.py.
Outputs (PNG only + tables + note) under figures/fig2_v3/ and results/fig2_v3/.
Run:  python analysis/fig2_v3/test1_censored_cueoff.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common_v3 as V
import diptest
import statsmodels.api as sm
from scipy.stats import wilcoxon, binomtest
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

BOUT_GAP = 0.25       # s; licks within this of the previous lick are one 6 Hz burst (1 attempt)
EARLY = 0.2           # phase < EARLY  = spillover / impulsive
LATE = 0.6            # phase > LATE   = anticipatory near-miss of cue_off
BG_RANGE = {'s': (0.8, 1.2), 'l': (4.0, 6.0)}   # drawn BG range (+/-20% of mean); cue_off jitter
BG_REPEAT_CAP = {'s': 7, 'l': 15}   # committed cutoff (anchors.py); drops crazy-restart outliers (~6-7%)
EVENT_COLS = ['session_trial_num', 'state', 'value', 'key', 'trial_time']
BOUTS_CACHE = os.path.join(V.RESULTS_V3, 'test1_bg_bouts.csv')

TRIAL_COLS = ['dir', 'mouse', 'group', 'session', 'session_trial_num',
              'bg_drawn', 'bg_length', 'bg_repeats', 'good_trial', 'miss_trial',
              'time_waited', 'time_waited_since_cue_on', 'previous_trial_reward']


# =============================================================================
# Collection — one row per background LICK (with ISI + trial_time), cached.
# ISI is stored raw so BOUT_GAP / thresholds stay free knobs downstream.
# =============================================================================

def collect_bg_licks(dirs):
    rows = []
    for i, d in enumerate(dirs):
        path = V.events_path(d)
        if not os.path.exists(path):
            continue
        ev = pd.read_csv(path, usecols=EVENT_COLS)
        bg = ev[(ev['key'] == 'lick') & (ev['value'] == 1) & (ev['state'] == 'in_background')]
        for tnum, g in bg.groupby('session_trial_num'):
            t = np.sort(g['trial_time'].values.astype(float))
            if t.size == 0:
                continue
            isi = np.diff(t, prepend=0.0)          # isi[0] = trial_time from cue_on
            for k in range(t.size):
                rows.append((d, int(tnum), k, float(t[k]), float(isi[k])))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(dirs)} sessions")
    return pd.DataFrame(rows, columns=['dir', 'session_trial_num', 'lick_idx',
                                       'trial_time', 'isi'])


def load_bouts(trials):
    """Load (or build) the bg-lick table and reduce to bout onsets with per-cycle phase."""
    if os.path.exists(BOUTS_CACHE):
        print(f"  using cached {BOUTS_CACHE}")
        licks = pd.read_csv(BOUTS_CACHE)
    else:
        print(f"  collecting bg licks from {trials['dir'].nunique()} sessions ...")
        licks = collect_bg_licks(trials['dir'].unique())
        licks.to_csv(BOUTS_CACHE, index=False)
        print(f"  cached -> {BOUTS_CACHE} ({len(licks):,} bg licks)")
    licks['session_trial_num'] = licks['session_trial_num'].astype(int)

    # bout onset = first lick of the trial OR a lick whose ISI exceeds BOUT_GAP
    licks['is_onset'] = (licks['lick_idx'] == 0) | (licks['isi'] > BOUT_GAP)
    onsets = licks[licks['is_onset']].merge(
        trials[TRIAL_COLS], on=['dir', 'session_trial_num'], how='inner')
    onsets['phase'] = onsets['isi'] / onsets['bg_drawn']
    onsets['prev_rew'] = np.where(onsets['previous_trial_reward'] > 0, 'rewarded', 'omission')
    return licks, onsets


# =============================================================================
# 1a — per-cycle phase density of restart bout onsets
# =============================================================================

def _dip_p(x, seed=V.RANDOM_SEED):
    """Hartigan dip test p, capping N at 72000 (diptest's precomputed-table limit)."""
    x = np.asarray(x, float)
    if x.size < 30:
        return np.nan
    if x.size > 72000:
        x = np.random.default_rng(seed).choice(x, 72000, replace=False)
    return diptest.diptest(x)[1]


def test_1a(onsets, fig):
    print("\n=== 1a — per-cycle phase (ISI / bg_drawn) of restart bout onsets ===")
    axes = fig.subplots(1, 2)
    summary = {}
    for j, g in enumerate(V.GROUP_ORDER):
        ax = axes[j]
        sg = onsets[onsets['group'] == g]
        ph_all = sg['phase'].clip(0, 1).dropna().values
        frac_late = np.mean(ph_all > LATE)
        frac_early = np.mean(ph_all < EARLY)

        # per-mouse: multimodality (dip) + outcome-modulated late/early fractions
        pm = []
        for m, dm in sg.groupby('mouse'):
            ph = dm['phase'].clip(0, 1).dropna().values
            if len(ph) < 100:
                continue
            rew = dm.loc[dm['prev_rew'] == 'rewarded', 'phase'].clip(0, 1)
            omi = dm.loc[dm['prev_rew'] == 'omission', 'phase'].clip(0, 1)
            pm.append(dict(mouse=m,
                           dip_p=_dip_p(ph),
                           frac_late=np.mean(ph > LATE),
                           late_rew=np.mean(rew > LATE) if len(rew) else np.nan,
                           late_omi=np.mean(omi > LATE) if len(omi) else np.nan,
                           early_rew=np.mean(rew < EARLY) if len(rew) else np.nan,
                           early_omi=np.mean(omi < EARLY) if len(omi) else np.nan))
        pm = pd.DataFrame(pm)
        n_dip = int((pm['dip_p'] < 0.05).sum())
        # anticipation stronger after omission?  spillover stronger after reward?
        p_late = wilcoxon(pm['late_omi'], pm['late_rew'])[1] if len(pm) >= 5 else np.nan
        p_early = wilcoxon(pm['early_rew'], pm['early_omi'])[1] if len(pm) >= 5 else np.nan
        summary[g] = dict(n=len(ph_all), n_mice=len(pm), n_dip=n_dip,
                          frac_late=frac_late, frac_early=frac_early,
                          late_omi=pm['late_omi'].mean(), late_rew=pm['late_rew'].mean(),
                          p_late_omi_gt_rew=p_late, p_early_rew_gt_omi=p_early, pm=pm)

        for oc, col in [('rewarded', '#2c7fb8'), ('omission', '#d95f0e')]:
            v = sg.loc[sg['prev_rew'] == oc, 'phase'].clip(0, 1).dropna()
            ax.hist(v, bins=40, range=(0, 1), density=True, histtype='step', lw=2,
                    color=col, label=f'after {oc} (n={len(v):,})')
        ax.axvspan(0, EARLY, color='gray', alpha=0.10)
        ax.axvspan(LATE, 1, color=V.PALETTE[g], alpha=0.12)
        ax.axvline(1.0, color='k', ls='--', lw=1.2)
        ax.text(0.99, ax.get_ylim()[1] * 0.02, 'cue_off\n(censoring bound)', ha='right',
                va='bottom', fontsize=6.5)
        V.despine(ax)
        ax.set_xlim(0, 1.02)
        ax.set_xlabel('per-cycle phase  (ISI / bg_drawn)')
        ax.set_ylabel('density')
        ax.set_title(f"{V.GROUP_LABELS[g]} — restart-lick phase\n"
                     f"late(>{LATE})={frac_late:.0%}  early(<{EARLY})={frac_early:.0%}  "
                     f"multimodal {n_dip}/{len(pm)} mice")
        ax.legend(fontsize=7, loc='upper center')
        print(f"  {V.GROUP_LABELS[g]}: n={len(ph_all):,}  frac late(>{LATE})={frac_late:.1%}  "
              f"frac early(<{EARLY})={frac_early:.1%}  dip-significant {n_dip}/{len(pm)} mice")
        print(f"      late after omission {pm['late_omi'].mean():.1%} vs reward "
              f"{pm['late_rew'].mean():.1%} (p={p_late:.1e}); "
              f"early after reward {pm['early_rew'].mean():.1%} vs omission "
              f"{pm['early_omi'].mean():.1%} (p={p_early:.1e})")
    return summary


# =============================================================================
# 1c — per-mouse regression of the wait on the anticipatory-restart count
# =============================================================================

def _trial_counts(onsets, trials):
    """Per-trial late/early bout-onset counts, merged onto the trial table."""
    onsets = onsets.copy()
    onsets['is_late'] = onsets['phase'] > LATE
    onsets['is_early'] = onsets['phase'] < EARLY
    cnt = (onsets.groupby(['dir', 'session_trial_num'])[['is_late', 'is_early']]
           .sum().rename(columns={'is_late': 'late_count', 'is_early': 'early_count'}))
    t = trials.merge(cnt, on=['dir', 'session_trial_num'], how='left')
    t[['late_count', 'early_count']] = t[['late_count', 'early_count']].fillna(0)
    t['prev_rew'] = (t['previous_trial_reward'] > 0).astype(float)
    return t


def _per_mouse_ols(t):
    """Per-mouse OLS time_waited ~ late_count + early_count + prev_rew + bg_length.
    Returns per-mouse late_count coefficient (raw + standardized), p, n."""
    rows = []
    for (g, m), d in t.groupby(['group', 'mouse']):
        d = d.dropna(subset=['time_waited', 'late_count', 'early_count',
                             'prev_rew', 'bg_length'])
        if len(d) < 30 or d['late_count'].std() == 0:
            rows.append(dict(mouse=m, group=g, beta=np.nan, beta_std=np.nan,
                             p=np.nan, n=len(d)))
            continue
        X = d[['late_count', 'early_count', 'prev_rew', 'bg_length']].astype(float)
        X = sm.add_constant(X)
        res = sm.OLS(d['time_waited'].astype(float).values, X.values).fit()
        beta = res.params[1]                       # late_count
        beta_std = beta * d['late_count'].std() / d['time_waited'].std()
        rows.append(dict(mouse=m, group=g, beta=beta, beta_std=beta_std,
                         p=res.pvalues[1], n=len(d)))
    return pd.DataFrame(rows)


def test_1c(onsets, trials, fig):
    print("\n=== 1c — per-mouse: time_waited ~ late_count + early_count + prev_rew + bg_length ===")
    counts = _trial_counts(onsets, trials)
    nonmiss = counts[~counts['miss_trial'].astype(bool)].copy()
    bad = nonmiss[~nonmiss['good_trial'].astype(bool)].copy()
    out = {}
    axes = fig.subplots(1, 2)
    for ax, (name, tset) in zip(axes, [('all non-miss', nonmiss), ('bad only', bad)]):
        pm = _per_mouse_ols(tset)
        valid = pm.dropna(subset=['beta'])
        n_neg = int((valid['beta'] < 0).sum())
        n_sig_neg = int(((valid['beta'] < 0) & (valid['p'] < 0.05)).sum())
        med = valid['beta'].median()
        # per-group unanimity (the real signal — pooled masks a group split)
        grp = {}
        for g in V.GROUP_ORDER:
            s = valid[valid['group'] == g]
            gneg = int((s['beta'] < 0).sum())
            pbin = binomtest(gneg, len(s)).pvalue if len(s) else np.nan
            grp[g] = dict(n=len(s), n_neg=gneg, median=s['beta'].median(), p_sign=pbin)
        out[name] = dict(n=len(valid), n_neg=n_neg, n_sig_neg=n_sig_neg, median_beta=med,
                         grp=grp, table=pm)
        print(f"  [{name}] pooled {n_neg}/{len(valid)} mice negative "
              f"(median {med:.3f} s/restart) — but split by group:")
        for g in V.GROUP_ORDER:
            d = grp[g]
            print(f"      {V.GROUP_LABELS[g]}: {d['n_neg']}/{d['n']} negative "
                  f"(median {d['median']:.3f} s/restart, sign-test p={d['p_sign']:.2g})")
        rng = np.random.default_rng(V.RANDOM_SEED)
        for g in V.GROUP_ORDER:
            s = valid[valid['group'] == g]
            x = V.GROUP_ORDER.index(g) + (rng.random(len(s)) - 0.5) * 0.18
            ax.scatter(x, s['beta'], color=V.PALETTE[g], alpha=0.75, s=30,
                       label=f'{V.GROUP_LABELS[g]}: {grp[g]["n_neg"]}/{grp[g]["n"]} neg '
                             f'(med {grp[g]["median"]:.2f})')
        ax.axhline(0, color='k', lw=1)
        ax.set_xticks([0, 1]); ax.set_xticklabels([V.GROUP_LABELS[g] for g in V.GROUP_ORDER])
        ax.set_ylabel('late_count slope on time_waited (s / restart)')
        ax.set_title(f'1c — {name}  (B predicts < 0)')
        ax.legend(fontsize=7)
        V.despine(ax)
    return out


# =============================================================================
# 1d — aim reconstruction
# =============================================================================

def _density_peaks(x, lo, hi, binw, sigma_bins=1.5, min_prom_frac=0.015, min_dist_s=0.3):
    """Modes of a lightly-smoothed density of x over [lo, hi). Returns (peak_x, curve_x, curve_y)."""
    x = np.asarray(x, float)
    x = x[(x >= lo) & (x < hi)]
    edges = np.arange(lo, hi + binw, binw)
    ctr = 0.5 * (edges[:-1] + edges[1:])
    sm = gaussian_filter1d(np.histogram(x, bins=edges, density=True)[0], sigma_bins)
    pk, _ = find_peaks(sm, prominence=min_prom_frac * sm.max(),
                       distance=max(1, int(min_dist_s / binw)))
    return ctr[np.sort(pk)], ctr, sm


def _mark_peaks(ax, peak_x, curve_x, curve_y, color, dy=1.06):
    for px in peak_x:
        py = curve_y[np.argmin(np.abs(curve_x - px))]
        ax.plot([px], [py], 'v', color=color, ms=6, mec='k', mew=0.4, zorder=5)
        ax.annotate(f'{px:.2f}s', (px, py), (px, py * dy), ha='center', va='bottom',
                    fontsize=6.5, color=color, fontweight='bold')


def test_1d(onsets, trials, fig):
    print("\n=== 1d — aim reconstruction (LAST LATE restart lick per trial) ===")
    axes = fig.subplots(1, 2)
    nonmiss = trials[~trials['miss_trial'].astype(bool)]
    # one restart lick per trial = the LAST LATE (phase > LATE) bout onset = the trial's closest
    # anticipatory approach to cue_off (only trials with >=1 late restart contribute)
    last = (onsets[onsets['phase'] > LATE].sort_values('trial_time')
            .groupby(['dir', 'session_trial_num']).tail(1))

    # --- (i) cue_off-relative: last restart (aim = ISI - bg_drawn) + decisions (time_waited) ---
    ax = axes[0]
    for g in V.GROUP_ORDER:
        lg = last[last['group'] == g]
        restart_aim = (lg['isi'] - lg['bg_drawn']).values           # last approach -> in (-bg_drawn, 0)
        dec_aim = nonmiss.loc[nonmiss['group'] == g, 'time_waited'].dropna().values
        aim = np.concatenate([restart_aim, dec_aim])
        lo = -V.BG_MEAN_S[g] * 1.5
        aim = aim[(aim > lo) & (aim < 8)]
        ax.hist(aim, bins=80, density=True, histtype='step', lw=2, color=V.PALETTE[g],
                label=f'{V.GROUP_LABELS[g]} (last late restart/trial n={len(restart_aim):,})')
        peak_x, cx, cy = _density_peaks(aim, lo, 8, binw=0.1)
        _mark_peaks(ax, peak_x, cx, cy, V.PALETTE[g])
        print(f"  1d(i) {V.GROUP_LABELS[g]} (last late restart): peaks at {np.round(peak_x, 2)} s")
    ax.axvline(0, color='k', ls='--', lw=1.4, label='cue_off (aim = 0)')
    ax.set_xlim(-3, 8)
    ax.set_xlabel('reconstructed aim relative to cue_off (s)\n'
                  '[last late restart: ISI - bg_drawn  |  decisions: time_waited]')
    ax.set_ylabel('density')
    ax.set_title('1d(i) — cue_off-relative (last late restart/trial + decisions)')
    ax.legend(fontsize=7); V.despine(ax)

    # --- (ii) cue_on-absolute: last restart trial_time + decision cue_on wait ---
    ax = axes[1]
    for g in V.GROUP_ORDER:
        lg = last[last['group'] == g]
        restart_t = lg['trial_time'].values
        dec_t = nonmiss.loc[nonmiss['group'] == g, 'time_waited_since_cue_on'].dropna().values
        pooled = np.concatenate([restart_t, dec_t])
        hi = V.BG_MEAN_S[g] * 4
        pooled = pooled[(pooled > 0) & (pooled < hi)]
        ax.hist(pooled, bins=80, density=True, histtype='step', lw=2, color=V.PALETTE[g],
                label=f'{V.GROUP_LABELS[g]} (last late restart/trial n={len(restart_t):,})')
        # drawn BG range = where the true (jittered) cue_off actually lands
        ax.axvspan(*BG_RANGE[g], color=V.PALETTE[g], alpha=0.12)
        ax.axvline(V.BG_MEAN_S[g], color=V.PALETTE[g], ls=':', lw=1.4)
        binw = 0.06 if g == 's' else 0.2
        peak_x, cx, cy = _density_peaks(pooled, 0, hi, binw=binw)
        _mark_peaks(ax, peak_x, cx, cy, V.PALETTE[g])
        print(f"  1d(ii) {V.GROUP_LABELS[g]}: peaks at {np.round(peak_x, 2)} s "
              f"(shade = drawn range {BG_RANGE[g]}, cue_off ~ {V.BG_MEAN_S[g]}s)")
    ax.set_xlabel('time from cue_on (s)\n[last late restart/trial + decision licks; shade = drawn BG range]')
    ax.set_ylabel('density')
    ax.set_title('1d(ii) — cue_on-absolute (peak at bg-mean = cue_off?)')
    ax.legend(fontsize=7); V.despine(ax)


# =============================================================================
# Outlier removal (crazy-restart trials) + before/after comparison
# =============================================================================

def apply_outlier_cap(trials, onsets, caps):
    """Drop trials (and their onsets) whose bg_repeats exceeds the per-group cap."""
    tr = trials[trials['bg_repeats'] <= trials['group'].map(caps)].copy()
    on = onsets[onsets['bg_repeats'] <= onsets['group'].map(caps)].copy()
    return tr, on


def _headline(trials, onsets):
    """Compact headline stats for the uncapped-vs-capped comparison (no plotting)."""
    h = {}
    for g in V.GROUP_ORDER:
        ph = onsets.loc[onsets['group'] == g, 'phase'].clip(0, 1)
        h[g] = dict(late=np.mean(ph > LATE), early=np.mean(ph < EARLY), n_onsets=len(ph))
    counts = _trial_counts(onsets, trials)
    nonmiss = counts[~counts['miss_trial'].astype(bool)]
    pm = _per_mouse_ols(nonmiss).dropna(subset=['beta'])
    for g in V.GROUP_ORDER:
        s = pm[pm['group'] == g]
        h[g]['nneg'] = f"{int((s['beta'] < 0).sum())}/{len(s)}"
        h[g]['med_beta'] = s['beta'].median()
    return h


def main():
    V.apply_style()
    trials_all = pd.read_csv(V.TRIALS_PATH, usecols=TRIAL_COLS)
    trials_all['session_trial_num'] = trials_all['session_trial_num'].astype(int)
    trials_all = V.SESSION_SETS['last_third'](trials_all)
    print(f"[test1] last-1/3: {len(trials_all):,} trials, {trials_all['mouse'].nunique()} mice, "
          f"{trials_all['dir'].nunique()} sessions")

    _, onsets_all = load_bouts(trials_all)

    # --- outlier removal: drop crazy-restart trials (committed bg_repeats cutoff) ---
    caps = BG_REPEAT_CAP
    trials, onsets = apply_outlier_cap(trials_all, onsets_all, caps)
    bad_all = trials_all[(~trials_all['good_trial'].astype(bool)) & (~trials_all['miss_trial'].astype(bool))]
    bad_cap = trials[(~trials['good_trial'].astype(bool)) & (~trials['miss_trial'].astype(bool))]
    print(f"[test1] OUTLIER CAP (committed): bg_repeats <= {caps}; "
          f"bad trials {len(bad_all):,} -> {len(bad_cap):,} "
          f"({100*(1-len(bad_cap)/len(bad_all)):.1f}% dropped); "
          f"onsets {len(onsets_all):,} -> {len(onsets):,}")

    # --- uncapped vs capped comparison of headline numbers ---
    hu, hc = _headline(trials_all, onsets_all), _headline(trials, onsets)
    print("\n=== uncapped -> capped comparison ===")
    print(f"  {'group':10s} {'late%':>14s} {'early%':>14s} {'1c n_neg (all)':>20s}")
    for g in V.GROUP_ORDER:
        print(f"  {V.GROUP_LABELS[g]:10s} "
              f"{hu[g]['late']*100:5.1f} -> {hc[g]['late']*100:5.1f}   "
              f"{hu[g]['early']*100:5.1f} -> {hc[g]['early']*100:5.1f}   "
              f"{hu[g]['nneg']:>8s} -> {hc[g]['nneg']:>8s}")
    print(f"[test1] {len(onsets):,} restart bout onsets on "
          f"{onsets[['dir','session_trial_num']].drop_duplicates().shape[0]:,} bad trials (capped)")

    # 1a = phase density (this script). 1b = restart dynamics (test1b_restart_dynamics.py).
    fig1a = plt.figure(figsize=(11, 4.2))
    s1a = test_1a(onsets, fig1a)
    V.savefig(fig1a, 'test1a_phase_density'); plt.close(fig1a)

    # 1c = wait ~ late-count regression
    fig1c = plt.figure(figsize=(10, 4.4))
    s1c = test_1c(onsets, trials, fig1c)
    V.savefig(fig1c, 'test1c_wait_vs_latecount'); plt.close(fig1c)
    for name, r in s1c.items():
        r['table'].to_csv(os.path.join(
            V.RESULTS_V3, f"test1c_slopes_{name.replace(' ', '_')}.csv"), index=False)

    # 1d = aim reconstruction (last late restart per trial)
    fig1d = plt.figure(figsize=(12, 4.4))
    test_1d(onsets, trials, fig1d)
    V.savefig(fig1d, 'test1d_aim_reconstruction'); plt.close(fig1d)

    # ---- verdict note ----
    lines = ['Test 1 — censored cue_off-aiming population (B existence)',
             f'Outlier cap: dropped crazy-restart trials with bg_repeats > committed cutoff '
             f'{caps} ({100*(1-len(bad_cap)/len(bad_all)):.1f}% of bad trials).',
             'Robustness to the cap: 1a and 1d UNCHANGED (anticipatory mode + outcome '
             'modulation survive/strengthen; peaks the same). 1c DOES NOT survive: the Long '
             'negative wait~late-count slope was outlier-driven (uncapped 14/17 neg, p=.013 '
             '-> capped 9/17, median ~0, p=1). Drop 1c as evidence; existence rests on 1a+1d.',
             'Sub-tests: 1a phase density | 1b restart dynamics (test1b_restart_dynamics.py) | '
             '1c wait~late-count regression | 1d aim reconstruction.',
             'Headline: the censored cue_off-aiming population is a LONG-BG phenomenon; '
             'Short restart licks look impulsive/spread, not censored cue_off aims.', '']
    for g in V.GROUP_ORDER:
        d = s1a[g]
        lines.append(f"1a {V.GROUP_LABELS[g]}: {d['frac_late']:.0%} anticipatory (phase>{LATE}), "
                     f"{d['frac_early']:.0%} spillover (<{EARLY}); multimodal {d['n_dip']}/"
                     f"{d['n_mice']} mice; late after omission {d['late_omi']:.0%} vs reward "
                     f"{d['late_rew']:.0%} (p={d['p_late_omi_gt_rew']:.1e})")
    lines.append("1b [dynamics; test1b_restart_dynamics.py]: successive restart licks HOME "
                 "toward cue_off in Short (mean phase 0.37->0.66; +ve slope 14/14 mice) but NOT "
                 "Long (4/17; flat/declining). Spread narrows in both (partly selection + "
                 "phase-1 cap artifact). So Short's restarts are cue_off-DIRECTED via online "
                 "correction, even though its pooled phase (1a) looks impulsive.")
    for name, r in s1c.items():
        gg = r['grp']
        lines.append(f"1c [{name}]: pooled {r['n_neg']}/{r['n']} neg (median "
                     f"{r['median_beta']:.3f}); Short {gg['s']['n_neg']}/{gg['s']['n']} neg "
                     f"(med {gg['s']['median']:.2f}), Long {gg['l']['n_neg']}/{gg['l']['n']} neg "
                     f"(med {gg['l']['median']:.2f}, sign p={gg['l']['p_sign']:.2g})")
    lines += ['',
              'Verdict: Long BG SUPPORTS B on the EXISTENCE evidence that survives outliers — '
              'a phase->1 anticipatory mode (bigger after omission; all 17 mice multimodal, 1a) '
              'and a cue_off-straddling reconstruction (1d, peak ~0.85 s). The 1c wait-gradient '
              'does NOT survive and is dropped.',
              'Short BG does NOT support B on 1a/1d — restart phase is spread (no phase->1 mode), '
              'no anticipation-by-outcome modulation, and 1c slope is POSITIVE (more late restarts '
              '-> LONGER wait). BUT 1b shows Short DOES correct toward cue_off within a trial. Net: '
              'Short undershoot is unlikely to be simple censoring/dilution; leans A/C with a '
              'within-trial homing wrinkle. This inverts the memo prior.',
              'Hand to Test 3: locate Short clean-timed target (A vs B for the group gap).']
    V.write_note('test1_censored_cueoff', lines)


if __name__ == '__main__':
    main()
