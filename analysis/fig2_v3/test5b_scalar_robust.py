"""Test 5b — Robustness of the scalar test to the lapse tail: is the CLOCK CV < 1 once lapses go?

Test 5 found scalar FORM (SD proportional to mean, CV flat) but CV ~ 1.1-1.3 -- the memoryless
level. That raw CV is inflated by a heavy right tail (occasional very long waits = lapses). Here
we recompute the per-cell dispersion with TAIL-ROBUST estimators and ask two things per estimator:
  (1) LEVEL: does the CV drop below 1 (a tighter core clock) or stay ~1 (genuinely memoryless-ish)?
  (2) FORM: is scale-invariance preserved (robust SD ~ mean through origin; robust CV flat vs mean;
      log-SD constant across conditions = multiplicative scale-invariance)?

Estimators (per cell, on the interval values):
  raw      SD/mean
  trim10   drop the top 10% longest waits, then SD_tr/mean_tr
  trim20   drop the top 20%
  MAD      robust: 1.4826*MAD/median   (Gaussian-consistent, very tail-insensitive)
  log      sigma_log = SD(log interval); reported as CV_log = sqrt(exp(sigma_log^2)-1)

Same design/data as Test 5 (state x prev-outcome x reward-context tertile; NO floor (wait>0); >=50/cell;
cue_off frame; TIMED cells = the clean clock test). Per-mouse then aggregate.

Run:  python analysis/fig2_v3/test5b_scalar_robust.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress, wilcoxon

import common_v3 as V

CTX_COL = 'reward_rate_past_1min_in_block'
FRAME_COL = 'time_waited'      # cue_off frame (primary)
FLOOR = 0.0            # NO floor (only wait > 0); a hard floor left-truncates -> biases SD/CV
MIN_CELL = 50
MIN_CELLS_FIT = 4
LABEL_KEYS = ['mouse', 'dir', 'block_num', 'session_trial_num']
ESTIMATORS = ['raw', 'trim10', 'trim20', 'MAD', 'log']


def load():
    cols = ['mouse', 'group', 'session', 'dir', 'block_num', 'session_trial_num',
            'good_trial', 'miss_trial', 'previous_trial_reward', CTX_COL, FRAME_COL]
    df = V.C.drop_stall_trials(V.TRIALS_PATH, cols)   # task-program stall trials out
    df['session_trial_num'] = df['session_trial_num'].astype(int)
    df = V.SESSION_SETS['last_third'](df)
    df = df[(~df['miss_trial'].astype(bool)) & (df['good_trial'].astype(bool)) & (df[FRAME_COL] > FLOOR)]
    lab = pd.read_csv(os.path.join(V.A.RESULTS_DIR, 'trial_modes_k2_alltrials.csv'),
                      usecols=LABEL_KEYS + ['mode'])
    lab['session_trial_num'] = lab['session_trial_num'].astype(int)
    df = df.merge(lab.rename(columns={'mode': 'state'}), on=LABEL_KEYS, how='inner')
    react = int(df.groupby('state')['time_waited'].mean().idxmin())
    df = df[df['state'] != react].copy()                  # TIMED cells only = the clean clock test
    df['oc'] = np.where(df['previous_trial_reward'] > 0, 'rew', 'omi')
    df['ctx'] = df.groupby('mouse')[CTX_COL].transform(
        lambda s: pd.qcut(s.rank(method='first'), 3, labels=['lo', 'mid', 'hi']))
    return df


def cell_disp(x):
    """All dispersion estimators for one cell's interval values -> dict of (loc, scale, cv)."""
    x = np.sort(np.asarray(x, float))
    n = x.size
    out = {'n': n, 'mean': x.mean(), 'sd': x.std(ddof=1), 'median': np.median(x)}
    out['cv_raw'] = out['sd'] / out['mean']
    for tag, frac in [('trim10', 0.10), ('trim20', 0.20)]:
        xt = x[:max(2, int(np.ceil(n * (1 - frac))))]     # drop the top frac (longest waits)
        out[f'mean_{tag}'] = xt.mean()
        out[f'cv_{tag}'] = xt.std(ddof=1) / xt.mean()
    mad = np.median(np.abs(x - out['median']))
    out['cv_MAD'] = (1.4826 * mad) / out['median']
    slog = np.log(x).std(ddof=1)
    out['sigma_log'] = slog
    out['cv_log'] = np.sqrt(np.expm1(slog ** 2))          # CV of a lognormal with that log-SD
    return out


def build_cells(df):
    rows = []
    for keys, g in df.groupby(['mouse', 'group', 'oc', 'ctx'], observed=True):
        if len(g) < MIN_CELL:
            continue
        d = cell_disp(g[FRAME_COL].values)
        rows.append(dict(mouse=keys[0], group=keys[1], oc=keys[2], ctx=keys[3], **d))
    return pd.DataFrame(rows)


def main():
    V.apply_style()
    df = load()
    cells = build_cells(df)
    cells.to_csv(os.path.join(V.RESULTS_V3, 'test5b_robust_cells.csv'), index=False)
    print(f"[test5b] timed cells only: {len(cells)} cells, {cells['mouse'].nunique()} mice")

    # per-mouse median cell CV per estimator; and robust-SD-vs-mean scale-invariance (MAD & trim10)
    cv_cols = {'raw': 'cv_raw', 'trim10': 'cv_trim10', 'trim20': 'cv_trim20',
               'MAD': 'cv_MAD', 'log': 'cv_log'}
    pm = (cells.groupby(['mouse', 'group'])
          .agg(**{f'cv_{e}': (c, 'median') for e, c in cv_cols.items()},
               n_cells=('n', 'size'),
               logslope=('sigma_log', lambda s: np.nan)).reset_index())
    # per-mouse: is robust SD scalar (through origin) & CV flat? use MAD-scale and trim10
    fit_rows = []
    for (mouse, grp), s in cells.groupby(['mouse', 'group']):
        if len(s) < MIN_CELLS_FIT:
            continue
        rec = dict(mouse=mouse, group=grp)
        # MAD robust: sd_mad = cv_MAD*median ; regress on median
        sd_mad = s['cv_MAD'] * s['median']
        rec['b_MAD'] = np.sum(s['median'] * sd_mad) / np.sum(s['median'] ** 2)
        rec['cvslope_MAD'] = linregress(s['median'], s['cv_MAD']).slope
        # trim10: sd_tr = cv_trim10*mean_trim10
        sd_tr = s['cv_trim10'] * s['mean_trim10']
        rec['b_trim10'] = np.sum(s['mean_trim10'] * sd_tr) / np.sum(s['mean_trim10'] ** 2)
        rec['cvslope_trim10'] = linregress(s['mean_trim10'], s['cv_trim10']).slope
        # log scale-invariance: is sigma_log flat vs log-mean?
        rec['logsd_slope'] = linregress(np.log(s['mean']), s['sigma_log']).slope
        rec['sigma_log_med'] = s['sigma_log'].median()
        fit_rows.append(rec)
    fits = pd.DataFrame(fit_rows)
    pm = pm.merge(fits, on=['mouse', 'group'], how='left')
    pm.to_csv(os.path.join(V.RESULTS_V3, 'test5b_robust_fits.csv'), index=False)

    print("\n=== CLOCK CV by estimator (per-mouse median cell CV; timed, cue_off) ===")
    note = ['Test 5b — is the clock CV < 1 once lapses are removed? (tail-robust dispersion).',
            'Timed cells only (clean clock), cue_off frame. Per-mouse median cell CV per estimator; '
            'aggregate = median across mice.', '']
    for g in V.GROUP_ORDER:
        s = pm[pm['group'] == g]
        line = f"  {V.GROUP_LABELS[g]}: " + "  ".join(
            f"{e}={s[f'cv_{e}'].median():.2f}" for e in ESTIMATORS)
        print(line)
        note.append(f"{V.GROUP_LABELS[g]} median cell CV: " +
                    ", ".join(f"{e} {s[f'cv_{e}'].median():.2f}" for e in ESTIMATORS) +
                    f"; median sigma_log {s['sigma_log_med'].median():.2f}")
    print("\n=== scale-invariance preserved under robust SD? (per-mouse) ===")
    for g in V.GROUP_ORDER:
        s = pm[pm['group'] == g]
        p_mad = wilcoxon(s['cvslope_MAD'].dropna())[1] if s['cvslope_MAD'].notna().sum() >= 5 else np.nan
        p_log = wilcoxon(s['logsd_slope'].dropna())[1] if s['logsd_slope'].notna().sum() >= 5 else np.nan
        print(f"  {V.GROUP_LABELS[g]}: MAD Weber b {s['b_MAD'].median():.2f}, CV-vs-mean slope "
              f"{s['cvslope_MAD'].median():+.3f} (p={p_mad:.1e}); log-SD-vs-logmean slope "
              f"{s['logsd_slope'].median():+.3f} (p={p_log:.1e})")
        note.append(f"{V.GROUP_LABELS[g]}: MAD Weber b {s['b_MAD'].median():.2f}, robust CV-vs-mean "
                    f"slope {s['cvslope_MAD'].median():+.3f} (p={p_mad:.1e}); log-SD flat-vs-logmean "
                    f"slope {s['logsd_slope'].median():+.3f} (p={p_log:.1e})")

    # ---- figure ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    rng = np.random.default_rng(V.RANDOM_SEED)
    # A: CV by estimator
    ax = axes[0]
    for xi, e in enumerate(ESTIMATORS):
        for g in V.GROUP_ORDER:
            s = pm[pm['group'] == g][f'cv_{e}']
            off = -0.16 if g == 's' else 0.16
            x = xi + off + (rng.random(len(s)) - 0.5) * 0.14
            ax.scatter(x, s, color=V.PALETTE[g], alpha=0.7, s=22)
            ax.plot([xi + off - 0.12, xi + off + 0.12], [s.median()] * 2, color='k', lw=2)
    ax.axhline(1.0, color='red', ls='--', lw=1.4, label='CV=1 (memoryless)')
    ax.axhspan(0.2, 0.5, color='green', alpha=0.12, label='tight-clock band')
    ax.set_xticks(range(len(ESTIMATORS))); ax.set_xticklabels(ESTIMATORS)
    ax.set_ylabel('per-mouse median cell CV'); ax.set_ylim(0, 1.6)
    ax.set_title('CV level as the lapse tail is removed (timed cells)')
    ax.legend(fontsize=7); V.despine(ax)
    # B: robust (MAD) SD vs mean — still scalar?
    ax = axes[1]
    for g in V.GROUP_ORDER:
        s = cells[cells['group'] == g]
        sd_mad = s['cv_MAD'] * s['median']
        ax.scatter(s['median'], sd_mad, color=V.PALETTE[g], alpha=0.5, s=18)
        b = np.sum(s['median'] * sd_mad) / np.sum(s['median'] ** 2)
        xs = np.linspace(s['median'].min(), s['median'].max(), 30)
        ax.plot(xs, b * xs, color=V.PALETTE[g], lw=2.2, label=f'{V.GROUP_LABELS[g]} b={b:.2f}')
    ax.set_xlabel('cell median interval (s)'); ax.set_ylabel('robust SD = 1.4826·MAD (s)')
    ax.set_title('robust SD vs median — scale-invariance preserved?')
    ax.legend(fontsize=7); V.despine(ax)
    # C: sigma_log vs log-mean — flat = multiplicative scale-invariance
    ax = axes[2]
    for g in V.GROUP_ORDER:
        s = cells[cells['group'] == g]
        ax.scatter(np.log(s['mean']), s['sigma_log'], color=V.PALETTE[g], alpha=0.5, s=18)
        lr = linregress(np.log(s['mean']), s['sigma_log'])
        xs = np.linspace(np.log(s['mean']).min(), np.log(s['mean']).max(), 30)
        ax.plot(xs, lr.intercept + lr.slope * xs, color=V.PALETTE[g], lw=2.2,
                label=f'{V.GROUP_LABELS[g]} slope {lr.slope:+.2f}')
    ax.set_xlabel('log(cell mean interval)'); ax.set_ylabel('sigma_log = SD(log interval)')
    ax.set_title('log-SD vs log-mean — flat = scale-invariant (level = tightness)')
    ax.legend(fontsize=7); V.despine(ax)
    fig.suptitle('Test 5b — tail-robust dispersion: is the clock CV < 1 once lapses are removed?',
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    V.savefig(fig, 'test5b_scalar_robust'); plt.close(fig)

    note += ['',
             'VERDICT: YES -- the clock CV drops well below 1 once lapses are removed. Raw CV ~0.96 '
             '(Short) / 1.24 (Long) collapses to ~0.49-0.69 (Short) and ~0.65-0.88 (Long) under '
             'trim/MAD. So the raw CV~1 was LAPSE-INFLATED (heavy right tail), not memoryless: '
             'underneath is a GENUINE BUT IMPRECISE clock (core CV ~0.5-0.9). Short times a bit more '
             'precisely (trim20 CV 0.49, near the classic tight band) than Long (0.65).',
             'Scale-invariance: robust SD is proportional to the median through the origin (MAD Weber '
             'b Short 0.72 / Long 0.89) -> linear scale-invariance preserved. But sigma_log RISES '
             'with the interval (slope +0.16 Short / +0.30 Long, sig) -> a mild SUPER-scalar drift: '
             'longer intervals are proportionally a bit noisier, not perfectly scale-invariant.',
             'UPGRADED CALL: license "internal clock" -- but an IMPRECISE, LAPSE-PRONE, mildly '
             'super-scalar one (core CV ~0.5-0.9), NOT a tight metronome and NOT memoryless. The '
             'raw CV~1 from Test 5 was the lapse tail talking, not the clock. (No floor: wait>0.)']
    V.write_note('test5b_scalar_robust', note)


if __name__ == '__main__':
    main()
