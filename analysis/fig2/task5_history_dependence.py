"""Figure 2 — Task 5: Reward-history dependence (Stage-1 predictive model).

Two parts, per the brief (§6, Task 5):

PART 1 — Surface the existing R2M-corrected ΔT asymmetry.
  Reuses the repo's `delta_t_analysis.py` engine (ΔT(n+1)=T(n+1)-T(n), corrected for
  regression-to-the-median by decile medians within block — "method A"). We do NOT
  reimplement R2M. We aggregate its per-trial `excess_delta_t` PER MOUSE (brief §0.1),
  stratified by trial-N outcome, and test the asymmetry: omission updates > reward
  updates (the mouse lengthens its wait more after an omission than it shortens it
  after a reward, beyond regression-to-the-mean).

PART 2 — Stage-1 predictive model, per mouse.
  Does outcome history add predictive power over an AR(1)+R2M baseline, out-of-sample?
  (brief §0.3 — the meaningful result is the *delta* over baseline, not absolute fit.)
    Targets (ladder):
      - PRIMARY: direction = 1[ time_waited(n) > time_waited(n-1) ]  (logistic, AUC)
      - STRETCH: log(time_waited(n))                                  (ridge, R²)
    Predictors (all pre-decision, no leakage per §0.2):
      baseline  = log(previous wait)                  [AR(1) + R2M]
      +history  = baseline + previous reward (1–3 back)
      +full     = +history + this-trial bg_length, bg_repeats, num_bg_licks,
                  rolling recent reward rate (strictly past), within-session index
    Model comparison: 5-fold GroupKFold CV with whole SESSIONS held out (so the AR
    structure can't be memorized across the split). Report per-mouse Δ(AUC) and Δ(R²)
    for adding history, aggregated across mice with a per-group Wilcoxon vs 0.

Decisions (fixed with Rebekah):
  - Wait = uniform `time_waited` (cue_off→decision) for both groups (brief, not the
    notebook's per-group anchors).
  - All training sessions; all 31 mice.
  - Miss trials excluded from the predictive model (the 60 s cap is not a wait
    decision); they remain in Part 1 only through the existing engine's handling
    (outcome 'miss' is excluded from the stratified means there too).

Run:  python analysis/fig2/task5_history_dependence.py
"""

import os
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common as C

# Reuse the repo's R2M engine (lives at repo root).
if C.REPO_ROOT not in sys.path:
    sys.path.insert(0, C.REPO_ROOT)
import delta_t_analysis as dta  # noqa: E402

# delta_t_analysis emits pandas groupby-apply FutureWarnings; silence the noise.
warnings.filterwarnings('ignore', category=FutureWarning)

# --- analysis constants ------------------------------------------------------
WAIT_COL = 'time_waited'      # uniform anchor (cue_off -> decision)
WAIT_FLOOR_S = 0.05
N_SPLITS = 5                  # GroupKFold folds (groups = sessions)
ROLL_RR = 5                   # window for rolling recent reward rate (past only)
MIN_SESSIONS = N_SPLITS       # need >= this many sessions to CV by session
MIN_TRIALS = 300              # per-mouse minimum usable trials for the model

PREDICTORS_PART1_COLS = ['mouse', 'group', 'dir', 'session_trial_num',
                         'block_num', 'time_waited', 'reward', 'miss_trial']
PREDICTORS_PART2_COLS = ['mouse', 'group', 'dir', 'session_trial_num',
                         'time_waited', 'reward', 'miss_trial',
                         'bg_length', 'bg_repeats', 'num_bg_licks']


# =============================================================================
# PART 1 — R2M-corrected ΔT asymmetry (reuse delta_t_analysis.py)
# =============================================================================

def run_r2m_asymmetry(trials_p1):
    """Per-mouse mean excess ΔT (ms) by outcome, + the omission-vs-reward asymmetry."""
    dta.COLUMN_MAP['wait_time'] = WAIT_COL
    dta.TIMING_ANCHOR = 'cue_off'

    df = dta.derive_outcome(trials_p1)
    processed = dta.process_all_sessions(df, r2m_method='A')   # R2M within block

    rows = []
    for mouse, mdf in processed.groupby('mouse'):
        grp = mdf['group'].iloc[0]
        rec = {'mouse': mouse, 'group': grp}
        for label in (dta.REWARDED_LABEL, dta.NOT_REWARDED_LABEL):
            vals = mdf.loc[(mdf['outcome'] == label) & mdf['excess_delta_t'].notna(),
                           'excess_delta_t'].values * 1000.0   # s -> ms
            rec[f'excess_{label}'] = float(np.mean(vals)) if len(vals) else np.nan
            rec[f'n_{label}'] = int(len(vals))
        rec['asymmetry'] = rec['excess_not_rewarded'] - rec['excess_rewarded']
        rows.append(rec)
    per_mouse = pd.DataFrame(rows)

    print("\n=== Part 1: R2M-corrected excess ΔT (ms), per mouse -> per group ===")
    summ = []
    for g in C.GROUP_ORDER:
        s = per_mouse[per_mouse['group'] == g]
        rew, nor, asy = s['excess_rewarded'], s['excess_not_rewarded'], s['asymmetry']
        w = stats.wilcoxon(asy.dropna())
        n_normal = int((asy > 0).sum())
        print(f"  {C.GROUP_LABELS[g]} (n={len(s)}): "
              f"rewarded {rew.mean():+.1f}±{C.sem(rew.values):.1f}, "
              f"omission {nor.mean():+.1f}±{C.sem(nor.values):.1f} ms | "
              f"asymmetry {asy.mean():+.1f} ms (Wilcoxon p={w.pvalue:.1e}, "
              f"{n_normal}/{len(s)} mice omission>reward)")
        summ.append({'group': g, 'n_mice': len(s),
                     'excess_rewarded_mean': rew.mean(), 'excess_rewarded_sem': C.sem(rew.values),
                     'excess_omission_mean': nor.mean(), 'excess_omission_sem': C.sem(nor.values),
                     'asymmetry_mean': asy.mean(), 'asymmetry_sem': C.sem(asy.values),
                     'wilcoxon_p': w.pvalue, 'n_omission_gt_reward': n_normal})
    return per_mouse, pd.DataFrame(summ)


def plot_r2m_asymmetry(per_mouse):
    """Per group: rewarded vs omission excess ΔT (per-mouse paired dots + mean±SEM)."""
    fig, axes = plt.subplots(1, len(C.GROUP_ORDER), figsize=(5.2 * len(C.GROUP_ORDER), 5),
                             sharey=True)
    labels = ['excess_rewarded', 'excess_not_rewarded']
    xt = ['after\nreward', 'after\nomission']
    for ax, g in zip(axes, C.GROUP_ORDER):
        s = per_mouse[per_mouse['group'] == g]
        for _, r in s.iterrows():
            ax.plot([0, 1], [r['excess_rewarded'], r['excess_not_rewarded']],
                    color=C.PALETTE[g], alpha=0.35, lw=1, zorder=1)
        for i, col in enumerate(labels):
            v = s[col].values
            ax.scatter(np.full(len(v), i), v, color=C.PALETTE[g], s=28, zorder=2,
                       edgecolor='none')
            ax.errorbar(i, np.nanmean(v), yerr=C.sem(v), fmt='o', color='k', ms=9,
                        capsize=5, markerfacecolor=C.PALETTE[g], zorder=3)
        ax.axhline(0, color='gray', ls=':', lw=1)
        w = stats.wilcoxon(s['asymmetry'].dropna())
        ax.set_xticks([0, 1]); ax.set_xticklabels(xt)
        ax.set_title(f"{C.GROUP_LABELS[g]} (n={len(s)})\n"
                     f"omission−reward asym., Wilcoxon p={w.pvalue:.1e}")
        ax.set_xlim(-0.4, 1.4)
    axes[0].set_ylabel('Excess ΔT, R2M-corrected (ms)\n(+ = lengthen next wait)')
    fig.suptitle('Reward-history asymmetry: omission updates > reward updates\n'
                 '(reuses delta_t_analysis.py R2M engine; per-mouse, all sessions)',
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(C.FIG_DIR, 'task5_r2m_asymmetry.png')
    fig.savefig(out, dpi=200); plt.close(fig)
    print(f"  saved {out}")


# =============================================================================
# PART 2 — Stage-1 predictive model
# =============================================================================

def build_design(trials_p2, seq_keys=('mouse', 'dir')):
    """Per-trial design matrix with pre-decision predictors + targets.

    Misses are dropped first, then lags/rolling/index are computed within `seq_keys`
    on the remaining sequence — so 'previous trial' = previous non-miss trial in the
    same sequence and no 60 s cap leaks into the AR term. First few trials per
    sequence (no lags) are dropped.

    `seq_keys` is the sequence/sequence-boundary unit:
      - ('mouse','dir')              Task 5 default (one training session).
      - ('mouse','dir','block_num')  Task 6: blocks are separate recordings (~1.7 h
        apart), so they are independent sequences — lags/position reset per block.

    Extra pre-decision impulsivity features are added when their source columns are
    present (used by Task 6, ignored by Task 5): log1p num_bg_licks (this & previous
    trial — heavy-tailed counts, so log-transformed), mean_bg_lick_phase, log1p of the
    PREVIOUS trial's consumption licks, and prev_miss (was the immediately-preceding
    raw trial a miss — a satiety/disengagement signal; computed from the FULL sequence
    so it can see dropped miss trials). A `next_miss` column (was the following raw
    trial a miss) is added as a post-hoc state validator, not a model input.
    """
    seq_keys = list(seq_keys)
    # --- raw (miss-inclusive) pass: features that must see misses -----------------
    raw = trials_p2.sort_values(['mouse', 'dir', 'session_trial_num']).reset_index(drop=True)
    graw = raw.groupby(seq_keys, sort=False)
    raw['prev_miss'] = graw['miss_trial'].shift(1).astype(float)        # preceding raw trial
    raw['next_miss'] = graw['miss_trial'].shift(-1).astype(float)       # following raw trial (validator)

    # --- drop current-trial misses, then compute miss-free lags -------------------
    df = raw.loc[~raw['miss_trial'].astype(bool)].copy()
    df['rew_bin'] = (df['reward'] > 0).astype(float)

    g = df.groupby(seq_keys, sort=False)
    df['log_wait'] = np.log(df['time_waited'].clip(lower=WAIT_FLOOR_S))
    df['prev_wait'] = g['time_waited'].shift(1)
    df['log_prev_wait'] = np.log(df['prev_wait'].clip(lower=WAIT_FLOOR_S))
    df['prev_rew1'] = g['rew_bin'].shift(1)
    df['prev_rew2'] = g['rew_bin'].shift(2)
    df['prev_rew3'] = g['rew_bin'].shift(3)
    # rolling recent reward rate over the previous ROLL_RR trials (strictly past)
    df['roll_rr'] = g['rew_bin'].transform(
        lambda s: s.shift(1).rolling(ROLL_RR, min_periods=3).mean())
    df['trial_idx'] = g.cumcount()        # within-sequence position (strictly known)

    # targets (direction relative to the immediately preceding wait)
    df['direction'] = (df['time_waited'] > df['prev_wait']).astype(int)

    dropna_cols = ['log_prev_wait', 'prev_wait', 'prev_rew1', 'prev_rew2',
                   'prev_rew3', 'roll_rr', 'log_wait']

    # extra pre-decision impulsivity features (Task 6) — guarded on column presence
    # heavy-tailed bg-lick counts (max ~700) -> log1p so an outlier can't dominate
    df['log1p_num_bg_licks'] = np.log1p(df['num_bg_licks'])
    df['log1p_prev_num_bg_licks'] = np.log1p(g['num_bg_licks'].shift(1).fillna(0.0))
    df['prev_miss'] = df['prev_miss'].fillna(0.0)        # seq-start rows dropped below
    if 'mean_bg_lick_phase' in df.columns:
        df['mean_bg_lick_phase'] = df['mean_bg_lick_phase'].fillna(0.0)
    if 'num_consumption_lick' in df.columns:
        # previous trial's consumption licks, within the same sequence (pre-decision)
        df['prev_cons_lick'] = g['num_consumption_lick'].shift(1)
        df['log1p_prev_cons_lick'] = np.log1p(df['prev_cons_lick'].fillna(0.0))
        dropna_cols.append('prev_cons_lick')

    feat = ['log_prev_wait', 'prev_rew1', 'prev_rew2', 'prev_rew3',
            'roll_rr', 'bg_length', 'num_bg_licks', 'trial_idx']
    df = df.dropna(subset=dropna_cols)
    return df, feat


FEATURE_SETS = {
    'baseline': ['log_prev_wait'],
    'history':  ['log_prev_wait', 'prev_rew1', 'prev_rew2', 'prev_rew3'],
    'full':     ['log_prev_wait', 'prev_rew1', 'prev_rew2', 'prev_rew3',
                 'roll_rr', 'bg_length', 'num_bg_licks', 'trial_idx'],
}


def _cv_score(X, y, groups, kind):
    """Mean CV score across session-held-out folds. kind: 'auc' | 'r2'."""
    n_groups = len(np.unique(groups))
    if n_groups < N_SPLITS:
        return np.nan
    cv = GroupKFold(n_splits=N_SPLITS)
    if kind == 'auc':
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=1000, C=1.0))
        scoring = 'roc_auc'
    else:
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        scoring = 'r2'
    try:
        sc = cross_val_score(model, X, y, groups=groups, cv=cv, scoring=scoring)
    except ValueError:
        return np.nan
    return float(np.mean(sc))


def run_predictive_model(trials_p2):
    """Per-mouse CV AUC (direction) and R² (log-wait) for baseline / history / full."""
    df, _ = build_design(trials_p2)

    rows = []
    for mouse, mdf in df.groupby('mouse'):
        grp = mdf['group'].iloc[0]
        groups = mdf['dir'].values
        if mdf['dir'].nunique() < MIN_SESSIONS or len(mdf) < MIN_TRIALS:
            continue
        y_dir = mdf['direction'].values
        y_log = mdf['log_wait'].values
        rec = {'mouse': mouse, 'group': grp, 'n_trials': len(mdf),
               'n_sessions': mdf['dir'].nunique(),
               'dir_base_rate': float(y_dir.mean())}
        for name, feats in FEATURE_SETS.items():
            X = mdf[feats].values
            rec[f'auc_{name}'] = _cv_score(X, y_dir, groups, 'auc')
            rec[f'r2_{name}'] = _cv_score(X, y_log, groups, 'r2')
        rec['dAUC_history'] = rec['auc_history'] - rec['auc_baseline']
        rec['dAUC_full'] = rec['auc_full'] - rec['auc_baseline']
        rec['dR2_history'] = rec['r2_history'] - rec['r2_baseline']
        rec['dR2_full'] = rec['r2_full'] - rec['r2_baseline']
        rows.append(rec)
    per_mouse = pd.DataFrame(rows)

    print("\n=== Part 2: Stage-1 model — does history add over AR(1)+R2M? (CV) ===")
    summ = []
    for g in C.GROUP_ORDER:
        s = per_mouse[per_mouse['group'] == g]
        for metric, dcol, base in [('AUC (direction)', 'dAUC_history', 'auc_baseline'),
                                   ('R² (log-wait)', 'dR2_history', 'r2_baseline')]:
            d = s[dcol].dropna()
            w = stats.wilcoxon(d) if len(d) > 1 else None
            pv = w.pvalue if w else np.nan
            n_pos = int((d > 0).sum())
            print(f"  {C.GROUP_LABELS[g]} {metric}: baseline {s[base].mean():.3f}, "
                  f"Δ(+history) {d.mean():+.4f} (Wilcoxon p={pv:.1e}, "
                  f"{n_pos}/{len(d)} mice ↑)")
            summ.append({'group': g, 'metric': metric, 'n_mice': len(d),
                         'baseline_mean': s[base].mean(),
                         'delta_history_mean': d.mean(), 'delta_history_sem': C.sem(d.values),
                         'wilcoxon_p': pv, 'n_mice_improved': n_pos})
    return per_mouse, pd.DataFrame(summ)


def plot_predictive(per_mouse):
    """Two panels: ΔAUC (direction) and ΔR² (log-wait) for +history, per mouse/group;
    plus absolute AUC ladder (baseline→history→full)."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # ΔAUC and ΔR² scatter
    for ax, dcol, ylab, ttl in [
            (axes[0], 'dAUC_history', 'Δ AUC (history − baseline)',
             'Direction: history adds out-of-sample?'),
            (axes[1], 'dR2_history', 'Δ R² (history − baseline)',
             'log-wait: history adds out-of-sample?')]:
        rng = np.random.default_rng(C.RANDOM_SEED)
        for i, g in enumerate(C.GROUP_ORDER):
            v = per_mouse.loc[per_mouse['group'] == g, dcol].dropna().values
            x = i + (rng.random(len(v)) - 0.5) * 0.25
            ax.scatter(x, v, color=C.PALETTE[g], s=32, alpha=0.7, edgecolor='none')
            ax.errorbar(i, np.mean(v), yerr=C.sem(v), fmt='o', color='k', ms=9,
                        capsize=5, markerfacecolor=C.PALETTE[g], zorder=4)
        ax.axhline(0, color='gray', ls='--', lw=1)
        ax.set_xticks(range(len(C.GROUP_ORDER)))
        ax.set_xticklabels([C.GROUP_LABELS[g] for g in C.GROUP_ORDER])
        ax.set_ylabel(ylab); ax.set_title(ttl)

    # absolute AUC ladder
    ax = axes[2]
    stages = ['baseline', 'history', 'full']
    for g in C.GROUP_ORDER:
        s = per_mouse[per_mouse['group'] == g]
        for _, r in s.iterrows():
            ax.plot(range(3), [r[f'auc_{k}'] for k in stages], color=C.PALETTE[g],
                    alpha=0.3, lw=1, zorder=1)
        means = [s[f'auc_{k}'].mean() for k in stages]
        ax.plot(range(3), means, color=C.PALETTE[g], lw=2.5, marker='o', ms=8,
                zorder=3, label=C.GROUP_LABELS[g])
    ax.axhline(0.5, color='gray', ls=':', lw=1)
    ax.set_xticks(range(3)); ax.set_xticklabels(stages)
    ax.set_ylabel('CV AUC (direction)')
    ax.set_title('AUC ladder (chance = 0.5)')
    ax.legend(frameon=False, fontsize=9)

    fig.suptitle('Stage-1 predictive model — cross-validated, per mouse '
                 '(session-held-out GroupKFold)', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(C.FIG_DIR, 'task5_predictive_model.png')
    fig.savefig(out, dpi=200); plt.close(fig)
    print(f"  saved {out}")


# =============================================================================
# Main
# =============================================================================

def main():
    # Part 1
    trials_p1 = C.load_trials(cols=PREDICTORS_PART1_COLS, verify_scale=False, drop_stall=False)
    p1_mouse, p1_summ = run_r2m_asymmetry(trials_p1)
    p1_mouse.to_csv(os.path.join(C.RESULTS_DIR, 'task5_r2m_asymmetry_per_mouse.csv'), index=False)
    p1_summ.to_csv(os.path.join(C.RESULTS_DIR, 'task5_r2m_asymmetry_summary.csv'), index=False)
    plot_r2m_asymmetry(p1_mouse)

    # Part 2
    trials_p2 = C.load_trials(cols=PREDICTORS_PART2_COLS, verify_scale=False, drop_stall=False)
    p2_mouse, p2_summ = run_predictive_model(trials_p2)
    p2_mouse.to_csv(os.path.join(C.RESULTS_DIR, 'task5_model_per_mouse.csv'), index=False)
    p2_summ.to_csv(os.path.join(C.RESULTS_DIR, 'task5_model_summary.csv'), index=False)
    plot_predictive(p2_mouse)


if __name__ == '__main__':
    main()
