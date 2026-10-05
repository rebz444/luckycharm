"""RF importance — what features carry the predictable structure of the wait, done cleanly.

Companion to `rf_bridge.py`. rf_bridge established that (i) the wait is predictable beyond
an AR(1) floor and (ii) a small interpretable feature set reaches the kitchen-sink RF
ceiling. This script answers the *interpretability* question the original black-box RF
(`train_models_by_group.py`) could not answer honestly:

    WHICH features matter, in which DIRECTION, and is the structure SHARED across mice?

Everything here is per-mouse, whole-session-held-out (GroupKFold on `dir`), target log(wait),
last-1/3 sessions, hits only — identical to rf_bridge so the numbers compose.

Three outputs (all into RESULTS_DIR):

  rf_logo_importance.csv  (Panel b)
      Grouped held-out PERMUTATION importance for the kitchen-sink RF. For each mouse and
      each feature GROUP, the held-out R^2 drop when that group's columns are jointly
      shuffled in the test fold (delta_R2 = baseline - permuted, averaged over folds and
      repeats). Grouped permutation (not per-feature MDI / single-feature permutation) is
      the collinearity-robust choice: correlated features are permuted together, so credit
      is not split across them and there is no impurity bias.

  rf_strategy_coefs.csv   (Panel c)
      Per-mouse standardized coefficients of the interpretable strategy-linear model
      (Ridge on z-scored strategy features, log-wait). Gives the DIRECTION of each effect
      (units: change in log-wait per 1 SD of the feature), which importance alone cannot.

  rf_loso.csv             (Panel d)
      Leave-one-MOUSE-out generalization: train the kitchen-sink RF on the OTHER mice in
      the same group, predict the held-out mouse, R^2 on log(wait). If LOMO R^2 ~ the
      within-mouse session-CV R^2 (from rf_bridge.csv), the predictable structure is a
      SHARED policy, not a per-animal idiosyncrasy.

Run:  python analysis/fig2/rf_importance.py
"""

import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

import common as C
import anchors as A
from rf_bridge import STRATEGY, KITCHEN, WAIT_FLOOR, N_SPLITS, MIN_TRIALS, LOAD_COLS

# ---------------------------------------------------------------------------
# Feature groups — partition the kitchen-sink columns into 5 mechanistic blocks.
# Each KITCHEN column belongs to exactly one group (checked at import).
# ---------------------------------------------------------------------------
FEATURE_GROUPS = {
    # the animal's own recent timing behaviour (the AR / autocorrelation block)
    'recent_wait': [
        'previous_trial_time_waited', 'time_waited_rolling_mean_5',
        'time_waited_rolling_mean_10', 'previous_trial_first_lick',
        'previous_trial_last_lick', 'previous_trial_time_waited_since_cue_on',
    ],
    # discrete previous-outcome / reward-streak history
    # (cumulative_reward_in_block moved to session_pos: the correlation map shows it
    #  clusters with time-in-block features — it is a within-block time proxy, not a
    #  discrete-outcome signal. Keeping reward_history as pure recent-outcome features.)
    'reward_history': [
        'previous_trial_reward', 'rewarded_streak', 'unrewarded_streak',
        'previous_trial_miss_trial',
    ],
    # slow continuous reward-rate context (multiple time windows)
    'reward_rate': [
        'reward_rate_since_block_start', 'reward_rate_past_1min_in_block',
        'reward_rate_past_5min_in_block', 'reward_rate_past_10min_in_block',
    ],
    # this-trial and recent background structure
    'background': [
        'bg_length', 'bg_drawn', 'bg_repeats', 'num_bg_licks',
        'previous_trial_bg_drawn', 'previous_trial_bg_length',
        'previous_trial_bg_repeats', 'previous_trial_num_bg_licks',
        'previous_trial_num_consumption_lick',
        'bg_length_rolling_mean_5', 'bg_length_rolling_mean_10',
    ],
    # within-session / within-block position (satiety, drift); includes the
    # cumulative-reward-in-block time proxy (see reward_history note)
    'session_pos': [
        'session', 'session_trial_num', 'block_num',
        'trial_fraction_in_session', 'trial_fraction_in_block',
        'cumulative_reward_in_block',
    ],
}

GROUP_ORDER_FEAT = ['recent_wait', 'reward_history', 'reward_rate',
                    'background', 'session_pos']
GROUP_LABELS_FEAT = {
    'recent_wait': 'Recent\nwait (AR)',
    'reward_history': 'Reward\nhistory',
    'reward_rate': 'Reward\nrate',
    'background': 'Back-\nground',
    'session_pos': 'Session\nposition',
}

# Human-readable, signed-direction labels for the strategy coefficients (Panel c).
STRATEGY_LABELS = {
    'previous_trial_reward': 'prev reward',
    'previous_trial_time_waited': 'prev wait (AR)',
    'bg_length': 'this-trial bg length',
    'previous_trial_num_consumption_lick': 'prev consumption licks',
    'reward_rate_past_5min_in_block': 'reward rate (5 min)',
    'trial_fraction_in_session': 'within-session position',
    'time_waited_rolling_mean_5': 'recent wait (roll-5)',
    'unrewarded_streak': 'unrewarded streak',
}

RF_KW = dict(n_estimators=80, max_depth=12, min_samples_leaf=10,
             n_jobs=-1, random_state=C.RANDOM_SEED)
# Cross-mouse generalisation wants a little more regularisation + bounded runtime.
RF_KW_LOMO = dict(n_estimators=60, max_depth=12, min_samples_leaf=20,
                  n_jobs=-1, random_state=C.RANDOM_SEED)
N_PERM = 5   # permutation repeats per group per fold


def _validate_groups():
    flat = [c for g in FEATURE_GROUPS.values() for c in g]
    dup = {c for c in flat if flat.count(c) > 1}
    assert not dup, f"feature assigned to >1 group: {dup}"
    missing = set(KITCHEN) - set(flat)
    extra = set(flat) - set(KITCHEN)
    assert not missing, f"KITCHEN columns not assigned to a group: {missing}"
    assert not extra, f"grouped columns not in KITCHEN: {extra}"


def _prep_xy(d, feats):
    X = d[feats].fillna(d[feats].median()).values.astype(float)
    y = np.log(d['time_waited'].clip(lower=WAIT_FLOOR).values)
    return X, y


# ===========================================================================
# Panel b — grouped held-out permutation importance (kitchen-sink RF)
# ===========================================================================
def grouped_perm_importance(d, rng):
    """Per-mouse delta_R2 for each feature group (grouped permutation, held-out)."""
    feats = [f for f in KITCHEN if f in d.columns]
    col_idx = {f: i for i, f in enumerate(feats)}
    X, y = _prep_xy(d, feats)
    groups = d['dir'].values
    n_splits = min(N_SPLITS, d['dir'].nunique())
    if n_splits < 2:
        return None

    # accumulate test-fold drops, weighted by fold size
    drops = {g: [] for g in FEATURE_GROUPS}
    weights = []
    base_scores = []
    for tr, te in GroupKFold(n_splits).split(X, y, groups):
        m = RandomForestRegressor(**RF_KW)
        m.fit(X[tr], y[tr])
        base = r2_score(y[te], m.predict(X[te]))
        base_scores.append(base)
        weights.append(len(te))
        Xte = X[te]
        for gname, gcols in FEATURE_GROUPS.items():
            idx = [col_idx[c] for c in gcols if c in col_idx]
            reps = []
            for _ in range(N_PERM):
                Xp = Xte.copy()
                perm = rng.permutation(len(Xp))
                Xp[:, idx] = Xp[perm][:, idx]      # shuffle the whole group jointly
                reps.append(base - r2_score(y[te], m.predict(Xp)))
            drops[gname].append(np.mean(reps))
    w = np.array(weights, dtype=float)
    rec = {g: float(np.average(drops[g], weights=w)) for g in FEATURE_GROUPS}
    rec['base_r2'] = float(np.average(base_scores, weights=w))
    return rec


# ===========================================================================
# Size-fair per-feature importance — permutation importance of EACH strategy
# feature, computed on the strategy-RF (8 features only). Every feature is one
# unit, so there is no feature-count confound; the strategy-8 are relatively
# non-redundant (correlation map: mean pairwise |r| ~ 0.30), so single-feature
# permutation is meaningful here (unlike on the collinear kitchen set).
# ===========================================================================
def perfeature_importance(d, rng):
    feats = [f for f in STRATEGY if f in d.columns]
    col_idx = {f: i for i, f in enumerate(feats)}
    X, y = _prep_xy(d, feats)
    groups = d['dir'].values
    n_splits = min(N_SPLITS, d['dir'].nunique())
    if n_splits < 2:
        return None
    drops = {f: [] for f in feats}
    weights, base_scores = [], []
    for tr, te in GroupKFold(n_splits).split(X, y, groups):
        m = RandomForestRegressor(**RF_KW)
        m.fit(X[tr], y[tr])
        base = r2_score(y[te], m.predict(X[te]))
        base_scores.append(base)
        weights.append(len(te))
        Xte = X[te]
        for f in feats:
            j = col_idx[f]
            reps = []
            for _ in range(N_PERM):
                Xp = Xte.copy()
                Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
                reps.append(base - r2_score(y[te], m.predict(Xp)))
            drops[f].append(np.mean(reps))
    w = np.array(weights, dtype=float)
    rec = {f: float(np.average(drops[f], weights=w)) for f in feats}
    rec['base_r2'] = float(np.average(base_scores, weights=w))
    return rec


# ===========================================================================
# Panel c — per-mouse standardized strategy-linear coefficients (direction)
# ===========================================================================
def strategy_coefs(d):
    feats = [f for f in STRATEGY if f in d.columns]
    X, y = _prep_xy(d, feats)
    sc = StandardScaler()
    Xz = sc.fit_transform(X)
    m = Ridge(alpha=1.0)
    m.fit(Xz, y)
    return dict(zip(feats, m.coef_))


# ===========================================================================
# Panel d — leave-one-mouse-out generalisation (within group)
# ===========================================================================
def loso_r2(df, mouse, group):
    feats = [f for f in KITCHEN if f in df.columns]
    train = df[(df['group'] == group) & (df['mouse'] != mouse)]
    test = df[df['mouse'] == mouse]
    if len(test) < MIN_TRIALS or train['mouse'].nunique() < 2:
        return np.nan
    Xtr, ytr = _prep_xy(train, feats)
    Xte, yte = _prep_xy(test, feats)
    m = RandomForestRegressor(**RF_KW_LOMO)
    m.fit(Xtr, ytr)
    return r2_score(yte, m.predict(Xte))


# ===========================================================================
def main():
    _validate_groups()
    df = pd.read_csv(C.TRIALS_PATH, usecols=lambda c: c in set(LOAD_COLS))
    df = C.SESSION_SETS['last_third'](df)
    df = df[~df['miss_trial'].astype(bool)].copy()
    for col in ['previous_trial_reward', 'previous_trial_miss_trial']:
        if col in df.columns:
            df[col] = df[col].astype(float)

    mice = [(mo, g) for (mo, g), d in df.groupby(['mouse', 'group'])
            if len(d) >= MIN_TRIALS]
    print(f"[rf_importance] {len(mice)} mice >= {MIN_TRIALS} trials "
          f"(last-1/3 sessions, hits only)")

    rng = np.random.default_rng(C.RANDOM_SEED)
    logo_rows, perfeat_rows, coef_rows, loso_rows = [], [], [], []
    t0 = time.time()
    for k, (mouse, group) in enumerate(mice, 1):
        d = df[df['mouse'] == mouse]
        # b: grouped permutation importance
        imp = grouped_perm_importance(d, rng)
        if imp is not None:
            logo_rows.append({'mouse': mouse, 'group': group, **imp})
        # b-fair: per-feature permutation importance (strategy-RF, size-controlled)
        pf = perfeature_importance(d, rng)
        if pf is not None:
            perfeat_rows.append({'mouse': mouse, 'group': group, **pf})
        # c: strategy coefficients
        coef_rows.append({'mouse': mouse, 'group': group, **strategy_coefs(d)})
        # d: leave-one-mouse-out
        loso_rows.append({'mouse': mouse, 'group': group,
                          'loso_r2': loso_r2(df, mouse, group)})
        print(f"  [{k:2d}/{len(mice)}] {mouse} ({group})  "
              f"base_R2={imp['base_r2']:.3f}  "
              + "  ".join(f"{g.split('_')[0]}+{imp[g]:.3f}" for g in GROUP_ORDER_FEAT)
              + f"  | LOMO={loso_rows[-1]['loso_r2']:.3f}  ({time.time()-t0:.0f}s)")

    logo = pd.DataFrame(logo_rows)
    perfeat = pd.DataFrame(perfeat_rows)
    coef = pd.DataFrame(coef_rows)
    loso = pd.DataFrame(loso_rows)
    logo.to_csv(os.path.join(A.RESULTS_DIR, 'rf_logo_importance.csv'), index=False)
    perfeat.to_csv(os.path.join(A.RESULTS_DIR, 'rf_perfeature_importance.csv'), index=False)
    coef.to_csv(os.path.join(A.RESULTS_DIR, 'rf_strategy_coefs.csv'), index=False)
    loso.to_csv(os.path.join(A.RESULTS_DIR, 'rf_loso.csv'), index=False)

    # quick console summary
    print("\n=== grouped held-out importance (median delta_R2 across mice) ===")
    for g in GROUP_ORDER_FEAT:
        print(f"  {g:15s}  {logo[g].median():+.4f}")
    print("\n=== leave-one-mouse-out vs within-mouse ===")
    rb = pd.read_csv(os.path.join(A.RESULTS_DIR, 'rf_bridge.csv'))
    merged = loso.merge(rb[['mouse', 'kitchen-RF']], on='mouse', how='left')
    for grp in C.GROUP_ORDER:
        s = merged[merged['group'] == grp]
        print(f"  {C.GROUP_LABELS[grp]}: LOMO {s['loso_r2'].median():.3f}  "
              f"vs within-mouse {s['kitchen-RF'].median():.3f}")
    print(f"\n  saved rf_logo_importance.csv / rf_strategy_coefs.csv / rf_loso.csv "
          f"({time.time()-t0:.0f}s)")


if __name__ == '__main__':
    main()
