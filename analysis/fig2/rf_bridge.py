"""RF bridge — do a few STRATEGY-derived features predict the wait as well as the kitchen sink?

Closes the loop with the earlier random-forest model (`train_models_by_group.py`): that model
predicted the wait from ~30 features and showed reward matters, but it is a black box (and used
a random train/test split that leaks same-session trials). Here we ask the interpretability
question directly, under a CLEAN scheme (per-mouse, whole-session-held-out 5-fold CV, log wait):

  Does a small set of mechanistically-motivated features — the ones the strategy account says
  matter (the anchor selector = previous reward, an anchor-distance proxy, the AR term, this
  trial's background, recent reward rate, session position) — recover the kitchen-sink RF's
  predictive accuracy? If yes, we have captured the predictable structure (not left it in a
  black box), and the RF's accuracy needs no complexity beyond the strategy.

Models (all per-mouse, GroupKFold on `dir`):
  AR baseline   : Ridge on previous_trial_time_waited (R2M/autocorrelation floor)
  strategy-lin  : Ridge on the 6 strategy features (interpretable)
  strategy-RF   : RandomForest on the 6 strategy features (same features, flexible model)
  kitchen-RF    : RandomForest on all ~20 legal pre-decision features (the ceiling)

Output: results/rf_bridge.csv + figure rf_bridge.png

Run:  python analysis/fig2/rf_bridge.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

import common as C
import anchors as A

WAIT_FLOOR = 0.05
N_SPLITS = 5
MIN_TRIALS = 400

# Strategy-derived features (all pre-decision, each tied to the account):
#   previous_trial_reward         -> anchor selector (reward vs omission) + reward update
#   previous_trial_time_waited    -> AR(1) / R2M
#   bg_length                     -> this trial's background (sets where cue_off is)
#   previous_trial_num_consumption_lick -> anchor-distance proxy (omission => fewer licks => anchor farther)
#   reward_rate_past_5min_in_block-> recent reward rate (slow context)
#   trial_fraction_in_session     -> within-session position (satiety/drift)
#   time_waited_rolling_mean_5    -> the slowly-drifting interval setpoint mu (recent baseline)
#   unrewarded_streak             -> extended reward history (the aim-tuning beyond 1 trial)
STRATEGY = ['previous_trial_reward', 'previous_trial_time_waited', 'bg_length',
            'previous_trial_num_consumption_lick', 'reward_rate_past_5min_in_block',
            'trial_fraction_in_session', 'time_waited_rolling_mean_5', 'unrewarded_streak']

# Kitchen-sink: all legal pre-decision columns (no current decision/outcome).
KITCHEN = STRATEGY + [
    'session', 'session_trial_num', 'block_num', 'bg_repeats', 'num_bg_licks', 'bg_drawn',
    'previous_trial_bg_drawn', 'previous_trial_bg_length', 'previous_trial_bg_repeats',
    'previous_trial_num_bg_licks', 'previous_trial_first_lick', 'previous_trial_last_lick',
    'previous_trial_time_waited_since_cue_on', 'previous_trial_miss_trial',
    'bg_length_rolling_mean_5', 'bg_length_rolling_mean_10',
    'time_waited_rolling_mean_5', 'time_waited_rolling_mean_10',
    'rewarded_streak', 'unrewarded_streak', 'cumulative_reward_in_block',
    'reward_rate_since_block_start', 'reward_rate_past_1min_in_block',
    'reward_rate_past_10min_in_block', 'trial_fraction_in_block']

LOAD_COLS = ['mouse', 'group', 'dir', 'session', 'time_waited', 'miss_trial'] + \
    sorted(set(STRATEGY + KITCHEN) - {'session'})


def cv_r2(d, feats, model_fn):
    X = d[feats].fillna(d[feats].median()).values.astype(float)
    y = np.log(d['time_waited'].clip(lower=WAIT_FLOOR).values)
    groups = d['dir'].values
    n_splits = min(N_SPLITS, d['dir'].nunique())
    if n_splits < 2:
        return np.nan
    preds = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits).split(X, y, groups):
        m, sc = model_fn()
        Xt, Xe = X[tr], X[te]
        if sc is not None:
            Xt = sc.fit_transform(Xt); Xe = sc.transform(Xe)
        m.fit(Xt, y[tr]); preds[te] = m.predict(Xe)
    return r2_score(y, preds)


def models():
    return {
        'AR': (['previous_trial_time_waited'], lambda: (Ridge(alpha=1.0), StandardScaler())),
        'strategy-lin': (STRATEGY, lambda: (Ridge(alpha=1.0), StandardScaler())),
        'strategy-RF': (STRATEGY, lambda: (RandomForestRegressor(
            n_estimators=80, max_depth=12, min_samples_leaf=10, n_jobs=-1,
            random_state=C.RANDOM_SEED), None)),
        'kitchen-RF': ([f for f in KITCHEN], lambda: (RandomForestRegressor(
            n_estimators=80, max_depth=12, min_samples_leaf=10, n_jobs=-1,
            random_state=C.RANDOM_SEED), None)),
    }


def main():
    df = pd.read_csv(C.TRIALS_PATH, usecols=lambda c: c in set(LOAD_COLS))
    df = C.SESSION_SETS['last_third'](df)
    df = df[~df['miss_trial'].astype(bool)].copy()
    # numeric-encode the categorical-ish ones
    for col in ['previous_trial_reward', 'previous_trial_miss_trial']:
        if col in df.columns:
            df[col] = df[col].astype(float)

    mods = models()
    rows = []
    for (mouse, group), d in df.groupby(['mouse', 'group']):
        if len(d) < MIN_TRIALS:
            continue
        rec = {'mouse': mouse, 'group': group, 'n': len(d)}
        for name, (feats, fn) in mods.items():
            feats = [f for f in feats if f in d.columns]
            rec[name] = cv_r2(d, feats, fn)
        rows.append(rec)
        print(f"  {mouse} ({group}): " +
              "  ".join(f"{k} {rec[k]:.3f}" for k in mods))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(A.RESULTS_DIR, 'rf_bridge.csv'), index=False)

    print("\n=== held-out R^2 on log(wait), per group (mean across mice) ===")
    for g in C.GROUP_ORDER:
        s = res[res['group'] == g]
        print(f"  {C.GROUP_LABELS[g]} (n={len(s)}): " +
              "  ".join(f"{k} {s[k].mean():.3f}" for k in mods))
    # headline ratios
    overall = res[list(mods)].mean()
    print(f"\nStrategy-RF recovers {100*overall['strategy-RF']/overall['kitchen-RF']:.0f}% of "
          f"kitchen-RF R^2; strategy-lin {100*overall['strategy-lin']/overall['kitchen-RF']:.0f}%; "
          f"AR floor {100*overall['AR']/overall['kitchen-RF']:.0f}%.")

    # figure
    fig, ax = plt.subplots(figsize=(8, 5))
    order = ['AR', 'strategy-lin', 'strategy-RF', 'kitchen-RF']
    x = np.arange(len(order))
    for g in C.GROUP_ORDER:
        s = res[res['group'] == g]
        for _, r in s.iterrows():
            ax.plot(x, [r[k] for k in order], color=C.PALETTE[g], alpha=0.25, lw=1)
        ax.errorbar(x, [s[k].mean() for k in order], yerr=[C.sem(s[k].values) for k in order],
                    fmt='o-', color=C.PALETTE[g], lw=2, capsize=4, label=C.GROUP_LABELS[g])
    ax.set_xticks(x); ax.set_xticklabels(['AR\n(floor)', 'strategy\n(linear)',
                                          'strategy\n(RF)', 'kitchen-sink\n(RF ceiling)'])
    ax.set_ylabel('held-out R² on log(wait)')
    ax.set_title('A few strategy features recover the kitchen-sink RF\n'
                 '(per-mouse, session-held-out CV)')
    ax.legend(frameon=False)
    fig.tight_layout()
    out = os.path.join(A.FIG_DIR, 'rf_bridge.png')
    fig.savefig(out, dpi=200); plt.close(fig)
    print(f"\n  saved {out}")


if __name__ == '__main__':
    main()
