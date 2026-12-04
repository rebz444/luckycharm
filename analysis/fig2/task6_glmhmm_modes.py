"""Figure 2 — Task 6: Trial-type modes (Stage-2 GLM-HMM).

Per the brief (§6, Task 6). Proceeds because Task 4 found separable modes (robust for
Short, fragile for Long — so Long is treated cautiously). Fits an input-driven
Bernoulli GLM-HMM per mouse (self-implemented engine in `glmhmm.py`, validated on
synthetic data):
  - Emission: binary DIRECTION (longer/shorter than last trial), as in Task 5 primary.
  - Inputs (pre-decision, same family as Task 5): log(prev wait), previous reward 1–3
    back, rolling recent reward rate, this-trial bg_length, within-session index.
  - State count: K=2 vs K=3 chosen per mouse by SESSION-HELD-OUT cross-validated
    log-likelihood (not assumed).
  - Expectation: reactive (intercept-dominated), engaged (outcome-weighted), possibly
    satiated (late-session). Temporal contiguity verified via Viterbi dwell/stickiness.

COMMITTED FALSIFIER (§7): if the recovered states do NOT differ in their outcome-history
weights, the reactive-vs-engaged distinction is unsupported — reported, not forced.

Outputs:
  results/trial_modes.csv            per-trial state labels + posteriors (neural join key)
  results/task6_state_weights.csv    per-state GLM weight vectors (K=2 and K=3)
  results/task6_model_selection.csv  per-mouse CV LL, chosen K, contiguity, falsifier
  figures/fig2/task6_*.png

Run:  python analysis/fig2/task6_glmhmm_modes.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import common as C
import task5_history_dependence as t5
from glmhmm import BernoulliGLMHMM, GaussianGLMHMM

# --- inputs to the GLM emission (pre-decision; interpretable axes) ------------
# History/AR axis + impulsivity axis (Rebekah's request): background violations,
# background licking + its timing, and consummatory vigor on the PREVIOUS reward.
# All are known before the decision lick (no leakage).
# NB: bg_repeats dropped — ~identical to num_bg_licks (equal in 99.8% of trials). The
# bg-lick counts are log1p'd (heavy-tailed, max ~700). prev_miss = was the immediately
# preceding trial a miss (satiety/disengagement signal). prev bg-licks = impatience
# carryover. All pre-decision.
INPUTS = ['log_prev_wait', 'prev_rew1', 'prev_rew2', 'prev_rew3', 'roll_rr',
          'bg_length', 'log1p_num_bg_licks', 'mean_bg_lick_phase',
          'log1p_prev_cons_lick', 'log1p_prev_num_bg_licks', 'prev_miss', 'trial_idx']
HISTORY_FEATS = ['prev_rew1', 'prev_rew2', 'prev_rew3', 'roll_rr']  # falsifier axis

# Sequence unit: blocks are separate recordings (~1.7 h apart) → independent chains.
SEQ_KEYS = ('mouse', 'dir', 'block_num')

# Post-hoc state validators (NOT model inputs — these are outcomes/post-decision).
# Used to test the reactive/engaged/satiated identity predictions.
BEHAV_COLS = ['time_waited', 'num_bg_licks', 'num_consumption_lick', 'rew_bin']

# Extra raw columns Task 6 must load (beyond Task 5's set).
EXTRA_COLS = ['block_num', 'mean_bg_lick_phase', 'num_consumption_lick']

# Emission target:
#   'direction'  = binary, RELATIVE to previous wait (wait(n) > wait(n-1)).  [Bernoulli]
#   'short_long' = binary, ABSOLUTE (wait(n) > per-mouse median).            [Bernoulli]
#   'logwait'    = continuous z-scored log(wait) — the full magnitude.       [Gaussian]
# From the environment (default unchanged) so joblib workers, which re-import this module, agree.
# The thesis "K = 3 in N mice" count is the logwait run: GLMHMM_TARGET=logwait python task6_...
TARGET = os.environ.get('GLMHMM_TARGET', 'short_long')
OUT_SUFFIX = {'direction': '', 'short_long': '_shortlong', 'logwait': '_logwait'}[TARGET]
MODEL_CLS = GaussianGLMHMM if TARGET == 'logwait' else BernoulliGLMHMM

KS = (2, 3)
CV_FOLDS = 3
CV_KW = dict(n_restarts=1, max_iter=50, tol=1e-3)
FINAL_KW = dict(n_restarts=2, max_iter=80, tol=1e-4)
MIN_SESSIONS = CV_FOLDS
MIN_TRIALS = 500
FALSIFIER_TThr = 0.2     # min across-state range of |history-weight| to "differ"


# =============================================================================
# Per-mouse fit
# =============================================================================

def _ordered(idx):
    """Sort split indices so per-session contiguity is preserved for the HMM."""
    return np.sort(idx)


def _cv_loglik(X, y, seq_ids, cv_groups, K):
    """Per-trial CV log-likelihood for K. Whole SESSIONS (dir) are held out; the HMM
    sequence unit is the block (seq_ids), so chains never span a recording gap."""
    gkf = GroupKFold(n_splits=CV_FOLDS)
    total_ll, total_n = 0.0, 0
    for tr, te in gkf.split(X, y, groups=cv_groups):
        tr, te = _ordered(tr), _ordered(te)
        m = MODEL_CLS(K=K, seed=0, **CV_KW).fit(X[tr], y[tr], seq_ids[tr])
        total_ll += m.loglik(X[te], y[te], seq_ids[te])
        total_n += len(te)
    return total_ll / total_n


def _cv_baseline_loglik(X, y, cv_groups):
    """Held-out per-trial LL of a SINGLE GLM (no hidden states) — the K=1 baseline.
    The gap between this and the GLM-HMM is the 'lift' the state structure provides."""
    gkf = GroupKFold(n_splits=CV_FOLDS)
    tot, n = 0.0, 0
    for tr, te in gkf.split(X, y, groups=cv_groups):
        sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        if TARGET == 'logwait':
            reg = Ridge(alpha=1.0).fit(Xtr, y[tr]); pred = reg.predict(Xte)
            var = max(np.var(y[tr] - reg.predict(Xtr)), 1e-6)
            tot += np.sum(-0.5 * np.log(2 * np.pi * var) - 0.5 * (y[te] - pred) ** 2 / var)
        else:
            lr = LogisticRegression(max_iter=500).fit(Xtr, y[tr])
            p = np.clip(lr.predict_proba(Xte)[:, 1], 1e-6, 1 - 1e-6)
            tot += np.sum(y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p))
        n += len(te)
    return tot / n


def _null_loglik(y):
    """Per-trial LL of an intercept-only model (base rate / marginal) — for pseudo-R²."""
    if TARGET == 'logwait':
        var = max(np.var(y), 1e-6)
        return float(np.mean(-0.5 * np.log(2 * np.pi * var) - 0.5 * (y - y.mean()) ** 2 / var))
    p = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
    return float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _state_summary(model, X, y, sids, feat_names):
    """Occupancy, GLM weights, contiguity, and the outcome-history spread."""
    gamma, viterbi = model.predict_states(X, y, sids)
    K = model.K
    occ = np.array([(viterbi == k).mean() for k in range(K)])

    # contiguity: mean dwell (run length) and stickiness vs chance
    runs, stickiness_hits, n_trans = [], 0, 0
    for s0, s1 in _seq_runs(sids):
        seq = viterbi[s0:s1]
        runs.extend(_run_lengths(seq))
        stickiness_hits += (seq[1:] == seq[:-1]).sum()
        n_trans += len(seq) - 1
    mean_dwell = float(np.mean(runs)) if runs else np.nan
    stickiness = stickiness_hits / n_trans if n_trans else np.nan
    chance_stick = float((occ ** 2).sum())   # P(same state | independent draws)

    # weights per state
    hist_idx = [feat_names.index(f) for f in HISTORY_FEATS]
    rows, hist_norms, prev1 = [], [], []
    for k in range(K):
        w = model.coefs_[k]
        rec = {'state': k, 'occupancy': occ[k], 'intercept': model.intercepts_[k]}
        rec.update({f: w[i] for i, f in enumerate(feat_names)})
        rec['hist_norm'] = float(np.linalg.norm(w[hist_idx]))
        rows.append(rec)
        hist_norms.append(rec['hist_norm'])
        prev1.append(w[feat_names.index('prev_rew1')])

    falsifier = {
        'hist_norm_range': float(np.max(hist_norms) - np.min(hist_norms)),
        'prev_rew1_range': float(np.max(prev1) - np.min(prev1)),
        'mean_dwell': mean_dwell, 'stickiness': stickiness,
        'chance_stickiness': chance_stick,
    }
    return rows, falsifier, gamma, viterbi


def _seq_runs(sids):
    b = np.where(np.diff(sids, prepend=sids[0]) != 0)[0]
    starts = np.concatenate(([0], b)); stops = np.concatenate((b, [len(sids)]))
    return list(zip(starts, stops))


def _run_lengths(seq):
    if len(seq) == 0:
        return []
    change = np.where(np.diff(seq) != 0)[0] + 1
    bounds = np.concatenate(([0], change, [len(seq)]))
    return list(np.diff(bounds))


def _state_behavior(mdf, viterbi, K, hist_norms):
    """Per-state behavioral signature + tests of the reactive/engaged/satiated
    predictions. Uses OUTCOME measures (post-decision / the wait itself) that may NOT
    be model inputs — exactly why they are valid independent validators.

    Predictions (Rebekah): the REACTIVE state (lowest reward-history weight) should
    also have the SHORTEST waits, the MOST background/consumption licking, and occur
    EARLIEST in the session; SATIATED should occur LATEST.
    """
    pos = mdf['_pos'].values
    rows = []
    for k in range(K):
        m = viterbi == k
        rows.append({
            'state': k, 'hist_norm': hist_norms[k],
            'mean_wait': float(mdf['time_waited'].values[m].mean()),
            'mean_bg_licks': float(mdf['num_bg_licks'].values[m].mean()),
            'mean_cons_licks': float(mdf['num_consumption_lick'].values[m].mean()),
            'reward_rate': float(mdf['rew_bin'].values[m].mean()),
            'mean_pos': float(pos[m].mean()),
            'next_miss_rate': float(np.nanmean(mdf['next_miss'].values[m])),
        })
    sb = pd.DataFrame(rows)
    reactive = int(sb['hist_norm'].idxmin())     # lowest history weight
    satiated_pos = int(sb['mean_pos'].idxmax())  # latest in session
    flags = {
        'reactive_is_shortest_wait': bool(sb.loc[reactive, 'mean_wait'] == sb['mean_wait'].min()),
        'reactive_is_earliest': bool(sb.loc[reactive, 'mean_pos'] == sb['mean_pos'].min()),
        'reactive_is_most_bg_licks': bool(sb.loc[reactive, 'mean_bg_licks'] == sb['mean_bg_licks'].max()),
        'reactive_is_most_cons_licks': bool(sb.loc[reactive, 'mean_cons_licks'] == sb['mean_cons_licks'].max()),
        # rank correlations across states (negative = reactive↔short-wait/early as predicted)
        'corr_histnorm_wait': float(sb['hist_norm'].corr(sb['mean_wait'])) if K > 1 else np.nan,
        'corr_histnorm_pos': float(sb['hist_norm'].corr(sb['mean_pos'])) if K > 1 else np.nan,
        'satiated_pos_gap': float(sb['mean_pos'].max() - sb['mean_pos'].min()),
    }
    return sb, flags


def fit_mouse(mouse, mdf):
    """Full per-mouse pipeline: CV K-selection, final fits, labels, falsifier,
    and behavioral state validation."""
    grp = mdf['group'].iloc[0]
    mdf = mdf.copy()
    # within-sequence (block-aware) position 0..1 for the satiety/reactive test
    mdf['_pos'] = mdf.groupby(list(SEQ_KEYS))['session_trial_num'].transform(
        lambda s: s.rank(pct=True))

    X = StandardScaler().fit_transform(mdf[INPUTS].values)
    if TARGET == 'short_long':
        # absolute level: above/below this mouse's median wait (stable trait)
        y = (mdf['time_waited'].values > mdf['time_waited'].median()).astype(float)
    elif TARGET == 'logwait':
        # continuous: z-scored log(wait) — the full magnitude (Gaussian emission)
        lw = mdf['log_wait'].values
        y = (lw - lw.mean()) / (lw.std() + 1e-8)
    else:
        y = mdf['direction'].values.astype(float)
    seq_ids = mdf.groupby(list(SEQ_KEYS), sort=False).ngroup().values   # block = chain
    cv_groups = mdf['dir'].astype('category').cat.codes.values          # hold out sessions
    if len(np.unique(cv_groups)) < MIN_SESSIONS or len(mdf) < MIN_TRIALS:
        return None

    cvll = {K: _cv_loglik(X, y, seq_ids, cv_groups, K) for K in KS}
    K_star = max(cvll, key=cvll.get)

    # --- training-quality metrics ------------------------------------------------
    cvll_glm = _cv_baseline_loglik(X, y, cv_groups)   # single GLM, no states
    ll_null = _null_loglik(y)                         # intercept-only
    pseudo_r2 = 1.0 - cvll[K_star] / ll_null          # McFadden-style (held-out)
    lift_states = cvll[K_star] - cvll_glm             # benefit of hidden states

    weights_rows, sel = [], {'mouse': mouse, 'group': grp,
                             'n_trials': len(mdf), 'n_sessions': len(np.unique(cv_groups)),
                             'n_blocks': len(np.unique(seq_ids)),
                             'cvll_K2': cvll[2], 'cvll_K3': cvll[3],
                             'cvll_glm_K1': cvll_glm, 'cvll_null': ll_null,
                             'pseudo_r2': pseudo_r2, 'lift_states': lift_states,
                             'K_chosen': K_star}
    chosen, behav_rows = {}, []
    for K in KS:
        m = MODEL_CLS(K=K, seed=0, **FINAL_KW).fit(X, y, seq_ids)
        rows, fals, gamma, viterbi = _state_summary(m, X, y, seq_ids, INPUTS)
        hist_norms = [r['hist_norm'] for r in rows]
        for r in rows:
            r.update({'mouse': mouse, 'group': grp, 'K': K})
        weights_rows.extend(rows)
        if K == K_star:
            sb, flags = _state_behavior(mdf, viterbi, K, hist_norms)
            sb['mouse'], sb['group'], sb['K'] = mouse, grp, K
            behav_rows = sb.to_dict('records')
            chosen = dict(gamma=gamma, viterbi=viterbi)
            sel.update(fals); sel.update(flags)

    sel['falsifier_triggered'] = bool(sel['hist_norm_range'] < FALSIFIER_TThr)

    # per-trial labels (chosen K)
    labels = mdf[['mouse', 'group', 'dir', 'block_num', 'session_trial_num']].copy()
    labels['K_chosen'] = K_star
    labels['state'] = chosen['viterbi']
    for k in range(K_star):
        labels[f'p_state{k}'] = chosen['gamma'][:, k]
    return {'sel': sel, 'weights': weights_rows, 'labels': labels, 'behav': behav_rows}


# =============================================================================
# Plotting
# =============================================================================

def plot_model_selection(sel_df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for g in C.GROUP_ORDER:
        s = sel_df[sel_df['group'] == g]
        for _, r in s.iterrows():
            ax1.plot([0, 1], [r['cvll_K2'], r['cvll_K3']], color=C.PALETTE[g],
                     alpha=0.4, lw=1)
        ax1.scatter([0] * len(s), s['cvll_K2'], color=C.PALETTE[g], s=25)
        ax1.scatter([1] * len(s), s['cvll_K3'], color=C.PALETTE[g], s=25,
                    label=C.GROUP_LABELS[g])
    ax1.set_xticks([0, 1]); ax1.set_xticklabels(['K=2', 'K=3'])
    ax1.set_ylabel('CV log-likelihood per trial (session held out)')
    ax1.set_title('Model selection: K=2 vs K=3'); ax1.legend(frameon=False)

    # chosen-K counts
    width = 0.35
    for j, g in enumerate(C.GROUP_ORDER):
        s = sel_df[sel_df['group'] == g]
        counts = [(s['K_chosen'] == K).sum() for K in KS]
        ax2.bar(np.arange(len(KS)) + (j - 0.5) * width, counts, width,
                color=C.PALETTE[g], label=C.GROUP_LABELS[g])
    ax2.set_xticks(range(len(KS))); ax2.set_xticklabels([f'K={K}' for K in KS])
    ax2.set_ylabel('# mice'); ax2.set_title('Chosen K (max CV LL)')
    ax2.legend(frameon=False)
    fig.tight_layout()
    out = os.path.join(C.FIG_DIR, f'task6_model_selection{OUT_SUFFIX}.png')
    fig.savefig(out, dpi=200); plt.close(fig); print(f"  saved {out}")


def plot_falsifier(sel_df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    rng = np.random.default_rng(C.RANDOM_SEED)
    for i, g in enumerate(C.GROUP_ORDER):
        s = sel_df[sel_df['group'] == g]
        v = s['hist_norm_range'].values
        x = i + (rng.random(len(v)) - 0.5) * 0.25
        ax1.scatter(x, v, color=C.PALETTE[g], s=32, alpha=0.7, edgecolor='none')
        ax1.errorbar(i, np.mean(v), yerr=C.sem(v), fmt='o', color='k', ms=9,
                     capsize=5, markerfacecolor=C.PALETTE[g])
    ax1.axhline(FALSIFIER_TThr, color='red', ls='--', lw=1,
                label=f'falsifier threshold ({FALSIFIER_TThr})')
    ax1.set_xticks(range(len(C.GROUP_ORDER)))
    ax1.set_xticklabels([C.GROUP_LABELS[g] for g in C.GROUP_ORDER])
    ax1.set_ylabel('across-state range of |outcome-history weight|')
    ax1.set_title('Falsifier: do states differ in history weighting?')
    ax1.legend(frameon=False, fontsize=8)

    # contiguity: stickiness vs chance
    for i, g in enumerate(C.GROUP_ORDER):
        s = sel_df[sel_df['group'] == g]
        x = i + (rng.random(len(s)) - 0.5) * 0.25
        ax2.scatter(x, s['stickiness'], color=C.PALETTE[g], s=32, alpha=0.7,
                    edgecolor='none', label=f'{C.GROUP_LABELS[g]} observed')
        ax2.scatter(x, s['chance_stickiness'], color='gray', s=18, alpha=0.5,
                    marker='_')
    ax2.set_xticks(range(len(C.GROUP_ORDER)))
    ax2.set_xticklabels([C.GROUP_LABELS[g] for g in C.GROUP_ORDER])
    ax2.set_ylabel('P(state_t = state_{t-1})')
    ax2.set_title('Temporal contiguity: observed (color) vs chance (gray)')
    ax2.set_ylim(0, 1)
    fig.tight_layout()
    out = os.path.join(C.FIG_DIR, f'task6_falsifier_contiguity{OUT_SUFFIX}.png')
    fig.savefig(out, dpi=200); plt.close(fig); print(f"  saved {out}")


def plot_state_weights(weights_df, sel_df):
    """Mean per-state GLM weights at K=3, states aligned within mouse by intercept
    (high intercept = reactive candidate). Descriptive — alignment is heuristic."""
    feats = ['intercept'] + INPUTS
    fig, axes = plt.subplots(1, len(C.GROUP_ORDER),
                             figsize=(7 * len(C.GROUP_ORDER), 5), sharey=True)
    for ax, g in zip(axes, C.GROUP_ORDER):
        mice = sel_df[sel_df['group'] == g]['mouse']
        w3 = weights_df[(weights_df['group'] == g) & (weights_df['K'] == 3)
                        & weights_df['mouse'].isin(mice)]
        aligned = []
        for mouse, md in w3.groupby('mouse'):
            md = md.sort_values('intercept', ascending=False).reset_index(drop=True)
            md['slot'] = md.index    # 0=highest intercept ... 2=lowest
            aligned.append(md)
        aligned = pd.concat(aligned)
        slot_names = {0: 'hi-intercept\n(reactive?)', 1: 'mid', 2: 'lo-intercept'}
        xpos = np.arange(len(feats))
        for slot in range(3):
            mean_w = [aligned[aligned['slot'] == slot][f].mean() for f in feats]
            ax.plot(xpos, mean_w, marker='o', label=slot_names[slot])
        ax.axhline(0, color='gray', ls=':', lw=1)
        ax.set_xticks(xpos); ax.set_xticklabels(feats, rotation=45, ha='right', fontsize=8)
        ax.set_title(f'{C.GROUP_LABELS[g]} — mean K=3 state weights')
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel('GLM weight (standardized inputs)')
    fig.suptitle('Per-state GLM weight fingerprints (states sorted by intercept within mouse)',
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(C.FIG_DIR, f'task6_state_weights{OUT_SUFFIX}.png')
    fig.savefig(out, dpi=200); plt.close(fig); print(f"  saved {out}")


def plot_state_validation(behav_df, sel_df):
    """Do states with low reward-history weight also have short waits & early position?

    Each point = one state of one mouse (chosen-K model). If the reactive/engaged
    story holds, history-weight should rise with mean wait and with later session
    position (positive slopes)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (xcol, xlab) in zip(axes, [('mean_wait', 'state mean wait (s)'),
                                       ('mean_pos', 'state mean within-session position')]):
        for g in C.GROUP_ORDER:
            b = behav_df[behav_df['group'] == g]
            ax.scatter(b[xcol], b['hist_norm'], color=C.PALETTE[g], s=28, alpha=0.6,
                       edgecolor='none', label=C.GROUP_LABELS[g])
        x = behav_df[xcol].values
        yv = behav_df['hist_norm'].values
        ok = np.isfinite(x) & np.isfinite(yv)
        if ok.sum() > 2:
            r = np.corrcoef(x[ok], yv[ok])[0, 1]
            ax.set_title(f'history-weight vs {xlab}\n(pooled state-level r={r:+.2f})')
        ax.set_xlabel(xlab); ax.set_ylabel('state |reward-history weight|')
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle('State-identity validation: low-history states = short-wait / early '
                 '(reactive)?', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(C.FIG_DIR, f'task6_state_validation{OUT_SUFFIX}.png')
    fig.savefig(out, dpi=200); plt.close(fig); print(f"  saved {out}")


def plot_canonical_profile(behav_df):
    """The primary identity result: rank each mouse's K=3 states by mean wait, then
    profile them. A single linear corr is mis-specified (history-weight is inverted-U),
    so we show the full short/mid/long profile per behavioural measure, per group."""
    b = behav_df[behav_df['K'] == 3].copy()
    if b.empty:
        return
    b['wait_rank'] = b.groupby('mouse')['mean_wait'].rank(method='first').astype(int) - 1
    names = ['short\n(reactive)', 'mid\n(engaged)', 'long\n(timed)']
    measures = [('mean_wait', 'mean wait (s)'),
                ('hist_norm', 'reward-history weight'),
                ('mean_bg_licks', 'bg licks (impulsivity)'),
                ('reward_rate', 'reward fraction'),
                ('mean_pos', 'within-session position')]
    fig, axes = plt.subplots(1, len(measures), figsize=(4 * len(measures), 4.2))
    for ax, (col, lab) in zip(axes, measures):
        for g in C.GROUP_ORDER:
            bg = b[b['group'] == g]
            mean = [bg[bg['wait_rank'] == r][col].mean() for r in range(3)]
            sem = [C.sem(bg[bg['wait_rank'] == r][col].values) for r in range(3)]
            ax.errorbar(range(3), mean, yerr=sem, marker='o', color=C.PALETTE[g],
                        capsize=4, label=C.GROUP_LABELS[g])
        ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=8)
        ax.set_title(lab, fontsize=10)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle('Task 6 canonical 3-state profile (states ranked by wait within mouse; '
                 'mean±SEM across mice)', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = os.path.join(C.FIG_DIR, f'task6_canonical_profile{OUT_SUFFIX}.png')
    fig.savefig(out, dpi=200); plt.close(fig); print(f"  saved {out}")


# =============================================================================
# Main
# =============================================================================

def main():
    trials = C.load_trials(cols=t5.PREDICTORS_PART2_COLS + EXTRA_COLS,
                           verify_scale=False, drop_stall=False)   # build_design shifts: keep every trial
    df, _ = t5.build_design(trials, seq_keys=SEQ_KEYS)
    mice = [(m, g) for m, g in df.groupby('mouse')]
    print(f"Fitting GLM-HMM for {len(mice)} mice "
          f"(K={KS}, {CV_FOLDS}-fold CV, seq={SEQ_KEYS}, {len(INPUTS)} inputs)...")

    n_jobs = max(1, (os.cpu_count() or 4) - 2)
    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(fit_mouse)(m, mdf) for m, mdf in mice)
    results = [r for r in results if r is not None]

    sel_df = pd.DataFrame([r['sel'] for r in results])
    weights_df = pd.DataFrame([w for r in results for w in r['weights']])
    labels_df = pd.concat([r['labels'] for r in results], ignore_index=True)
    behav_df = pd.DataFrame([b for r in results for b in r['behav']])

    sel_df.to_csv(os.path.join(C.RESULTS_DIR, f'task6_model_selection{OUT_SUFFIX}.csv'), index=False)
    weights_df.to_csv(os.path.join(C.RESULTS_DIR, f'task6_state_weights{OUT_SUFFIX}.csv'), index=False)
    behav_df.to_csv(os.path.join(C.RESULTS_DIR, f'task6_state_behavior{OUT_SUFFIX}.csv'), index=False)
    labels_df.to_csv(os.path.join(C.RESULTS_DIR, f'trial_modes{OUT_SUFFIX}.csv'), index=False)
    print(f"\nSaved trial_modes.csv ({len(labels_df):,} labeled trials), "
          f"task6_state_weights.csv, task6_state_behavior.csv, task6_model_selection.csv")

    print("\n=== Model selection (chosen K by CV log-likelihood) ===")
    for g in C.GROUP_ORDER:
        s = sel_df[sel_df['group'] == g]
        kc = s['K_chosen'].value_counts().to_dict()
        print(f"  {C.GROUP_LABELS[g]}: K=2 {kc.get(2,0)}, K=3 {kc.get(3,0)} mice")

    print("\n=== Training quality (held-out) ===")
    for g in C.GROUP_ORDER:
        s = sel_df[sel_df['group'] == g]
        print(f"  {C.GROUP_LABELS[g]}: pseudo-R² {s['pseudo_r2'].mean():.3f} | "
              f"CV-LL/trial {s[['cvll_K2','cvll_K3']].max(axis=1).mean():.3f} "
              f"(null {s['cvll_null'].mean():.3f}, single-GLM {s['cvll_glm_K1'].mean():.3f}) | "
              f"state lift {s['lift_states'].mean():+.4f}")

    print("\n=== Falsifier: do states differ in outcome-history weights? ===")
    for g in C.GROUP_ORDER:
        s = sel_df[sel_df['group'] == g]
        trig = int(s['falsifier_triggered'].sum())
        print(f"  {C.GROUP_LABELS[g]}: mean across-state |history-weight| range "
              f"{s['hist_norm_range'].mean():.3f} | falsifier triggered "
              f"{trig}/{len(s)} mice | mean stickiness {s['stickiness'].mean():.3f} "
              f"(chance {s['chance_stickiness'].mean():.3f})")

    print("\n=== State-identity validation (reactive = lowest history weight) ===")
    print("  Prediction: reactive state also has shortest waits / earliest in session"
          " / most licking.")
    for g in C.GROUP_ORDER:
        s = sel_df[sel_df['group'] == g]
        n = len(s)
        print(f"  {C.GROUP_LABELS[g]} (n={n}): reactive-state is also "
              f"shortest-wait {int(s['reactive_is_shortest_wait'].sum())}/{n}, "
              f"earliest {int(s['reactive_is_earliest'].sum())}/{n}, "
              f"most-bg-licks {int(s['reactive_is_most_bg_licks'].sum())}/{n}, "
              f"most-cons-licks {int(s['reactive_is_most_cons_licks'].sum())}/{n} mice | "
              f"corr(histW,wait) {s['corr_histnorm_wait'].mean():+.2f}, "
              f"corr(histW,pos) {s['corr_histnorm_pos'].mean():+.2f}")

    plot_model_selection(sel_df)
    plot_falsifier(sel_df)
    plot_state_weights(weights_df, sel_df)
    plot_state_validation(behav_df, sel_df)
    plot_canonical_profile(behav_df)


if __name__ == '__main__':
    main()
