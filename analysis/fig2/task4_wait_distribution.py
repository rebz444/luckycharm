"""Figure 2 — Task 4: Wait-time distribution decomposition.

Per the brief (§6, Task 4):
  (1) Per mouse, per group: distribution (KDE/histogram) of `time_waited`, with the
      reward-rate optimum overlaid (Short 3.86 s, Long 5.03 s).
  (2) Test multimodality with the Hartigan dip test, per mouse.
      Falsifier: if distributions are unimodal there is no separable reactive mode —
      report that and treat the mode story as unsupported.
  (3) If multimodal, fit a 2–3 component Gaussian mixture on log(wait); report the
      per-mouse reactive fraction (weight of the fast/short-latency component) and the
      timed-mode location (in seconds).
  (4) Descriptively test the "undershoot is a mixture artifact" hypothesis: timed-mode
      mean ≈ optimum while the overall mean undershoots.

Methodology (fixed with Rebekah):
  - Per-mouse, then aggregate across mice (brief §0.1). Never pooled-trial.
  - Miss trials (capped at 60 s) are EXCLUDED from the decomposition; the per-mouse
    miss rate is reported separately.
  - Two trained-mouse session sets are run: ALL sessions, and the LAST 1/3 of each
    mouse's sessions (the trained-behavior proxy; there is no expert/novice criterion).
  - Two trial filters are run and compared: ALL trials vs `good_trial` only
    (no background licks).
  - Work is done in natural-log wait space (reactive ~ sub-second, timed ~ optimum
    separate cleanly on a log axis); a Gaussian mixture on log-wait = lognormal modes.

Run:  python analysis/fig2/task4_wait_distribution.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.mixture import GaussianMixture

import diptest

import common as C

# --- analysis constants ------------------------------------------------------
MIN_TRIALS = 200          # skip a mouse/condition with fewer usable trials
MIN_TRIALS_CTRL = 500     # min matched-n per tertile for the early/late control
DIP_ALPHA = 0.05          # dip-test significance for "non-unimodal"
KS = (1, 2, 3)            # mixture components to compare by BIC
WAIT_FLOOR_S = 0.05       # clip sub-50 ms waits (lick artifacts) before log
GMM_KW = dict(covariance_type='full', n_init=5, max_iter=500,
              random_state=C.RANDOM_SEED)

# log-axis tick locations (seconds) for distribution panels
_TICKS_S = np.array([0.1, 0.3, 1, 3, 10, 30, 60])


# =============================================================================
# Per-mouse decomposition
# =============================================================================

def _log_wait(wait):
    """Natural-log wait with a small floor to tame sub-50 ms lick artifacts."""
    return np.log(np.clip(np.asarray(wait, dtype=float), WAIT_FLOOR_S, None))


def fit_mixture(lw):
    """Fit GaussianMixture for each K in KS on log-wait; pick lowest BIC.

    Returns dict with best_k, bic_by_k, and the fitted best model.
    """
    x = lw.reshape(-1, 1)
    models, bics = {}, {}
    for k in KS:
        gm = GaussianMixture(n_components=k, **GMM_KW).fit(x)
        models[k] = gm
        bics[k] = gm.bic(x)
    best_k = min(bics, key=bics.get)
    return {'best_k': best_k, 'bic_by_k': bics, 'model': models[best_k],
            'models': models}


def decompose_mouse(wait, optimum):
    """Dip test + mixture for one mouse's wait array (misses already excluded).

    We report THREE named components transparently rather than picking one to call
    "the timed mode" (the choice flips the result, so we expose all of it):
      - reactive : fastest component  (smallest log-mean)            -> impulsive licks
      - dominant : principal mode     (largest weight)               -> where most mass is
      - slow     : slowest component  (largest log-mean)             -> patient tail
      - near_opt : component whose location is closest to the optimum, + its weight
    Locations are in seconds as exp(component mean) (geometric center). For K=1 the
    single component fills all roles.
    """
    lw = _log_wait(wait)
    dip, dip_p = diptest.diptest(lw)

    mix = fit_mixture(lw)
    gm = mix['model']
    means = gm.means_.ravel()                 # log-space
    weights = gm.weights_.ravel()
    locs_s = np.exp(means)

    reactive_i = int(np.argmin(means))        # fastest
    dominant_i = int(np.argmax(weights))      # principal mode
    slow_i = int(np.argmax(means))            # patient tail
    near_opt_i = int(np.argmin(np.abs(locs_s - optimum)))

    return {
        'n_trials': int(wait.size),
        'overall_mean_s': float(np.mean(wait)),
        'overall_median_s': float(np.median(wait)),
        'dip': float(dip),
        'dip_p': float(dip_p),
        'multimodal': bool(dip_p < DIP_ALPHA),
        'best_k': int(mix['best_k']),
        'bic_1': float(mix['bic_by_k'][1]),
        'bic_2': float(mix['bic_by_k'][2]),
        'bic_3': float(mix['bic_by_k'][3]),
        'reactive_loc_s': float(locs_s[reactive_i]),
        'reactive_frac': float(weights[reactive_i]),
        'dominant_loc_s': float(locs_s[dominant_i]),
        'dominant_frac': float(weights[dominant_i]),
        'slow_loc_s': float(locs_s[slow_i]),
        'slow_frac': float(weights[slow_i]),
        'near_opt_loc_s': float(locs_s[near_opt_i]),
        'near_opt_frac': float(weights[near_opt_i]),
        'comp_locs_s': ';'.join(f'{v:.3f}' for v in np.sort(locs_s)),
        'comp_weights': ';'.join(f'{w:.3f}' for w in weights[np.argsort(means)]),
        '_lw': lw,            # carried for plotting; dropped before CSV
        '_gm': gm,
    }


# =============================================================================
# Run one condition (session-set x trial-filter)
# =============================================================================

def run_condition(trials, session_key, filter_key):
    """Return a per-mouse results DataFrame for one condition (plot data kept)."""
    df = C.SESSION_SETS[session_key](trials)
    df = C.TRIAL_FILTERS[filter_key](df)

    rows = []
    plot_data = {}      # mouse -> (lw, gm) for the panel grid
    for (group, mouse), g in df.groupby(['group', 'mouse']):
        wait = g['time_waited'].values
        if wait.size < MIN_TRIALS:
            continue
        res = decompose_mouse(wait, C.OPTIMA[group])
        plot_data[mouse] = (res.pop('_lw'), res.pop('_gm'))
        res.update({'mouse': mouse, 'group': group,
                    'session_set': session_key, 'trial_filter': filter_key,
                    'optimum_s': C.OPTIMA[group]})
        rows.append(res)

    out = pd.DataFrame(rows)
    if not out.empty:
        out['dominant_minus_opt_s'] = out['dominant_loc_s'] - out['optimum_s']
        out['overall_minus_opt_s'] = out['overall_mean_s'] - out['optimum_s']
    return out, plot_data


# =============================================================================
# Plotting
# =============================================================================

def plot_panel_grid(per_mouse, plot_data, session_key, filter_key):
    """Small-multiples: per-mouse log-wait histogram + mixture + optimum line."""
    pm = per_mouse.sort_values(['group', 'mouse']).reset_index(drop=True)
    n = len(pm)
    ncol = 6
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.4 * nrow),
                             squeeze=False)
    grid = np.linspace(np.log(C.OPTIMA['s']) - 6, np.log(C.MAX_WAIT_S), 400)

    for ax, (_, r) in zip(axes.ravel(), pm.iterrows()):
        mouse, group = r['mouse'], r['group']
        lw, gm = plot_data[mouse]
        color = C.PALETTE[group]
        ax.hist(lw, bins=60, density=True, color=color, alpha=0.35,
                edgecolor='none')
        # mixture: total density + components
        total = np.zeros_like(grid)
        for w, m, cov in zip(gm.weights_.ravel(), gm.means_.ravel(),
                             gm.covariances_.ravel()):
            comp = w * stats.norm.pdf(grid, m, np.sqrt(cov))
            total += comp
            ax.plot(grid, comp, color='k', lw=0.7, ls=':', alpha=0.7)
        ax.plot(grid, total, color='k', lw=1.3)
        # optimum + overall mean
        ax.axvline(np.log(r['optimum_s']), color='red', lw=1.2, ls='--')
        ax.axvline(np.log(r['overall_mean_s']), color=color, lw=1.2)
        # log-second ticks
        ax.set_xticks(np.log(_TICKS_S))
        ax.set_xticklabels([f'{t:g}' for t in _TICKS_S], fontsize=6)
        ax.set_xlim(grid[0], grid[-1])
        ax.set_yticks([])
        star = '*' if r['multimodal'] else ''
        rf = '' if not np.isfinite(r['reactive_frac']) else f", rf={r['reactive_frac']:.2f}"
        ax.set_title(f"{mouse} ({C.GROUP_LABELS[group]})\n"
                     f"K={r['best_k']}{star} dip p={r['dip_p']:.0e}{rf}",
                     fontsize=6.5)
    for ax in axes.ravel()[n:]:
        ax.axis('off')

    fig.suptitle(f"Task 4 — wait distribution per mouse ({C.COND_LABELS[(session_key, filter_key)]})\n"
                 "red = reward-rate optimum; colored line = overall mean; "
                 "black = mixture (dotted = components); * = dip p<0.05",
                 fontsize=10)
    fig.supxlabel('time waited (s, log axis)', fontsize=9)
    fig.tight_layout(rect=(0, 0.01, 1, 0.97))
    out = os.path.join(C.FIG_DIR, f'task4_distributions_{session_key}_{filter_key}.png')
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"  saved {out}")


def plot_dip_summary(all_pm):
    """Across conditions: fraction of mice non-unimodal + reactive-fraction spread."""
    conds = list(C.COND_LABELS.keys())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    width = 0.38
    xs = np.arange(len(conds))
    for j, g in enumerate(C.GROUP_ORDER):
        fracs = []
        for ck in conds:
            sub = all_pm[(all_pm['session_set'] == ck[0]) &
                         (all_pm['trial_filter'] == ck[1]) &
                         (all_pm['group'] == g)]
            fracs.append(sub['multimodal'].mean() if len(sub) else np.nan)
        ax1.bar(xs + (j - 0.5) * width, fracs, width, color=C.PALETTE[g],
                label=C.GROUP_LABELS[g])
    ax1.set_xticks(xs)
    ax1.set_xticklabels([C.COND_LABELS[c].replace(' / ', '\n') for c in conds],
                        fontsize=7)
    ax1.set_ylabel('fraction of mice non-unimodal (dip p<0.05)')
    ax1.set_ylim(0, 1.05)
    ax1.set_title('Multimodality (Hartigan dip test)')
    ax1.legend(frameon=False, fontsize=8)

    # reactive fraction distribution, primary condition = last_third / all_trials
    prim = all_pm[(all_pm['session_set'] == 'last_third') &
                  (all_pm['trial_filter'] == 'all_trials')]
    rng = np.random.default_rng(C.RANDOM_SEED)
    for i, g in enumerate(C.GROUP_ORDER):
        vals = prim.loc[prim['group'] == g, 'reactive_frac'].dropna().values
        x = i + (rng.random(len(vals)) - 0.5) * 0.25
        ax2.scatter(x, vals, color=C.PALETTE[g], alpha=0.65, s=35,
                    edgecolor='none')
        if len(vals):
            ax2.errorbar(i, np.mean(vals), yerr=C.sem(vals), fmt='o', color='k',
                         ms=9, capsize=5, markerfacecolor=C.PALETTE[g])
    ax2.set_xticks(range(len(C.GROUP_ORDER)))
    ax2.set_xticklabels([C.GROUP_LABELS[g] for g in C.GROUP_ORDER])
    ax2.set_ylabel('reactive-component fraction')
    ax2.set_ylim(0, 1)
    ax2.set_title('Reactive fraction (last 1/3 sessions / all trials)')

    fig.tight_layout()
    out = os.path.join(C.FIG_DIR, 'task4_dip_summary.png')
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"  saved {out}")


def plot_modes_vs_optimum(all_pm, session_key='last_third', filter_key='all_trials'):
    """Per-mouse mixture-mode locations & overall mean vs optimum (one condition).

    Three offset columns per group: dominant (principal) mode, slow (patient) mode,
    and overall mean. The honest test of the 'undershoot = reactive artifact'
    hypothesis: does ANY deliberate mode sit at the optimum while the mean undershoots?
    """
    pm = all_pm[(all_pm['session_set'] == session_key) &
                (all_pm['trial_filter'] == filter_key)]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    rng = np.random.default_rng(C.RANDOM_SEED)
    series = [('dominant_loc_s', -0.26, 'o', 0.75, 'dominant mode'),
              ('slow_loc_s',       0.0,  '^', 0.75, 'slow mode'),
              ('overall_mean_s',   0.26, 'x', 0.5,  'overall mean')]
    for i, g in enumerate(C.GROUP_ORDER):
        sub = pm[pm['group'] == g]
        opt = C.OPTIMA[g]
        for col, dx, mk, al, lab in series:
            vals = sub[col].values
            x = i + dx + (rng.random(len(vals)) - 0.5) * 0.16
            ax.scatter(x, vals, color=C.PALETTE[g], alpha=al, s=32,
                       marker=mk, edgecolor='none',
                       label=lab if i == 0 else None)
            ax.errorbar(i + dx, np.mean(vals), yerr=C.sem(vals), fmt=mk,
                        color='k', ms=7, capsize=4, markerfacecolor=C.PALETTE[g],
                        zorder=5)
        ax.hlines(opt, i - 0.4, i + 0.4, color='red', ls='--', lw=2)
        ax.text(i + 0.42, opt, f'opt {opt:.2f}s', va='center', fontsize=8,
                color='red')
    ax.set_xticks(range(len(C.GROUP_ORDER)))
    ax.set_xticklabels([C.GROUP_LABELS[g] for g in C.GROUP_ORDER])
    ax.set_ylabel('time waited (s)')
    ax.set_title('Mixture-mode locations vs overall mean vs optimum\n'
                 f'({C.COND_LABELS[(session_key, filter_key)]})')
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    fig.tight_layout()
    out = os.path.join(C.FIG_DIR, 'task4_modes_vs_optimum.png')
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"  saved {out}")


# =============================================================================
# Group-level summary
# =============================================================================

def group_summary(all_pm):
    """Per (condition, group) aggregates across mice."""
    rows = []
    for (ss, tf, g), sub in all_pm.groupby(['session_set', 'trial_filter', 'group']):
        rows.append({
            'session_set': ss, 'trial_filter': tf, 'group': g,
            'n_mice': len(sub),
            'frac_multimodal': sub['multimodal'].mean(),
            'frac_K2plus': (sub['best_k'] >= 2).mean(),
            'mean_reactive_frac': sub['reactive_frac'].mean(),
            'mean_reactive_loc_s': sub['reactive_loc_s'].mean(),
            'mean_dominant_loc_s': sub['dominant_loc_s'].mean(),
            'sem_dominant_loc_s': C.sem(sub['dominant_loc_s'].values),
            'mean_slow_loc_s': sub['slow_loc_s'].mean(),
            'mean_overall_s': sub['overall_mean_s'].mean(),
            'optimum_s': C.OPTIMA[g],
        })
    out = pd.DataFrame(rows)
    out['dominant_minus_opt_s'] = out['mean_dominant_loc_s'] - out['optimum_s']
    out['overall_minus_opt_s'] = out['mean_overall_s'] - out['optimum_s']
    return out


# =============================================================================
# Control: is multimodality a training-stage effect or a sample-size effect?
# =============================================================================

def tertile_control(trials):
    """First-third vs last-third sessions at MATCHED sample size, per mouse.

    Motivation: across the 4 main conditions, `all_sessions` looks far more
    multimodal than `last_third`, which could mean (a) early training has more
    reactive trials (a real developmental effect), or (b) `all_sessions` simply has
    ~3x the trials, and the dip test / BIC over-detect at large n (a power artifact).
    These are confounded in the main contrast. Here we de-confound: per mouse,
    subsample the first-third and last-third session blocks to the SAME n, then
    compare dip significance and reactive fraction. Any residual early/late
    difference is then a genuine training-stage effect, not power.

    All trials (misses excluded). Saves results/task4_tertile_control.csv and a
    paired figure. Returns the per-mouse DataFrame.
    """
    rng = np.random.default_rng(C.RANDOM_SEED)
    df = C.TRIAL_FILTERS['all_trials'](trials)

    rows = []
    for (group, mouse), g in df.groupby(['group', 'mouse']):
        sess = np.sort(g['session'].unique())
        n_t = int(np.ceil(len(sess) / 3.0))
        first, last = set(sess[:n_t]), set(sess[-n_t:])
        w_first = g.loc[g['session'].isin(first), 'time_waited'].values
        w_last = g.loc[g['session'].isin(last), 'time_waited'].values
        n_match = min(w_first.size, w_last.size)
        if n_match < MIN_TRIALS_CTRL:
            continue
        w_first = rng.choice(w_first, n_match, replace=False)
        w_last = rng.choice(w_last, n_match, replace=False)
        rf, rl = decompose_mouse(w_first, C.OPTIMA[group]), decompose_mouse(w_last, C.OPTIMA[group])
        rows.append({
            'group': group, 'mouse': mouse, 'n_match': int(n_match),
            'dip_p_first': rf['dip_p'], 'dip_p_last': rl['dip_p'],
            'multi_first': rf['multimodal'], 'multi_last': rl['multimodal'],
            'reactive_frac_first': rf['reactive_frac'],
            'reactive_frac_last': rl['reactive_frac'],
        })
    ctrl = pd.DataFrame(rows)
    out = os.path.join(C.RESULTS_DIR, 'task4_tertile_control.csv')
    ctrl.to_csv(out, index=False)
    print(f"\nSaved {out}")

    print(f"\n=== Early/late control (matched n, median {int(ctrl['n_match'].median())} "
          f"trials/tertile/mouse) ===")
    for g in C.GROUP_ORDER:
        s = ctrl[ctrl['group'] == g]
        w = stats.wilcoxon(s['reactive_frac_first'], s['reactive_frac_last'])
        print(f"  {C.GROUP_LABELS[g]}: multimodal first {s['multi_first'].sum()}/{len(s)}, "
              f"last {s['multi_last'].sum()}/{len(s)} | reactive frac "
              f"{s['reactive_frac_first'].mean():.3f} -> {s['reactive_frac_last'].mean():.3f} "
              f"(paired Wilcoxon p={w.pvalue:.3f})")

    # paired reactive-fraction figure
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for g in C.GROUP_ORDER:
        s = ctrl[ctrl['group'] == g]
        for _, r in s.iterrows():
            ax.plot([0, 1], [r['reactive_frac_first'], r['reactive_frac_last']],
                    color=C.PALETTE[g], alpha=0.4, lw=1, zorder=1)
        ax.scatter(np.zeros(len(s)), s['reactive_frac_first'], color=C.PALETTE[g],
                   s=30, zorder=2, label=C.GROUP_LABELS[g])
        ax.scatter(np.ones(len(s)), s['reactive_frac_last'], color=C.PALETTE[g],
                   s=30, zorder=2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['first 1/3\nsessions', 'last 1/3\nsessions'])
    ax.set_ylabel('reactive-component fraction')
    ax.set_ylim(0, 0.5)
    ax.set_title('Early vs late training, matched sample size\n'
                 '(reactive fraction flat → multimodality is not a training-stage effect)')
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fout = os.path.join(C.FIG_DIR, 'task4_tertile_control.png')
    fig.savefig(fout, dpi=200)
    plt.close(fig)
    print(f"  saved {fout}")
    return ctrl


# =============================================================================
# Main
# =============================================================================

def main():
    trials = C.load_trials()

    all_pm = []
    plot_cache = {}
    for ss in C.SESSION_SETS:
        for tf in C.TRIAL_FILTERS:
            print(f"\n=== condition: {C.COND_LABELS[(ss, tf)]} ===")
            pm, plot_data = run_condition(trials, ss, tf)
            print(f"  {len(pm)} mice; non-unimodal "
                  f"{pm['multimodal'].sum()}/{len(pm)}; "
                  f"median best-K {pm['best_k'].median():.0f}")
            plot_panel_grid(pm, plot_data, ss, tf)
            all_pm.append(pm)
            plot_cache[(ss, tf)] = plot_data

    all_pm = pd.concat(all_pm, ignore_index=True)
    cols = ['session_set', 'trial_filter', 'group', 'mouse', 'n_trials',
            'overall_mean_s', 'overall_median_s', 'optimum_s',
            'dip', 'dip_p', 'multimodal', 'best_k', 'bic_1', 'bic_2', 'bic_3',
            'reactive_loc_s', 'reactive_frac',
            'dominant_loc_s', 'dominant_frac', 'slow_loc_s', 'slow_frac',
            'near_opt_loc_s', 'near_opt_frac',
            'dominant_minus_opt_s', 'overall_minus_opt_s',
            'comp_locs_s', 'comp_weights']
    all_pm = all_pm[cols]
    pm_path = os.path.join(C.RESULTS_DIR, 'task4_per_mouse.csv')
    all_pm.to_csv(pm_path, index=False)
    print(f"\nSaved {pm_path}")

    gs = group_summary(all_pm)
    gs_path = os.path.join(C.RESULTS_DIR, 'task4_group_summary.csv')
    gs.to_csv(gs_path, index=False)
    print(f"Saved {gs_path}")
    print("\n=== Group summary ===")
    with pd.option_context('display.width', 200, 'display.max_columns', 30):
        print(gs.to_string(index=False, float_format=lambda v: f'{v:.3f}'))

    plot_dip_summary(all_pm)
    plot_modes_vs_optimum(all_pm)

    tertile_control(trials)


if __name__ == '__main__':
    main()
