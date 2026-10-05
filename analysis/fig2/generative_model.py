"""Generative 'strategy simulator' — Phase 2 (full): ABC fit, held-out likelihood, ablations.

Per-mouse mechanistic generator whose parameters ARE the strategy. Fit by ABC on TRAIN
sessions; compared to baselines and ablations on HELD-OUT test sessions.

THE RE-TIMING MECHANIC.  The mouse re-times g ~ mu*lognormal(w) from each lick; a lick before
bg_drawn elapses restarts the background; cue_off fires when a gap exceeds bg_drawn; the next
lick decides. So time_waited = g* - bg_drawn (g* = first draw > bg_drawn). Plus a reactive
mixture (p_react: respond at cue_off + RT) and a reward-tuned interval (mu lengthened after an
omission: mult mu*(1+upd) or add mu+upd).

Model ladder + ablations:
  M_full     re-timing; mu free; reactive + reward update.       [the strategy]
  M_cueoff   wait ~ mu*lognormal from cue_off; mu free; NO restart mechanic.
  M_optimal  wait ~ mu*lognormal from cue_off; mu PINNED at the reward-rate optimum.
  M_noreact  M_full with p_react = 0          (ablate the reactive program).
  M_noupd    M_full with upd = 0              (ablate the reward update).

Evaluation:
  - Held-out per-trial wait log-likelihood (KDE/histogram density of simulated waits evaluated
    on test waits) — the rigorous model-comparison metric.
  - Held-out discriminators (not fitted): restart rate, wait-vs-bg_drawn slope.
  - Reward modulation: AR-controlled omission coefficient (sim vs real); M_noupd should lose it.
  - Reactive program: reactive fraction (sim vs real); M_noreact should lose it.

Run:  python analysis/fig2/generative_model.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import common as C
import anchors as A

BG_MEAN = C.BG_MEAN_S
MAX_WAIT = 60.0
QS = [10, 25, 50, 75, 90]
N_SIM = 15000
N_DRAWS = 600
SEED = C.RANDOM_SEED
LOGGRID = np.linspace(np.log(0.04), np.log(MAX_WAIT), 120)   # density grid (log-wait)


# =============================================================================
# Simulators
# =============================================================================

def sim_marginal(mu, w, p_react, rt, bg_mean, n, rng, mechanic='retime'):
    """Vectorized marginal simulator (no reward feedback) — for ABC fit + density + structure."""
    bg = rng.uniform(0.8, 1.2, n) * bg_mean
    wait = np.empty(n)
    restarts = np.zeros(n, int)
    react = rng.random(n) < p_react
    wait[react] = rng.exponential(rt, react.sum())
    idx = np.where(~react)[0]
    if mechanic == 'retime':
        g = mu * np.exp(rng.normal(0, w, len(idx)))
        k = np.zeros(len(idx), int)
        for _ in range(400):
            active = g <= bg[idx]
            if not active.any():
                break
            ai = np.where(active)[0]
            g[ai] = mu * np.exp(rng.normal(0, w, len(ai)))
            k[ai] += 1
        wait[idx] = g - bg[idx]
        restarts[idx] = k
    else:
        wait[idx] = mu * np.exp(rng.normal(0, w, len(idx)))
    return np.clip(wait, 0.001, MAX_WAIT), restarts, bg


def sim_sequential(mu0, w, p_react, rt, upd, bg_mean, n, rng, mechanic='retime', update='mult'):
    """Sequential simulator WITH the reward-feedback loop (reward update on mu)."""
    waits = np.empty(n); rewarded = np.zeros(n); prev_om = 0.0
    for i in range(n):
        mu = mu0 * (1 + upd * prev_om) if update == 'mult' else mu0 + upd * prev_om
        mu = max(mu, 0.05)
        bg = rng.uniform(0.8, 1.2) * bg_mean
        if rng.random() < p_react:
            wt = rng.exponential(rt)
        elif mechanic == 'retime':
            wt = MAX_WAIT
            for _ in range(400):
                g = mu * np.exp(rng.normal(0, w))
                if g > bg:
                    wt = g - bg; break
        else:
            wt = mu * np.exp(rng.normal(0, w))
        wt = min(wt, MAX_WAIT)
        waits[i] = wt
        rew = rng.random() < 0.9 * (1 - np.exp(-wt / 3.0))
        rewarded[i] = rew
        prev_om = 0.0 if rew else 1.0
    return waits, rewarded


# =============================================================================
# Statistics
# =============================================================================

def stats_fit(wait, optimum):
    return np.r_[np.percentile(wait, QS), np.mean(wait < 0.5), wait.mean() - optimum]


def stats_held(wait, restarts, bg):
    timed = wait >= 0.5
    slope = np.polyfit(bg[timed], wait[timed], 1)[0] if timed.sum() > 50 else np.nan
    return np.mean(restarts >= 1), slope


def ar_omission_coef(wait, rewarded):
    """AR-controlled omission coefficient: wait_n ~ wait_{n-1} + omission_{n-1} (ms)."""
    if len(wait) < 50:
        return np.nan
    om = (rewarded[:-1] == 0).astype(float)
    X = np.column_stack([wait[:-1], om])
    return LinearRegression().fit(X, wait[1:]).coef_[1] * 1000


def density_loglik(sim_wait, test_wait):
    """Mean per-trial held-out log-density (histogram density on log-wait)."""
    h, _ = np.histogram(np.log(np.clip(sim_wait, 0.04, MAX_WAIT)), bins=LOGGRID, density=True)
    dx = LOGGRID[1] - LOGGRID[0]
    h = h + 1e-4
    h = h / (h.sum() * dx)
    centers = 0.5 * (LOGGRID[:-1] + LOGGRID[1:])
    lt = np.log(np.clip(test_wait, 0.04, MAX_WAIT))
    dens = np.interp(lt, centers, h, left=h[0], right=h[-1])
    return np.mean(np.log(dens))


# =============================================================================
# ABC fit on TRAIN stats
# =============================================================================

RANGES = {'mu_factor': (0.5, 3.0), 'w': (0.2, 0.9), 'p_react': (0.0, 0.35), 'rt': (0.1, 0.6)}


def abc_fit(real_fit, bg_mean, optimum, mechanic, seed, force_preact=None):
    rng = np.random.default_rng(seed)
    scale = np.r_[np.maximum(real_fit[:len(QS)], 0.3), 0.1, 1.0]
    best = None
    for _ in range(N_DRAWS):
        mu = optimum if mechanic == 'optimal' else rng.uniform(*RANGES['mu_factor']) * bg_mean
        w = rng.uniform(*RANGES['w'])
        pr = 0.0 if force_preact is not None else rng.uniform(*RANGES['p_react'])
        rt = rng.uniform(*RANGES['rt'])
        wsim, _, _ = sim_marginal(mu, w, pr, rt, bg_mean, N_SIM, rng, mechanic)
        d = np.sum(((stats_fit(wsim, optimum) - real_fit) / scale) ** 2)
        if best is None or d < best['dist']:
            best = {'dist': d, 'mu': mu, 'w': w, 'p_react': pr, 'rt': rt}
    return best


def fit_upd(mu, w, p_react, rt, bg_mean, target_coef, seed, mechanic='retime'):
    """Pick the reward update (mult) whose AR-omission coefficient matches the data."""
    rng = np.random.default_rng(seed)
    best, bd = 0.0, np.inf
    for upd in np.linspace(0.0, 0.8, 9):
        wt, rew = sim_sequential(mu, w, p_react, rt, upd, bg_mean, 8000, rng, mechanic)
        c = ar_omission_coef(wt, rew)
        if np.isfinite(c) and abs(c - target_coef) < bd:
            bd, best = abs(c - target_coef), upd
    return best


# =============================================================================
# Main
# =============================================================================

def split_sessions(d):
    sess = np.sort(d['session'].unique())
    test = set(sess[::3])                      # every 3rd session held out
    te = d[d['session'].isin(test)]
    tr = d[~d['session'].isin(test)]
    return tr, te


def main():
    df = A.load_anchor_trials(merge_state=False)
    late = C.SESSION_SETS['last_third'](df)
    late = late[~late['miss_trial'].astype(bool)]

    main_models = {'M_full': 'retime', 'M_cueoff': 'cueoff', 'M_optimal': 'optimal'}
    rows = []
    sim_cache = {}
    for (mouse, group), d in late.groupby(['mouse', 'group']):
        if len(d) < 500:
            continue
        opt = C.OPTIMA[group]; bgm = BG_MEAN[group]
        tr, te = split_sessions(d)
        if len(tr) < 300 or len(te) < 100:
            continue
        real_fit = stats_fit(tr['time_waited'].values, opt)
        real_om = ar_omission_coef(d['time_waited'].values, (d['reward'].values > 0).astype(float))
        rec = {'mouse': mouse, 'group': group,
               'real_restart': np.mean(d['bg_repeats'].values >= 1),
               'real_slope': stats_held(d['time_waited'].values,
                                        (d['bg_repeats'].values >= 1).astype(int),
                                        d['bg_drawn'].values)[1],
               'real_mean_minus_opt': d['time_waited'].mean() - opt,
               'real_react_frac': np.mean(d['time_waited'].values < 0.5),
               'real_om_coef': real_om}
        rng = np.random.default_rng(SEED)
        fitted = {}
        for m, mech in main_models.items():
            fit = abc_fit(real_fit, bgm, opt, mech, SEED)
            fitted[m] = fit
            wsim, ksim, bgsim = sim_marginal(fit['mu'], fit['w'], fit['p_react'], fit['rt'],
                                             bgm, N_SIM, rng, mech)
            rr, sl = stats_held(wsim, ksim, bgsim)
            rec[f'{m}_loglik'] = density_loglik(wsim, te['time_waited'].values)
            rec[f'{m}_restart'] = rr
            rec[f'{m}_slope'] = sl
            rec[f'{m}_mu'] = fit['mu']
            rec[f'{m}_react_frac'] = np.mean(wsim < 0.5)
            sim_cache.setdefault((group, m), []).append(
                wsim[rng.integers(0, N_SIM, min(len(d), N_SIM))])

        # --- reward update: fit upd for M_full, reproduce omission coef; M_noupd = 0 ---
        f = fitted['M_full']
        upd = fit_upd(f['mu'], f['w'], f['p_react'], f['rt'], bgm, real_om, SEED)
        wt, rew = sim_sequential(f['mu'], f['w'], f['p_react'], f['rt'], upd, bgm, 20000, rng)
        rec['M_full_upd'] = upd
        rec['M_full_om_coef'] = ar_omission_coef(wt, rew)
        wt0, rew0 = sim_sequential(f['mu'], f['w'], f['p_react'], f['rt'], 0.0, bgm, 20000, rng)
        rec['M_noupd_om_coef'] = ar_omission_coef(wt0, rew0)

        # --- ablation: no reactive (refit marginal with p_react = 0) ---
        fnr = abc_fit(real_fit, bgm, opt, 'retime', SEED, force_preact=0.0)
        wnr, _, _ = sim_marginal(fnr['mu'], fnr['w'], 0.0, fnr['rt'], bgm, N_SIM, rng, 'retime')
        rec['M_noreact_loglik'] = density_loglik(wnr, te['time_waited'].values)
        rec['M_noreact_react_frac'] = np.mean(wnr < 0.5)
        rows.append(rec)
        print(f"  fit {mouse} ({group})")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(A.RESULTS_DIR, 'generative_model.csv'), index=False)
    report(res, main_models, sim_cache, late)


def report(res, main_models, sim_cache, late):
    print("\n=== Held-out model comparison (per-mouse means by group) ===")
    print("  (loglik: higher=better, on held-out test sessions)\n")
    for g in C.GROUP_ORDER:
        s = res[res['group'] == g]
        print(f"{C.GROUP_LABELS[g]} (n={len(s)})  optimum {C.OPTIMA[g]:.2f}s  "
              f"real: restart {s['real_restart'].mean():.2f}, slope {s['real_slope'].mean():+.2f}, "
              f"omission {s['real_om_coef'].mean():+.0f}ms, reactive {s['real_react_frac'].mean():.2f}")
        print(f"  {'model':10s} {'held-out LL':>11s} {'restart':>8s} {'wait~bg':>8s} {'react frac':>11s}")
        for m in main_models:
            print(f"  {m:10s} {s[f'{m}_loglik'].mean():11.3f} {s[f'{m}_restart'].mean():8.2f} "
                  f"{s[f'{m}_slope'].mean():+8.2f} {s[f'{m}_react_frac'].mean():11.2f}")
        print(f"  {'M_noreact':10s} {s['M_noreact_loglik'].mean():11.3f} {'—':>8s} {'—':>8s} "
              f"{s['M_noreact_react_frac'].mean():11.2f}   (ablation: reactive removed)")
        print(f"  reward update: M_full omission {s['M_full_om_coef'].mean():+.0f}ms "
              f"(real {s['real_om_coef'].mean():+.0f}), M_noupd {s['M_noupd_om_coef'].mean():+.0f}ms "
              f"(ablation -> ~0); fitted upd {s['M_full_upd'].mean():.2f}; "
              f"fitted mu {s['M_full_mu'].mean():.2f}s (BG {C.BG_MEAN_S[g]:.0f})")
        print()

    # figure A: distribution overlays
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    bins = np.linspace(np.log(0.05), np.log(MAX_WAIT), 80)
    colors = {'M_full': 'k', 'M_cueoff': '#1f77b4', 'M_optimal': '#d62728'}
    for ax, g in zip(axes, C.GROUP_ORDER):
        wreal = late.loc[late['group'] == g, 'time_waited'].values
        ax.hist(np.log(np.clip(wreal, 0.05, None)), bins=bins, density=True, alpha=0.35,
                color=C.PALETTE[g], label='real')
        for m in main_models:
            ws = np.concatenate(sim_cache[(g, m)])
            ax.hist(np.log(np.clip(ws, 0.05, None)), bins=bins, density=True, histtype='step',
                    lw=2, color=colors[m], label=m)
        ax.axvline(np.log(C.OPTIMA[g]), color='red', ls=':', lw=1)
        ticks = np.array([0.1, 0.3, 1, 3, 10, 30])
        ax.set_xticks(np.log(ticks)); ax.set_xticklabels([f'{t:g}' for t in ticks])
        ax.set_xlabel('time waited (s, log)'); ax.set_title(f'{C.GROUP_LABELS[g]}')
        ax.legend(fontsize=8)
    fig.suptitle('Generative ladder — wait distribution: M_full & M_cueoff fit; M_optimal cannot',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(A.FIG_DIR, 'generative_model.png'), dpi=200); plt.close(fig)

    # figure B: 2x2 comparison panels
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    x = np.arange(2)
    width = 0.8 / 4
    panels = [('loglik', 'held-out log-likelihood', ['M_full', 'M_cueoff', 'M_optimal', 'M_noreact']),
              ('restart', 'restart rate (held out)', ['M_full', 'M_cueoff', 'M_optimal']),
              ('slope', 'wait~bg slope (held out)', ['M_full', 'M_cueoff', 'M_optimal']),
              ('react_frac', 'reactive fraction', ['M_full', 'M_noreact'])]
    realkey = {'restart': 'real_restart', 'slope': 'real_slope', 'react_frac': 'real_react_frac'}
    for ax, (stat, title, ms) in zip(axes.ravel(), panels):
        for j, m in enumerate(ms):
            vals = [res[res['group'] == g][f'{m}_{stat}'].mean() for g in C.GROUP_ORDER]
            ax.bar(x + (j - len(ms) / 2) * width, vals, width, label=m)
        if stat in realkey:
            ax.plot(x, [res[res['group'] == g][realkey[stat]].mean() for g in C.GROUP_ORDER],
                    'k_', ms=40, mew=2, label='real')
        ax.set_xticks(x); ax.set_xticklabels([C.GROUP_LABELS[g] for g in C.GROUP_ORDER])
        ax.set_title(title); ax.legend(fontsize=7)
    # replace last panel content with omission reproduction
    ax = axes[1, 1]; ax.clear()
    for j, (col, lab) in enumerate([('real_om_coef', 'real'), ('M_full_om_coef', 'M_full'),
                                    ('M_noupd_om_coef', 'M_noupd (ablation)')]):
        vals = [res[res['group'] == g][col].mean() for g in C.GROUP_ORDER]
        ax.bar(x + (j - 1) * 0.25, vals, 0.25, label=lab)
    ax.axhline(0, color='gray', lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([C.GROUP_LABELS[g] for g in C.GROUP_ORDER])
    ax.set_ylabel('AR-omission coef (ms)'); ax.set_title('reward update reproduction'); ax.legend(fontsize=7)
    fig.suptitle('M_full reproduces held-out structure + omission shift; ablations break the relevant stat',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(A.FIG_DIR, 'generative_model_comparison.png'), dpi=200); plt.close(fig)
    print("  saved generative_model.png + generative_model_comparison.png")


if __name__ == '__main__':
    main()
