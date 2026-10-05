"""Item 6 — Clock-speed: additive vs multiplicative reward update.

The repo's delta_t_analysis establishes an ADDITIVE, R2M-corrected trial-to-trial update
(omission updates > reward updates). Here we ask whether the update is better described as
MULTIPLICATIVE (a proportional rescaling of the produced interval = reward speeding/slowing
the internal clock) than ADDITIVE (a fixed-millisecond shift). Two per-mouse AR(1) models on
the produced interval w (= time_waited, cue_off frame; R2M absorbed by the AR term):

    additive       : w_{n+1} = a + b*w_n        + c*1[omission_n] + e
    multiplicative : log w_{n+1} = alpha + beta*log w_n + gamma*1[omission_n] + eta
                     (gamma = fractional rescaling; the clock-speed signature)

We compare them OUT-OF-SAMPLE on the seconds scale: session-blocked 5-fold CV (whole `dir`
held out), the multiplicative prediction back-transformed with the lognormal bias
correction exp(sigma^2/2). Per-mouse dRMSE = RMSE_additive - RMSE_multiplicative; a positive
dRMSE favours multiplicative (clock-speed). Diagnostic: dw vs w_n by outcome (flat=additive,
sloped=multiplicative).

Falsifier: if additive fits as well or better out-of-sample in the majority of mice,
clock-speed is unsupported and the additive update stands.

Output: results/clock_speed_per_mouse.csv + figure clock_speed.png

Run:  python analysis/fig2/clock_speed.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

import common as C
import anchors as A

SESSION_KEY = 'last_third'
WAIT_FLOOR = 0.05        # floor (s) before log, matches task4 WAIT_FLOOR_S
MIN_PAIRS = 200
N_SPLITS = 5


def build_pairs(df):
    """Consecutive (n -> n+1) non-miss pairs within a block; outcome from trial n."""
    df = df.sort_values(['mouse', 'dir', 'block_num', 'session_trial_num'])
    out = []
    for (mouse, dir_, block), g in df.groupby(['mouse', 'dir', 'block_num']):
        g = g.reset_index(drop=True)
        w = g['time_waited'].clip(lower=WAIT_FLOOR).values
        miss = g['miss_trial'].astype(bool).values
        rew = (g['reward'].values > 0)
        adj = g['session_trial_num'].diff().shift(-1).values == 1
        for i in range(len(g) - 1):
            if miss[i] or miss[i + 1] or not adj[i]:
                continue
            out.append({'mouse': mouse, 'group': g['group'].iloc[i], 'dir': dir_,
                        'w_n': w[i], 'w_next': w[i + 1],
                        'omission': 0.0 if rew[i] else 1.0})
    return pd.DataFrame(out)


def cv_rmse(d):
    """Session-blocked CV RMSE (seconds) for additive and multiplicative models."""
    groups = d['dir'].values
    n_splits = min(N_SPLITS, d['dir'].nunique())
    if n_splits < 2:
        return np.nan, np.nan
    gkf = GroupKFold(n_splits=n_splits)
    Xa = d[['w_n', 'omission']].values
    ya = d['w_next'].values
    Xm = np.column_stack([np.log(d['w_n'].values), d['omission'].values])
    ym = np.log(d['w_next'].values)

    err_a, err_m = [], []
    for tr, te in gkf.split(Xa, ya, groups):
        # additive
        ra = LinearRegression().fit(Xa[tr], ya[tr])
        err_a.append(ya[te] - ra.predict(Xa[te]))
        # multiplicative (predict log, back-transform with bias correction)
        rm = LinearRegression().fit(Xm[tr], ym[tr])
        resid = ym[tr] - rm.predict(Xm[tr])
        sigma2 = float(np.var(resid))
        pred_s = np.exp(rm.predict(Xm[te]) + sigma2 / 2.0)
        err_m.append(d['w_next'].values[te] - pred_s)
    rmse_a = float(np.sqrt(np.mean(np.concatenate(err_a) ** 2)))
    rmse_m = float(np.sqrt(np.mean(np.concatenate(err_m) ** 2)))
    return rmse_a, rmse_m


def fit_coeffs(d):
    """Full-data omission coefficients: additive c (ms) and multiplicative gamma (fraction)."""
    ra = LinearRegression().fit(d[['w_n', 'omission']].values, d['w_next'].values)
    rm = LinearRegression().fit(
        np.column_stack([np.log(d['w_n'].values), d['omission'].values]),
        np.log(d['w_next'].values))
    return float(ra.coef_[1]), float(rm.coef_[1])   # c (s), gamma (fraction)


def main():
    df = A.load_anchor_trials(merge_state=False)
    sset = C.SESSION_SETS[SESSION_KEY](df)
    pairs = build_pairs(sset)
    print(f"[Item 6] {len(pairs):,} consecutive non-miss pairs\n")

    rows = []
    for (mouse, group), d in pairs.groupby(['mouse', 'group']):
        if len(d) < MIN_PAIRS:
            continue
        rmse_a, rmse_m = cv_rmse(d)
        c_s, gamma = fit_coeffs(d)
        rows.append({'mouse': mouse, 'group': group, 'n_pairs': len(d),
                     'rmse_additive': rmse_a, 'rmse_multiplicative': rmse_m,
                     'dRMSE': rmse_a - rmse_m,
                     'add_c_ms': c_s * 1000.0, 'mult_gamma': gamma,
                     'favors_mult': (rmse_a - rmse_m) > 0})
    out = pd.DataFrame(rows)
    path = os.path.join(A.RESULTS_DIR, 'clock_speed_per_mouse.csv')
    out.to_csv(path, index=False)
    print(f"Saved {path}\n")

    print("=== additive vs multiplicative (out-of-sample, seconds) ===")
    for g in C.GROUP_ORDER:
        s = out[out['group'] == g]
        d = s['dRMSE'].dropna()
        p = wilcoxon(d)[1] if len(d) >= 5 else np.nan
        fav = int(s['favors_mult'].sum())
        verdict = 'CLOCK-SPEED supported' if (fav > len(s) / 2 and np.isfinite(p) and p < 0.05) \
            else 'clock-speed UNSUPPORTED (additive as good)'
        print(f"{C.GROUP_LABELS[g]} (n={len(s)}): mean dRMSE={d.mean():+.4f}s (p={p:.3f}); "
              f"favors mult {fav}/{len(s)}; "
              f"omission update: additive {s['add_c_ms'].mean():+.0f}ms, "
              f"mult {s['mult_gamma'].mean():+.3f} (frac)")
        print(f"    -> {verdict}")

    # diagnostic: dw vs w_n by outcome (binned)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, g in zip(axes, C.GROUP_ORDER):
        d = pairs[pairs['group'] == g].copy()
        d['dw'] = d['w_next'] - d['w_n']
        d['wn_bin'] = pd.qcut(d['w_n'].rank(method='first'), 8, labels=False)
        for om, lab, col in [(0.0, 'after reward', '#2c7fb8'), (1.0, 'after omission', '#d95f0e')]:
            sub = d[d['omission'] == om]
            agg = sub.groupby('wn_bin').agg(wn=('w_n', 'mean'), dw=('dw', 'mean'),
                                            se=('dw', C.sem))
            ax.errorbar(agg['wn'], agg['dw'], yerr=agg['se'], marker='o', color=col, label=lab)
        ax.axhline(0, color='gray', lw=0.8)
        ax.set_xlabel('w_n (s)'); ax.set_ylabel('dw = w_{n+1} - w_n (s)')
        ax.set_title(f'{C.GROUP_LABELS[g]} — update vs w_n\n(flat=additive, sloped=multiplicative)')
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fpath = os.path.join(A.FIG_DIR, 'clock_speed.png')
    fig.savefig(fpath, dpi=200); plt.close(fig)
    print(f"\n  saved {fpath}")


if __name__ == '__main__':
    main()
