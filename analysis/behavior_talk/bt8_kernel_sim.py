"""bt8 backup -- why panel c uses the per-lag ("total") kernel, not the joint one.

    python analysis/behavior_talk/bt8_kernel_sim.py

Known-truth check. Simulated mice whose reward affects ONLY the next wait (no effect from older
outcomes), with a slow drifting state like real mice. Both kernels are fit exactly as in
bt8_reward_effect.py:

  joint ('given the trials since', cheerios dr1 / tt2a): one OLS per mouse with R, log w and
        p(w) at lags 1..5, trial number, run fixed effects.
  total ('any route', bt8 panel c): one OLS per mouse and lag with R(n-k), log w(n-k),
        p(w(n-k)), trial number, run fixed effects. Placebo: the same on a FUTURE outcome.

Generative model, per run (session), trial t:
    s_t      = rho * s_{t-1} + innovation            slow state, stationary SD sd_state
    log w_t  = mu + s_t + beta * R_{t-1} + noise     reward shortens ONLY the next wait
    R_t      ~ Bernoulli(0.9 (1 - exp(-w_t / 3)))     the task's reward function
Calibrated per cohort to the late-session data (bt6 / bt8 logs): beta = the cohort's n-1 effect
(Short -0.51, Long -0.59 log units), total SD of log wait 1.22 (0.53 log10), median wait
(Short 1.38 s, Long 1.84 s), and sd_state chosen on a grid so the lag-1 autocorrelation of log
wait matches the cohort's (Short 0.063, Long 0.173). rho = 0.98 (a ~50-trial state).

Expected if the total kernel is right: n-1 = the planted effect, n-3..n-5 = 0, placebo = 0.
n-2 is NOT expected to be 0 for the total kernel: a reward on n-2 shortens w(n-1), which makes a
reward on n-1 less likely, which lengthens w(n) -- a real knock-on through the task, not a bias.
"""

import os

import numpy as np
import pandas as pd

import bt_common as C

OUT_CSV = os.path.join(C.RESULTS_DIR, 'bt8_kernel_sim.csv')
K = 5
N_MICE = 15
N_RUNS, T = 25, 400            # per simulated mouse: 25 sessions x 400 trials (late-third scale)
RHO = 0.98
SD_TOTAL = 1.22
TARGET = {'s': dict(beta=-0.51, median=1.38, ac1=0.063),
          'l': dict(beta=-0.59, median=1.84, ac1=0.173)}


def p_rew(w):
    return 0.9 * (1 - np.exp(-w / 3))


def simulate(rng, beta, mu, sd_state, n_runs=N_RUNS, T=T):
    sd_noise = np.sqrt(max(SD_TOTAL ** 2 - sd_state ** 2, 0.05))
    s = rng.normal(0, sd_state, n_runs)
    R_prev = np.zeros(n_runs)
    ly = np.empty((n_runs, T)); R = np.empty((n_runs, T))
    for t in range(T):
        s = RHO * s + rng.normal(0, sd_state * np.sqrt(1 - RHO ** 2), n_runs)
        ly[:, t] = mu + s + beta * R_prev + rng.normal(0, sd_noise, n_runs)
        R[:, t] = rng.random(n_runs) < p_rew(np.exp(ly[:, t]))
        R_prev = R[:, t]
    return pd.DataFrame({'run': np.repeat(np.arange(n_runs), T), 't': np.tile(np.arange(T), n_runs),
                         'ly': ly.ravel(), 'R': R.ravel()})


def lag1_ac(d):
    x = d.pivot(index='run', columns='t', values='ly').to_numpy()
    x = x - x.mean(1, keepdims=True)
    return float((x[:, :-1] * x[:, 1:]).sum() / (x * x).sum())


def fit(d):
    d = d.copy()
    g = d.groupby('run')
    d['w'] = np.exp(d.ly)
    for k in list(range(1, K + 1)) + [-k for k in range(1, K + 1)]:
        d[f'R{k}'] = g.R.shift(k)
        d[f'lw{k}'] = g.ly.shift(k)
        d[f'pw{k}'] = p_rew(g.w.shift(k))

    def fe(xc):
        dd = d.dropna(subset=xc)
        X = dd[xc] - dd.groupby('run')[xc].transform('mean')
        y = dd.ly - dd.groupby('run').ly.transform('mean')
        return np.linalg.lstsq(X.to_numpy(), y.to_numpy(), rcond=None)[0]

    lags = range(1, K + 1)
    joint = fe([f'R{k}' for k in lags] + [f'lw{k}' for k in lags] + [f'pw{k}' for k in lags] + ['t'])
    out = {f'joint{k}': joint[k - 1] for k in lags}
    for k in list(lags) + [-k for k in lags]:
        out[f'total{k}'] = fe([f'R{k}', f'lw{k}', f'pw{k}', 't'])[0]
    return out


def calibrate(rng, grp):
    """Grid over the state SD so the simulated lag-1 autocorrelation matches the cohort's."""
    tg = TARGET[grp]
    mu = np.log(tg['median'])
    best = None
    for sd_state in np.linspace(0.1, 1.0, 19):
        ac = np.mean([lag1_ac(simulate(rng, tg['beta'], mu, sd_state)) for _ in range(3)])
        if best is None or abs(ac - tg['ac1']) < abs(best[1] - tg['ac1']):
            best = (sd_state, ac)
    return mu, best


def main():
    rng = np.random.default_rng(C.RANDOM_SEED)
    rows = []
    for grp in C.GROUPS:
        tg = TARGET[grp]
        mu, (sd_state, ac) = calibrate(rng, grp)
        print(f'{C.GROUP_NAME[grp]}: planted n-1 effect {100 * (np.exp(tg["beta"]) - 1):+.0f} %, '
              f'nothing older; state SD {sd_state:.2f} -> lag-1 autocorrelation {ac:.3f} '
              f'(target {tg["ac1"]:.3f})')
        for m in range(N_MICE):
            d = simulate(rng, tg['beta'], mu, sd_state)
            rows.append({'group': grp, 'mouse': m, 'sd_state': sd_state, **fit(d)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    pct = lambda b: 100 * (np.exp(b) - 1)
    print('\n% change in the wait, mean over simulated mice (truth: n-1 planted, older 0)')
    for grp in C.GROUPS:
        x = df[df.group == grp]
        for name, cols in (('joint (given since)', [f'joint{k}' for k in range(1, K + 1)]),
                           ('total (any route)  ', [f'total{k}' for k in range(1, K + 1)]),
                           ('total placebo n+k  ', [f'total{-k}' for k in range(1, K + 1)])):
            print(f'  {C.GROUP_NAME[grp]:5s} {name}: ' + '  '.join(
                f'{"n+" if "-" in c else "n-"}{c[-1]} {pct(x[c].mean()):+5.1f}%' for c in cols))
    print(f'\n  -> {OUT_CSV}')


if __name__ == '__main__':
    main()
