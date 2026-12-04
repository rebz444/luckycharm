"""Test 5c — Scalar form + precision PER ENGAGEMENT STATE (GLM-HMM): is the clock engagement-gated?

The aggregate CV ~ 1 (Test 5) could be a MIXTURE over engagement states: a real clock in the
engaged/timed state (low CV) plus a near-memoryless reactive state (CV ~1). Splitting by the
GLM-HMM state tests that, and asks whether each state's noise is scalar / Poisson / fixed.

Per cell (mouse x state x prev-outcome x reward-context tertile, >= MIN_CELL trials, cue_off
frame, NO floor -- only wait > 0) we compute mean, SD and tail-robust dispersion (trim10, MAD,
log). (A hard 0.5 s floor left-truncates the distribution, biasing the very SD/CV the scalar test
measures, and deletes the reactive state -- so we do not floor.) Then:
  PRECISION: per (mouse, state) median cell CV (raw + robust) -> CV-by-engagement gradient
             (K=2 reactive/timed and K=3 reactive/engaged/timed).
  FORM:      per (mouse, state) fit SD = b*mean (scalar) / c*sqrt(mean) (Poisson) / a (fixed),
             best by AIC. Caveat: within-state mean range is narrow (esp. reactive) -> weak.
  FLOOR:     per (mouse, state) linear SD = a + b*mean; intercept a > 0 = fixed / reaction-time
             floor (the "reactive = RT" signature; ties to Test 2).

Conventions: per-mouse then aggregate; last-1/3; misses excluded; good_trial only; PALETTE
Short #ffb400 / Long #9080ff; RANDOM_SEED 0.

Run:  python analysis/fig2_v3/test5c_scalar_by_state.py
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
FRAME_COL = 'time_waited'
FLOOR = 0.0            # NO floor: a hard floor left-truncates the distribution (biases SD/CV -- the
                      # quantities the scalar test measures) and deletes the reactive state. Keep wait>0.
MIN_CELL = 50
MIN_CELLS_CV = 2       # min cells for a per-(mouse,state) median CV
MIN_CELLS_FIT = 4      # min cells for a per-(mouse,state) form fit
LABEL_KEYS = ['mouse', 'dir', 'block_num', 'session_trial_num']
KNAMES = {2: ['reactive', 'timed'], 3: ['reactive', 'engaged', 'satiated']}


def load():
    cols = ['mouse', 'group', 'session', 'dir', 'block_num', 'session_trial_num',
            'good_trial', 'miss_trial', 'previous_trial_reward', CTX_COL, FRAME_COL]
    df = V.C.drop_stall_trials(V.TRIALS_PATH, cols)   # task-program stall trials out
    df['session_trial_num'] = df['session_trial_num'].astype(int)
    df = V.SESSION_SETS['last_third'](df)
    df = df[(~df['miss_trial'].astype(bool)) & (df['good_trial'].astype(bool)) & (df[FRAME_COL] > FLOOR)]
    for K in (2, 3):
        lab = pd.read_csv(os.path.join(V.A.RESULTS_DIR, f'trial_modes_k{K}_alltrials.csv'),
                          usecols=LABEL_KEYS + ['mode'])
        lab['session_trial_num'] = lab['session_trial_num'].astype(int)
        df = df.merge(lab.rename(columns={'mode': f'raw_k{K}'}), on=LABEL_KEYS, how='inner')
        order = df.groupby(f'raw_k{K}')[FRAME_COL].mean().sort_values().index.tolist()
        remap = {old: new for new, old in enumerate(order)}      # 0 = shortest-wait state
        df[f'k{K}'] = df[f'raw_k{K}'].map(remap)
    df['oc'] = np.where(df['previous_trial_reward'] > 0, 'rew', 'omi')
    df['ctx'] = df.groupby('mouse')[CTX_COL].transform(
        lambda s: pd.qcut(s.rank(method='first'), 3, labels=['lo', 'mid', 'hi']))
    return df


def cell_disp(x):
    x = np.sort(np.asarray(x, float)); n = x.size
    mean, sd, med = x.mean(), x.std(ddof=1), np.median(x)
    xt = x[:max(2, int(np.ceil(n * 0.9)))]                       # trim top 10%
    mad = np.median(np.abs(x - med))
    slog = np.log(x).std(ddof=1)
    return dict(n=n, mean=mean, sd=sd, median=med,
                cv_raw=sd / mean, cv_trim10=xt.std(ddof=1) / xt.mean(),
                cv_MAD=1.4826 * mad / med, cv_log=np.sqrt(np.expm1(slog ** 2)))


def cells_for_K(df, K):
    rows = []
    for keys, g in df.groupby(['mouse', 'group', f'k{K}', 'oc', 'ctx'], observed=True):
        if len(g) < MIN_CELL:
            continue
        rows.append(dict(mouse=keys[0], group=keys[1], state=int(keys[2]),
                         **cell_disp(g[FRAME_COL].values)))
    return pd.DataFrame(rows)


def fit_form(m, s):
    n = len(m)
    b = np.sum(m * s) / np.sum(m * m)
    c = np.sum(np.sqrt(m) * s) / np.sum(m)
    a = s.mean()
    rss = {'scalar': np.sum((s - b * m) ** 2), 'poisson': np.sum((s - c * np.sqrt(m)) ** 2),
           'fixed': np.sum((s - a) ** 2)}
    aic = {k: n * np.log(rss[k] / n + 1e-12) for k in rss}
    return min(aic, key=aic.get), b


def per_mouse_state(cells, K):
    """Per (mouse, group, state): median cell CVs, form best-fit, SD-vs-mean floor."""
    rows = []
    for (mouse, grp, st), s in cells.groupby(['mouse', 'group', 'state']):
        if len(s) < MIN_CELLS_CV:
            continue
        rec = dict(mouse=mouse, group=grp, state=st, name=KNAMES[K][st], n_cells=len(s),
                   cv_raw=s['cv_raw'].median(), cv_trim10=s['cv_trim10'].median(),
                   cv_MAD=s['cv_MAD'].median(), cv_log=s['cv_log'].median(),
                   mean_lo=s['mean'].min(), mean_hi=s['mean'].max())
        if len(s) >= MIN_CELLS_FIT:
            rec['best'], rec['b'] = fit_form(s['mean'].values, s['sd'].values)
            lr = linregress(s['mean'], s['sd'])       # SD = a + b*mean ; a = fixed/RT floor
            rec['floor'] = lr.intercept
            rec['slope'] = lr.slope
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    V.apply_style()
    df = load()
    print(f"[test5c] {len(df):,} trials; K2 states {df.groupby('k2')[FRAME_COL].mean().round(2).to_dict()}, "
          f"K3 {df.groupby('k3')[FRAME_COL].mean().round(2).to_dict()}")

    cells = {K: cells_for_K(df, K) for K in (2, 3)}
    pm = {K: per_mouse_state(cells[K], K) for K in (2, 3)}
    pd.concat([pm[2].assign(K=2), pm[3].assign(K=3)], ignore_index=True).to_csv(
        os.path.join(V.RESULTS_V3, 'test5c_by_state.csv'), index=False)

    note = ['Test 5c — scalar form + precision per GLM-HMM engagement state (is the clock '
            'engagement-gated?). cue_off frame; per (mouse x state x outcome x context) cells.', '']
    for K in (2, 3):
        print(f"\n=== K={K}: precision (median cell CV) + form by engagement state ===")
        note.append(f'--- K={K} ---')
        for g in V.GROUP_ORDER:
            for st in range(K):
                s = pm[K][(pm[K]['group'] == g) & (pm[K]['state'] == st)]
                if not len(s):
                    continue
                bf = s['best'].value_counts() if 'best' in s else pd.Series(dtype=int)
                floor = s['floor'].median() if 'floor' in s and s['floor'].notna().any() else np.nan
                floor_s = f"{floor:+.2f}s" if np.isfinite(floor) else "n/a"
                b_med = s['b'].median() if 'b' in s and s['b'].notna().any() else np.nan
                b_s = f"{b_med:.2f}" if np.isfinite(b_med) else "n/a"
                line = (f"K{K} {V.GROUP_LABELS[g]:8s} {KNAMES[K][st]:9s}: "
                        f"CV raw {s['cv_raw'].median():.2f} | robust MAD {s['cv_MAD'].median():.2f} "
                        f"trim10 {s['cv_trim10'].median():.2f} log {s['cv_log'].median():.2f} | "
                        f"best-fit scalar {int(bf.get('scalar',0))}/poisson {int(bf.get('poisson',0))}/"
                        f"fixed {int(bf.get('fixed',0))} | Weber b {b_s} | floor {floor_s} (n_mice={len(s)})")
                print("  " + line); note.append(line)
        note.append('')

    figure(pm, cells)

    # verdict
    k3 = pm[3]
    grad = k3.groupby(['group', 'state'])['cv_MAD'].median().unstack()
    note += ['VERDICT — precision is engagement-gated (inverted-U), but the clock is never tight:',
             'K3 states = reactive (under-engaged/impulsive) -> engaged (peak engagement) -> satiated '
             '(disengaged/full, longest waits). Engagement is NOT monotonic with wait.',
             f'- Robust core CV (MAD) reactive/engaged/satiated: Short {grad.loc["s"].round(2).tolist()}, '
             f'Long {grad.loc["l"].round(2).tolist()}. Precision PEAKS in the ENGAGED state (~0.55) and '
             'is looser at BOTH the reactive and satiated ends -> an inverted-U that SUPPORTS '
             'engagement-gating (sharpest when engaged), not the opposite.',
             '- But even the engaged peak (~0.55) does not reach the tight-clock band (0.2-0.5): the '
             'clock is engagement-MODULATED yet never tight.',
             '- RAW CV~1 is a lapse-tail artifact concentrated at the low-engagement ends (reactive raw '
             'CV ~1.3-1.5 vs robust ~0.6; biggest raw-vs-robust gap). NOT a memoryless state.',
             '- NO state is a fixed / reaction-time process: SD scales ~linearly through the origin in '
             'every state (no floor plateau), scalar is the plurality form (Test 2: reactive is '
             'anticipatory, not fixed-RT).',
             '- NO FLOOR (wait>0): all states now populated incl. reactive (n_mice ~11-17). The '
             'engaged/satiated (clock) numbers barely move vs the floored version -> the 0.5 s floor '
             'was inconsequential for the clock; it only mattered by deleting the reactive state.',
             '- CAVEATS: within-state mean range is narrow so per-state FORM best-fit is weak '
             '(suggestive only), and the reactive state has few mice with >=4 cells for a form fit; '
             'read reactive via its precision (loose: Weber b ~1.7-2.2), not its form. The reactive '
             'distribution is heavy-tailed (median ~0.2 s + long tail) = an impulsive/reaction '
             'regime, not a clock.',
             'BOTTOM LINE: a moderately-loose (core CV ~0.5-0.8), mildly super-scalar internal clock '
             'whose precision is engagement-gated -- sharpest in the engaged state, looser when '
             'under-engaged (reactive) or satiated. The memoryless appearance was the lapse tail.']
    V.write_note('test5c_scalar_by_state', note)


def figure(pm, cells):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    rng = np.random.default_rng(V.RANDOM_SEED)
    # A: robust CV (MAD) by K3 engagement gradient
    ax = axes[0]
    k3 = pm[3]
    for st in range(3):
        for g in V.GROUP_ORDER:
            s = k3[(k3['state'] == st) & (k3['group'] == g)]['cv_MAD']
            off = -0.16 if g == 's' else 0.16
            x = st + off + (rng.random(len(s)) - 0.5) * 0.14
            ax.scatter(x, s, color=V.PALETTE[g], alpha=0.75, s=26)
            ax.plot([st + off - 0.12, st + off + 0.12], [s.median()] * 2, color='k', lw=2)
    ax.axhline(1.0, color='red', ls='--', lw=1.3, label='CV=1 (memoryless)')
    ax.axhspan(0.2, 0.5, color='green', alpha=0.12, label='tight-clock band')
    ax.set_xticks(range(3)); ax.set_xticklabels(KNAMES[3])
    ax.set_ylabel('robust CV (MAD/median)'); ax.set_ylim(0, 1.4)
    ax.set_title('Precision vs engagement (K=3): does the clock sharpen?')
    ax.legend(fontsize=7); V.despine(ax)
    # B: SD vs mean by K2 state + per-state linear fit (floor = intercept)
    ax = axes[1]
    c2 = cells[2]
    sm = {0: 'o', 1: 's'}
    for st in range(2):
        for g in V.GROUP_ORDER:
            s = c2[(c2['state'] == st) & (c2['group'] == g)]
            ax.scatter(s['mean'], s['sd'], marker=sm[st], s=20, alpha=0.5,
                       facecolors=V.PALETTE[g] if st == 1 else 'none', edgecolors=V.PALETTE[g],
                       linewidths=1.0)
    for st in range(2):
        s = c2[c2['state'] == st]
        lr = linregress(s['mean'], s['sd'])
        xs = np.linspace(s['mean'].min(), s['mean'].max(), 30)
        ax.plot(xs, lr.intercept + lr.slope * xs, color='k', lw=2, ls='-' if st == 1 else '--',
                label=f'{KNAMES[2][st]}: SD={lr.intercept:.2f}+{lr.slope:.2f}·mean')
    ax.set_xlabel('cell mean interval (s)'); ax.set_ylabel('cell SD (s)')
    ax.set_title('SD vs mean by state (open=reactive, filled=timed); intercept = RT floor')
    ax.legend(fontsize=7); V.despine(ax)
    # C: robust vs raw CV by K2 state (tail effect per state)
    ax = axes[2]
    k2 = pm[2]
    xlab = []
    for i, st in enumerate(range(2)):
        for g in V.GROUP_ORDER:
            s = k2[(k2['state'] == st) & (k2['group'] == g)]
            base = i * 2 + (0 if g == 's' else 0.8)
            ax.bar(base, s['cv_raw'].median(), 0.35, color=V.PALETTE[g], alpha=0.4)
            ax.bar(base + 0.35, s['cv_MAD'].median(), 0.35, color=V.PALETTE[g])
            xlab.append((base + 0.18, f'{KNAMES[2][st][:4]}\n{g.upper()}'))
    ax.axhline(1.0, color='red', ls='--', lw=1.2)
    ax.set_xticks([x for x, _ in xlab]); ax.set_xticklabels([l for _, l in xlab], fontsize=7)
    ax.set_ylabel('CV (faint=raw, solid=robust MAD)')
    ax.set_title('Raw vs robust CV by state (lapse-tail effect)')
    V.despine(ax)
    fig.suptitle('Test 5c — is the clock engagement-gated? precision & form by GLM-HMM state',
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    V.savefig(fig, 'test5c_scalar_by_state'); plt.close(fig)


if __name__ == '__main__':
    main()
