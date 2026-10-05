"""sb7 -- Behavioral states (reactive / engaged / satiated), Short BG only.

    python analysis/short_only/sb7_states.py [run|plot]

Labels: the GLM-HMM k=3 file cheerios pt2c / pt4c read (C.LABEL_CSV_K3, trial_modes_k3_alltrials.csv),
used as they are -- nothing is refit. State = argmax of the posterior columns
    p_reactive -> 0 reactive,  p_engaged -> 1 engaged,  p_timed -> 2 satiated
(the file's "timed" column is the SATIATED state; its fit-order names are wrong, see the
cheerios trial_type_labels.py docstring). The file's `mode` column is the Viterbi path; it is
printed for agreement only. The file omits each session's first 3 trials and every missed
trial, so misses are excluded throughout. Joined to trials_cleaned on (dir, session_trial_num).

Data: behavior cohort, 14 Short mice, late third of each mouse's sessions (C.late_sessions, D3).
Every c-f statistic is computed per mouse, then summarized across the 14 (median); tests are
Friedman across the 3 states (n = 14 mice, complete cases) and exact paired Wilcoxon for pairs.

Panels
  a  example session (C.example_session, D4 fallback): every labeled trial's wait, log axis, colored
     by state, with the state sequence as a strip.
  b  wait distribution per state (log axis): per-mouse density within the state, mean +- SEM across
     mice.
  c  per state: P(stay) (diagonal of the empirical transition matrix from consecutive labeled trials
     in the same session and block = the HMM's chain), mean dwell (mean run length, trials), and
     fraction of labeled trials.
  d  occupancy against position in the session (fraction of the session's trials elapsed, 10 bins),
     mean +- SEM across mice; and each mouse's mean position per state.
  e  precision: the GLM-HMM emission noise sigma per mouse and state, read from the saved fit
     (k3_alltrials_weights.csv, `sigma` = exp(log_sigma); the fit's y is each mouse's z-scored log
     wait, so sigma is in SD units of that mouse's log wait). This fit used ALL of each mouse's
     sessions (trials_training_analyzed, uncapped), not only the late third.
  f  per state: background licks per trial and fraction rewarded.

Pushback ("why three states in Short?"), from saved fits only:
  task6_model_selection_logwait.csv  per-mouse 5-fold blocked-CV held-out LL, Gaussian log-wait
                                     GLM-HMM K=2 vs K=3 (sessions 0-70, trials_cleaned)
  task6_k_selection.csv (logwait)    CV LL and ARI for K = 2..5
  k2/k3_alltrials_stability.csv      ARI of the uncapped fits that produced the labels
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Rectangle
from scipy.stats import friedmanchisquare

import so_common as C

warnings.filterwarnings('ignore')

RES = C.C1.RESULTS_DIR                      # behavior_data/analysis/results
WEIGHTS_CSV = os.path.join(RES, 'k3_alltrials_weights.csv')
SEL_LOGWAIT_CSV = os.path.join(RES, 'task6_model_selection_logwait.csv')
KSEL_CSV = os.path.join(RES, 'task6_k_selection.csv')
STAB_CSV = {2: os.path.join(RES, 'k2_alltrials_stability.csv'),
            3: os.path.join(RES, 'k3_alltrials_stability.csv')}

TRIALS_CSV = os.path.join(C.RESULTS_DIR, 'sb7_state_trials.csv')
MOUSE_CSV = os.path.join(C.RESULTS_DIR, 'sb7_state_per_mouse.csv')
TRANS_CSV = os.path.join(C.RESULTS_DIR, 'sb7_transitions_per_mouse.csv')
POS_CSV = os.path.join(C.RESULTS_DIR, 'sb7_occupancy_by_position.csv')
HIST_CSV = os.path.join(C.RESULTS_DIR, 'sb7_wait_density.csv')
META_CSV = os.path.join(C.RESULTS_DIR, 'sb7_meta.csv')

P_COLS = ['p_reactive', 'p_engaged', 'p_timed']     # -> 0 reactive, 1 engaged, 2 satiated
N_POS_BINS = 10
WAIT_BINS = np.logspace(np.log10(0.02), np.log10(60), 46)
WAIT_FLOOR = 0.02    # a: waits below are drawn at 0.02 s; b: counted in the denominator, not drawn
S = [0, 1, 2]
MIN_STATE_TRIALS = 20        # a mouse's state needs >= 20 late trials for its per-state statistics
MASKED = ['p_stay', 'dwell_mean', 'dwell_geom', 'pos_mean', 'median_wait', 'sd_log_wait',
          'bg_licks', 'frac_rewarded', 'frac_below_floor']       # `frac` and `sigma` are never masked


# ---- build ----------------------------------------------------------------------------------
def load_labeled_late():
    t = C.load_short_trials(C.BASE_COLS + ['num_consumption_lick'])
    ntr = t.groupby('dir')['session_trial_num'].agg(['min', 'max'])
    lab = pd.read_csv(C.LABEL_CSV_K3)
    lab = lab[lab['group'] == C.GROUP].copy()
    lab['session_trial_num'] = lab['session_trial_num'].astype(int)
    lab['state'] = lab[P_COLS].to_numpy().argmax(1)
    agree_all = float((lab['state'] == lab['mode']).mean())
    lab = lab[['dir', 'session_trial_num', 'block_num', 'mode', 'state'] + P_COLS].rename(
        columns={'block_num': 'lab_block'})
    d = t.merge(lab, on=['dir', 'session_trial_num'], how='left')
    assert not d.loc[d['miss_trial'], 'state'].notna().any(), 'a missed trial carries a label'
    nonmiss = d[~d['miss_trial']]
    cov = {'n_trials_short': len(d), 'n_nonmiss_short': len(nonmiss),
           'frac_nonmiss_labeled': float(nonmiss['state'].notna().mean()),
           'n_sessions_labeled': int(d.dropna(subset=['state'])['dir'].nunique()),
           'n_sessions_short': int(d['dir'].nunique()),
           'agree_mode_argmax_all': agree_all}
    late = C.late_sessions(d)
    # position in the session: fraction of the session's trials elapsed (all trials, incl. misses)
    late = late.merge(ntr, left_on='dir', right_index=True)
    late['pos'] = (late['session_trial_num'] - late['min']) / (late['max'] - late['min'])
    cov['n_late_sessions'] = int(late['dir'].nunique())
    cov['n_late_trials'] = len(late)
    cov['n_late_nonmiss'] = int((~late['miss_trial']).sum())
    late = late[~late['miss_trial'] & late['state'].notna()].copy()
    late['state'] = late['state'].astype(int)
    late['mode'] = late['mode'].astype(int)
    assert (late['lab_block'] == late['block_num']).all()
    cov['n_late_labeled'] = len(late)
    cov['agree_mode_argmax_late'] = float((late['state'] == late['mode']).mean())
    return late.sort_values(['mouse', 'dir', 'session_trial_num']).reset_index(drop=True), cov


def chain_stats(d):
    """Transitions and runs over consecutive labeled trials within (dir, block_num)."""
    counts = np.zeros((3, 3))
    runs = {s: [] for s in S}
    n_skip = n_tr = 0
    for _, g in d.groupby(['dir', 'block_num'], sort=False):
        st = g['state'].to_numpy()
        tn = g['session_trial_num'].to_numpy()
        if len(st) > 1:
            np.add.at(counts, (st[:-1], st[1:]), 1)
            n_tr += len(st) - 1
            n_skip += int((np.diff(tn) > 1).sum())
        # run lengths
        b = np.flatnonzero(np.diff(st) != 0) + 1
        for seg in np.split(st, b):
            runs[int(seg[0])].append(len(seg))
    return counts, runs, n_tr, n_skip


def build():
    late, cov = load_labeled_late()
    mice = sorted(late['mouse'].unique())
    assert len(mice) == C.N_MICE
    late['log_wait'] = np.log(late['time_waited'].clip(lower=1e-3))
    late['rewarded'] = (late['reward'] > 0).astype(int)

    w = pd.read_csv(WEIGHTS_CSV)
    w = w[w['group'] == C.GROUP]
    assert w['mouse'].nunique() == C.N_MICE
    sig = w.set_index(['mouse', 'mode'])['sigma']

    rows, trows, pos_rows, hist_rows = [], [], [], []
    n_tr_tot = n_skip_tot = 0
    edges = np.linspace(0, 1, N_POS_BINS + 1)
    centers = np.sqrt(WAIT_BINS[:-1] * WAIT_BINS[1:])
    dlog = np.diff(np.log10(WAIT_BINS))
    for m in mice:
        d = late[late['mouse'] == m]
        counts, runs, n_tr, n_skip = chain_stats(d)
        n_tr_tot += n_tr
        n_skip_tot += n_skip
        rs = counts.sum(1, keepdims=True)
        P = np.divide(counts, rs, out=np.full_like(counts, np.nan), where=rs > 0)
        for i in S:
            for j in S:
                trows.append({'mouse': m, 'from': i, 'to': j, 'count': counts[i, j], 'p': P[i, j]})
        for s in S:
            ds = d[d['state'] == s]
            rows.append({
                'mouse': m, 'state': s, 'n': len(ds), 'frac': len(ds) / len(d),
                'p_stay': P[s, s],
                'dwell_mean': np.mean(runs[s]) if runs[s] else np.nan,
                'dwell_geom': 1.0 / (1.0 - P[s, s]) if np.isfinite(P[s, s]) and P[s, s] < 1 else np.nan,
                'n_runs': len(runs[s]),
                'pos_mean': ds['pos'].mean() if len(ds) else np.nan,
                'median_wait': ds['time_waited'].median() if len(ds) else np.nan,
                'sd_log_wait': ds['log_wait'].std() if len(ds) > 1 else np.nan,
                'bg_licks': ds['num_bg_licks'].mean() if len(ds) else np.nan,
                'frac_rewarded': ds['rewarded'].mean() if len(ds) else np.nan,
                'sigma': float(sig.loc[(m, s)]),
            })
            # wait density within the state (per log10 unit)
            if len(ds):
                # waits outside [0.02, 60] s count in the denominator but are not drawn (no
                # underflow spike); their share is printed
                h, _ = np.histogram(ds['time_waited'], WAIT_BINS)
                dens = h / len(ds) / dlog
                rows[-1]['frac_below_floor'] = float((ds['time_waited'] < WAIT_FLOOR).mean())
                for c, v in zip(centers, dens):
                    hist_rows.append({'mouse': m, 'state': s, 'wait': c, 'density': v})
        # occupancy vs position in session
        b = np.clip(np.digitize(d['pos'], edges) - 1, 0, N_POS_BINS - 1)
        for k in range(N_POS_BINS):
            dk = d[b == k]
            for s in S:
                pos_rows.append({'mouse': m, 'bin': k, 'pos': (edges[k] + edges[k + 1]) / 2,
                                 'state': s, 'occ': (dk['state'] == s).mean() if len(dk) else np.nan,
                                 'n': len(dk)})

    per = pd.DataFrame(rows)
    per.to_csv(MOUSE_CSV, index=False)
    pd.DataFrame(trows).to_csv(TRANS_CSV, index=False)
    pd.DataFrame(pos_rows).to_csv(POS_CSV, index=False)
    pd.DataFrame(hist_rows).to_csv(HIST_CSV, index=False)
    cov.update(n_transitions=n_tr_tot, n_transitions_across_miss=n_skip_tot)

    # example session (D4): every labeled trial
    ex_dir, ex_mouse = C.example_session()
    cov.update(example_dir=ex_dir, example_mouse=ex_mouse)
    keep = ['mouse', 'dir', 'session_trial_num', 'block_num', 'time_waited', 'reward', 'state',
            'mode', 'pos', 'num_bg_licks'] + P_COLS
    late[keep].to_csv(TRIALS_CSV, index=False)
    pd.Series(cov).to_csv(META_CSV, header=['value'])
    print(f'  -> {MOUSE_CSV}\n  -> {TRANS_CSV}\n  -> {POS_CSV}\n  -> {HIST_CSV}\n  -> {TRIALS_CSV}')


# ---- statistics ----------------------------------------------------------------------------
def piv(per, col, mask=True):
    p = per.pivot(index='mouse', columns='state', values=col)[S]
    if mask and col in MASKED:
        n = per.pivot(index='mouse', columns='state', values='n')[S]
        p = p.where(n >= MIN_STATE_TRIALS)
    return p


def friedman(p):
    q = p.dropna()
    if len(q) < 5:
        return np.nan, np.nan, len(q)
    r = friedmanchisquare(*[q[s].to_numpy() for s in S])
    return float(r.statistic), float(r.pvalue), len(q)


PAIRS = [(1, 0), (1, 2), (2, 0)]


def pair_tests(p):
    out = {}
    for a, b in PAIRS:
        stat, pv, n = C.paired_wilcoxon(p[a], p[b])
        k = int(((p[a] - p[b]) > 0).sum())
        out[(a, b)] = (pv, n, k)
    return out


def fmt_state_summary(p, f='{:.3f}'):
    return ' / '.join(f'{C.STATES[s]} ' + f.format(np.nanmedian(p[s])) for s in S)


def fmt_iqr(p, s, f='{:.3f}'):
    x = p[s].dropna()
    return (f.format(np.median(x)) + ' [' + f.format(np.percentile(x, 25)) + ', '
            + f.format(np.percentile(x, 75)) + f'] (n={len(x)})')


# ---- figure --------------------------------------------------------------------------------
def state_strip(ax, per, col, ylabel, log=False, fmt='{:.2f}', ylim=None, header=False):
    p = piv(per, col)
    rng = np.random.default_rng(C.RANDOM_SEED)
    for m, r in p.iterrows():
        ax.plot(S, r.to_numpy(), '-', color='0.78', lw=0.6, zorder=1)
    for s in S:
        x = s + rng.uniform(-0.07, 0.07, len(p))
        ax.scatter(x, p[s], s=11, color=C.STATE_COL[s], edgecolor='white', linewidth=0.3,
                   zorder=3)
        v = np.nanmedian(p[s])
        ax.plot([s - 0.24, s + 0.24], [v, v], color=C.GRAND, lw=2.2, zorder=5,
                solid_capstyle='round')
    ax.set_xticks(S)
    ax.set_xticklabels(C.STATES, rotation=35, ha='right', rotation_mode='anchor')
    for tl, s in zip(ax.get_xticklabels(), S):
        tl.set_color(C.STATE_COL[s])
    ax.set_xlim(-0.5, 2.5)
    if log:
        ax.set_yscale('log')
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    if header:
        _, pf, n = friedman(p)
        C.header(ax, f'{n} mice\nFriedman {C.ptxt(pf)}', size=6.3)
    return p


def holm(pvals):
    """Holm step-down adjusted p-values (same order as input)."""
    pv = np.asarray(pvals, float)
    order = np.argsort(pv)
    adj = np.empty_like(pv)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(pv) - rank) * pv[i]))
        adj[i] = run
    return adj


def add_pair_stars(ax, p, log=False, label=''):
    """Brackets + stars for the three state pairs: exact paired Wilcoxon across mice, Holm over
    the three pairs. Neighbouring pairs on one level, reactive-satiated above them."""
    pairs = [(0, 1), (1, 2), (0, 2)]
    raw = [C.paired_wilcoxon(p[a], p[b])[1] for a, b in pairs]
    adj = holm(raw)
    top = float(np.nanmax(p.to_numpy()))
    lo = ax.get_ylim()[0]
    if log:
        lvl = [top * 1.35, top * 1.35, top * 2.6]
        ax.set_ylim(lo, top * 4.2)
        h = [v * 0.12 for v in lvl]
    else:
        span = top - lo
        lvl = [top + 0.07 * span, top + 0.07 * span, top + 0.24 * span]
        ax.set_ylim(lo, top + 0.40 * span)
        h = [0.025 * span] * 3
    for (a, b), y, pa, hh in zip(pairs, lvl, adj, h):
        xa, xb = (a + 0.06, b - 0.06) if b - a == 1 else (a, b)
        ax.plot([xa, xa, xb, xb], [y - hh, y, y, y - hh], color=C.GRAND, lw=0.7)
        ax.text((xa + xb) / 2, y, C.stars(pa), ha='center', va='bottom', fontsize=7,
                color=C.GRAND)
    for (a, b), r_, pa in zip(pairs, raw, adj):
        k = int((p[b] - p[a] > 0).sum())
        n = int((p[a].notna() & p[b].notna()).sum())
        print(f'  [sb7 {label}] {C.STATES[b]} > {C.STATES[a]} in {k}/{n} mice; exact Wilcoxon '
              f'p = {r_:.2g}, Holm p = {pa:.2g} ({C.stars(pa)})')


DECOMP_BW = 0.10                     # b: KDE bandwidth, log10 units (smooth, as fig2_v4 F)
DECOMP_GRID = np.linspace(np.log10(0.03), np.log10(60), 400)
EX_CAP = 6.0                         # g: linear axis cap (s), as sb6 b
# g: example session chosen 2026-09-29 (Rebekah) from late sessions with all three states, a
# satiated run >= 20 trials, engaged mean run >= 3 and reactive 10-30 %, ranked by distance of its
# occupancy from the cohort mean (RZ050 09-10: 0.20 / 0.58 / 0.22, satiated block at the end;
# RZ050 is pt2's example mouse). sb3 / sb6 / sb8 keep the D4 rule session (RZ070 01-29).
EX_DIR = '2024-09-10_11-25-21_RZ050'


def _kde10(w):
    from scipy.stats import gaussian_kde
    x = np.log10(np.clip(np.asarray(w, float), 0.01, None))
    return gaussian_kde(x, bw_method=DECOMP_BW / x.std(ddof=1))(DECOMP_GRID)


def decomposition(tr):
    """Per mouse: total density of log10 wait and each state's density scaled by that state's
    share of the mouse's trials (so the three curves sum to the total); mean across mice."""
    tot, parts, occ = [], {k: [] for k in S}, {k: [] for k in S}
    for _, d in tr.groupby('mouse'):
        tot.append(_kde10(d['time_waited']))
        for k in S:
            v = d.loc[d['state'] == k, 'time_waited']
            f = len(v) / len(d)
            occ[k].append(f)
            parts[k].append(_kde10(v) * f if len(v) >= 5 else np.zeros_like(DECOMP_GRID))
    return (np.mean(tot, 0), {k: np.mean(parts[k], 0) for k in S},
            {k: float(np.mean(occ[k])) for k in S})


def transition_matrix(trans, min_from=MIN_STATE_TRIALS):
    """Mean across mice of per-mouse row-normalized matrices; a mouse's row is left out when it
    has < min_from transitions out of that state (RZ064 reactive)."""
    cnt = trans.pivot_table(index=['mouse', 'from'], columns='to', values='count',
                            fill_value=0).reindex(columns=S, fill_value=0)
    rows = cnt.sum(1)
    P = cnt.div(rows, axis=0)
    keep = rows >= min_from
    T = np.vstack([P[keep].xs(k, level='from').mean(0).to_numpy() for k in S])
    T_all = np.vstack([P.xs(k, level='from').mean(0).to_numpy() for k in S])
    n_rows = [int(keep.xs(k, level='from').sum()) for k in S]
    return T, T_all, n_rows


def plot():
    """Redesigned 2026-09-29: a wait distribution decomposed by state (fig2_v4 F style),
    b transition matrix (fig2_v4 G style), c occupancy over the session; d-f dwell, BG licks
    per trial, fraction rewarded (per mouse); g example session (linear s, as sb6 b). P(stay),
    fraction of trials and sigma are printed only (c's diagonal / a's labels / pt4c)."""
    pos = pd.read_csv(POS_CSV)
    tr = pd.read_csv(TRIALS_CSV)
    trans = pd.read_csv(TRANS_CSV)
    ex_dir = EX_DIR

    per = pd.read_csv(MOUSE_CSV)
    fig = plt.figure(figsize=(8.2, 6.6))
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1.1, 1.0, 0.8], width_ratios=[1.1, 1, 1.05],
                  hspace=0.5, wspace=0.36, left=0.08, right=0.995, top=0.97, bottom=0.07)

    # g: example session, linear seconds, colored by state, state strip on top
    ax = fig.add_subplot(gs[2, :])
    ex = tr[tr['dir'] == ex_dir].sort_values('session_trial_num')
    w = ex['time_waited'].to_numpy(float)
    tn = ex['session_trial_num'].to_numpy()
    st = ex['state'].to_numpy()
    for k in S:
        m = (st == k) & (w <= EX_CAP)
        ax.plot(tn[m], w[m], 'o', ms=2.8, mfc=C.STATE_COL[k], mec='none', zorder=3)
        m = (st == k) & (w > EX_CAP)
        ax.plot(tn[m], np.full(m.sum(), EX_CAP), '^', ms=3.4, mfc=C.STATE_COL[k], mec='none',
                zorder=3, clip_on=False)
    y0, y1 = EX_CAP * 1.05, EX_CAP * 1.14
    for i in range(len(tn)):
        x1 = tn[i + 1] if i + 1 < len(tn) else tn[i] + 1
        ax.add_patch(Rectangle((tn[i] - 0.5, y0), x1 - tn[i], y1 - y0,
                               color=C.STATE_COL[st[i]], lw=0, zorder=2, clip_on=False))
    ax.set_ylim(0, EX_CAP)
    ax.set_xlim(tn.min() - 3, tn.max() + 3)
    ax.set_xlabel('trial')
    ax.set_ylabel('wait (s)')
    C.panel(ax, 'g', offset=(-34, 8))

    # a: wait distribution decomposed by state
    ax = fig.add_subplot(gs[0, 0])
    tot, parts, occ = decomposition(tr)
    x = 10 ** DECOMP_GRID
    ax.fill_between(x, tot, color='0.85', lw=0, zorder=1)
    for k in S:
        ax.plot(x, parts[k], color=C.STATE_COL[k], lw=1.8, zorder=3)
    ax.set_xscale('log')
    ax.set_xlim(x[0], x[-1])
    ax.set_xticks([0.1, 1, 10])
    ax.set_xticklabels(['0.1', '1', '10'])
    ax.minorticks_off()
    ax.set_ylim(0, tot.max() * 1.08)
    ax.set_xlabel('wait (s)')
    ax.set_ylabel('density')
    for k, (xf, dy) in zip(S, ((0.55, 0.03), (1.15, 0.03), (1.9, 0.02))):
        i = int(np.argmax(parts[k]))
        ax.text(x[i] * xf, parts[k][i] + dy, f'{C.STATES[k]}\n{occ[k]:.0%}', color=C.STATE_COL[k],
                fontsize=6.8, ha='center', va='bottom', linespacing=1.0)
    C.panel(ax, 'a', offset=(-34, 2))

    # b: transition matrix
    ax = fig.add_subplot(gs[0, 1])
    T, _, _ = transition_matrix(trans)
    ax.imshow(T, cmap='Greys', vmin=0, vmax=1.3)
    for i in S:
        for j in S:
            ax.text(j, i, f'{T[i, j]:.2f}', ha='center', va='center', fontsize=7.5,
                    color='white' if T[i, j] > 0.6 else C.GRAND)
    ax.set_xticks(S)
    ax.set_yticks(S)
    ax.set_xticklabels([C.STATES[k] for k in S], rotation=30, ha='right')
    ax.set_yticklabels([C.STATES[k] for k in S])
    for lab, k in zip(ax.get_xticklabels(), S):
        lab.set_color(C.STATE_COL[k])
    for lab, k in zip(ax.get_yticklabels(), S):
        lab.set_color(C.STATE_COL[k])
    ax.set_xlabel('trial n+1')
    ax.set_ylabel('trial n')
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    C.panel(ax, 'b', offset=(-58, 2))

    # c: occupancy vs position in the session
    ax = fig.add_subplot(gs[0, 2])
    for k in S:
        h = pos[pos['state'] == k].pivot(index='pos', columns='mouse', values='occ')
        mu, se = h.mean(1), h.std(1, ddof=1) / np.sqrt(h.notna().sum(1))
        ax.fill_between(h.index, mu - se, mu + se, color=C.STATE_COL[k], alpha=0.25, lw=0)
        ax.plot(h.index, mu, '-o', ms=2.2, color=C.STATE_COL[k], lw=1.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.8)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(['start', 'middle', 'end'])
    ax.set_xlabel('position in session')
    ax.set_ylabel('fraction of trials')
    C.panel(ax, 'c', offset=(-34, 2))

    # e-g: state comparisons not already in b / c (P(stay) = diag of c, fraction of trials = b's
    # labels), aligned under b-d; per mouse, gray lines join a mouse, black = median
    specs = [('dwell_mean', 'dwell (trials)', True, None),
             ('bg_licks', 'BG licks / trial', False, None),
             ('frac_rewarded', 'fraction rewarded', False, (0, 0.75))]
    for j, (col, ylab, log, ylim) in enumerate(specs):
        ax = fig.add_subplot(gs[1, j])
        pm = state_strip(ax, per, col, ylab, log=log, ylim=ylim)
        if col == 'dwell_mean':
            ax.set_yticks([1, 3, 10, 30, 100])
            ax.set_yticklabels(['1', '3', '10', '30', '100'])
            ax.minorticks_off()
        if col == 'bg_licks':
            ax.set_ylim(bottom=0)
        add_pair_stars(ax, pm, log=log, label=col)
        _, pf, nf = friedman(pm)
        print(f'  [sb7 {col}] Friedman p = {pf:.2g} (n = {nf} mice)')
        ax.set_xlim(-0.4, 2.4)
        C.panel(ax, 'def'[j], offset=(-34, 2))
    C.save(fig, 'sb7_states')
    print(f'  [sb7 b] mean occupancy (areas of the scaled curves): '
          + ', '.join(f'{C.STATES[k]} {occ[k]:.3f}' for k in S))
    Tm, Ta, nr = transition_matrix(trans)
    print('  [sb7 c] transition matrix, mean of per-mouse row-normalized P (rows = trial n): '
          + '; '.join(f'{C.STATES[k]} ' + ' '.join(f'{v:.3f}' for v in Tm[k]) + f' (n = {nr[k]} mice)'
                      for k in S))
    print('  [sb7 c] same incl. rows with < 20 transitions: '
          + '; '.join(f'{C.STATES[k]} ' + ' '.join(f'{v:.3f}' for v in Ta[k]) for k in S))


# ---- numbers -------------------------------------------------------------------------------
def numbers():
    per = pd.read_csv(MOUSE_CSV)
    trans = pd.read_csv(TRANS_CSV)
    tr = pd.read_csv(TRIALS_CSV)
    meta = pd.read_csv(META_CSV, index_col=0)['value']
    pos = pd.read_csv(POS_CSV)

    print('\n=== NUMBERS ===')
    print('sb7  behavior cohort: 14 Short mice, late third (C.late_sessions), misses excluded; '
          'labels = trial_modes_k3_alltrials.csv argmax (0 reactive / 1 engaged / 2 satiated = '
          'p_reactive / p_engaged / p_timed); nothing refit')
    print(f"coverage: {int(meta['n_sessions_labeled'])}/{int(meta['n_sessions_short'])} cohort "
          f"sessions labeled; {float(meta['frac_nonmiss_labeled']):.4f} of non-missed cohort trials "
          f"labeled (unlabeled = first 3 trials of each session + a handful)")
    print(f"late third: {int(meta['n_late_sessions'])} sessions, {int(meta['n_late_trials']):,} trials, "
          f"{int(meta['n_late_nonmiss']):,} non-missed, {int(meta['n_late_labeled']):,} labeled "
          f"(analysed)")
    print(f"`mode` (Viterbi) vs argmax agreement: all Short labeled trials "
          f"{float(meta['agree_mode_argmax_all']):.3f}; late analysed trials "
          f"{float(meta['agree_mode_argmax_late']):.3f}  (argmax used, as pt2c)")
    print(f"transitions counted: {int(meta['n_transitions']):,} consecutive labeled pairs within "
          f"session x block; {int(meta['n_transitions_across_miss']):,} of them span a missed trial "
          f"(kept: misses are not in the HMM chain)")
    print(f"example session (a): {meta['example_dir']} ({meta['example_mouse']})")
    ex = tr[tr['dir'] == meta['example_dir']]
    print('  example: ' + ', '.join(f'{C.STATES[s]} {int((ex.state == s).sum())}' for s in S)
          + f' of {len(ex)} labeled trials')

    print(f'\nper mouse -> median [IQR] across mice (a mouse-state with < {MIN_STATE_TRIALS} late trials '
          f'is left out of every statistic except fraction of trials and sigma)')
    rows = [('fraction of trials', 'frac', '{:.3f}'),
            ('P(stay)', 'p_stay', '{:.3f}'),
            ('mean dwell (run length, trials)', 'dwell_mean', '{:.1f}'),
            ('geometric dwell 1/(1-P(stay))', 'dwell_geom', '{:.1f}'),
            ('mean position in session', 'pos_mean', '{:.3f}'),
            ('median wait (s)', 'median_wait', '{:.2f}'),
            ('SD of log wait (empirical, late)', 'sd_log_wait', '{:.2f}'),
            ('fraction of waits < 0.02 s (not drawn in b)', 'frac_below_floor', '{:.3f}'),
            ('emission noise sigma (saved fit)', 'sigma', '{:.3f}'),
            ('BG licks per trial', 'bg_licks', '{:.2f}'),
            ('fraction rewarded', 'frac_rewarded', '{:.3f}')]
    for lab, col, f in rows:
        p = piv(per, col)
        if col == 'frac_below_floor':
            print(f'  {lab}: ' + ' / '.join(f'{C.STATES[s]} ' + f.format(np.nanmedian(p[s])) for s in S))
            continue
        st, pf, n = friedman(p)
        print(f'  {lab}:')
        for s in S:
            print(f'      {C.STATES[s]:9s} {fmt_iqr(p, s, f)}')
        pt = pair_tests(p)
        print(f'      Friedman chi2 = {st:.2f}, {C.ptxt(pf)} (n = {n} mice, Short-only); pairs '
              + '; '.join(f'{C.STATES[a]}>{C.STATES[b]} {v[2]}/{v[1]} {C.ptxt(v[0])}'
                          for (a, b), v in pt.items()))
        if col in MASKED:
            pa = piv(per, col, mask=False)
            _, pfa, na = friedman(pa)
            print(f'      incl. states with < {MIN_STATE_TRIALS} late trials: medians '
                  + ' / '.join(f.format(np.nanmedian(pa[s])) for s in S)
                  + f', Friedman {C.ptxt(pfa)} (n = {na})')

    mice_missing = per[per['n'] == 0]
    if len(mice_missing):
        print('  mice with zero late trials in a state: '
              + ', '.join(f"{r.mouse} {C.STATES[r.state]}" for r in mice_missing.itertuples()))
    lowest = piv(per, 'n').min(1).sort_values().head(3)
    print('  fewest late trials in any state: ' + ', '.join(f'{m} {int(v)}' for m, v in lowest.items()))

    print('\ntransition matrix (rows = from, cols = to), median across mice of per-mouse P:')
    tm = trans.groupby(['from', 'to'])['p'].median().unstack()
    for i in S:
        print(f'   {C.STATES[i]:9s} ' + '  '.join(f'{tm.loc[i, j]:.3f}' for j in S))

    print('\noccupancy vs position in session (mean across mice), first vs last tenth:')
    for s in S:
        h = pos[pos['state'] == s].groupby('bin')['occ'].mean()
        print(f'   {C.STATES[s]:9s} {h.iloc[0]:.3f} -> {h.iloc[-1]:.3f}')
    first_last = pos.pivot_table(index=['mouse', 'state'], columns='bin', values='occ')
    for s in S:
        f = first_last.xs(s, level='state')
        stat, pv, n = C.paired_wilcoxon(f[N_POS_BINS - 1], f[0])
        print(f'   {C.STATES[s]:9s} last tenth > first tenth in {int((f[N_POS_BINS - 1] > f[0]).sum())}/{n} '
              f'mice, {C.ptxt(pv)}')

    # emission noise: reproduce pt4c's 0.50 / 0.94 / 0.76
    w = pd.read_csv(WEIGHTS_CSV)
    print('\nemission noise sigma (k3_alltrials_weights.csv `sigma`; y = per-mouse z-scored log wait; '
          'fit on ALL sessions, uncapped):')
    for g, lab in (('s', 'Short, 14 mice'), ('l', 'Long, 17 mice'), (None, 'pooled 31 mice')):
        d = w if g is None else w[w['group'] == g]
        md = d.groupby('mode')['sigma'].median()
        mn = d.groupby('mode')['sigma'].mean()
        print(f'   {lab:15s} median: ' + ' / '.join(f'{C.STATES[s]} {md[s]:.3f}' for s in S)
              + '   mean: ' + ' / '.join(f'{C.STATES[s]} {mn[s]:.3f}' for s in S))
    md = w[w['group'] == 's'].groupby('mode')['sigma'].median()
    ok = all(abs(round(md[s], 2) - v) < 1e-9 for s, v in zip(S, (0.94, 0.50, 0.76)))
    print(f'   pt4c quotes engaged 0.50 / reactive 0.94 / satiated 0.76 -> reproduced by the SHORT '
          f'per-mouse MEDIAN (14 mice): {ok}  (not pooled over 31 mice)')
    ps = piv(per, 'sigma')
    print(f"   engaged is the lowest sigma in {int((ps[1] < ps[[0, 2]].min(1)).sum())}/14 mice")

    # pushback: why three states
    print('\n"why three states in Short?" (saved fits; nothing refit)')
    sel = pd.read_csv(SEL_LOGWAIT_CSV)
    s = sel[sel['group'] == 's']
    d = s['cvll_K3'] - s['cvll_K2']
    print(f'   held-out LL (task6_model_selection_logwait, Gaussian log-wait GLM-HMM, 5-fold blocked '
          f'CV, sessions 0-70): K3 > K2 in {int((d > 0).sum())}/{len(s)} Short mice '
          f'(median gain {d.median():+.4f} nats/trial, range {d.min():+.4f} to {d.max():+.4f}); '
          f'pooled all mice {int((sel.cvll_K3 > sel.cvll_K2).sum())}/{len(sel)}')
    st, pv, n = C.paired_wilcoxon(s['cvll_K3'], s['cvll_K2'])
    print(f'      exact paired Wilcoxon K3 vs K2 across 14 Short mice {C.ptxt(pv)}')
    print(f"      Short mouse with K2 >= K3: {', '.join(s.loc[d <= 0, 'mouse'])}")
    k = pd.read_csv(KSEL_CSV)
    k = k[(k['group'] == 's') & (k['target'] == 'logwait')]
    kp = k.pivot(index='mouse', columns='K', values='cvll')
    ka = k.pivot(index='mouse', columns='K', values='ari')
    print('   task6_k_selection (logwait, Short 14): median CV LL by K: '
          + ', '.join(f'K{K} {kp[K].median():.4f}' for K in kp.columns)
          + ' | median ARI by K: ' + ', '.join(f'K{K} {ka[K].median():.3f}' for K in ka.columns))
    print(f'      K3 > K2 CV LL in {int((kp[3] > kp[2]).sum())}/14; best-CV-LL K counts '
          f'{kp.idxmax(1).value_counts().sort_index().to_dict()}; best-ARI K counts '
          f'{ka.idxmax(1).value_counts().sort_index().to_dict()}; ARI K2 > K3 in '
          f'{int((ka[2] > ka[3]).sum())}/14')
    stab = {K: pd.read_csv(p).query("group == 's'").set_index('mouse')['mean_ari'] for K, p in STAB_CSV.items()}
    st, pv, n = C.paired_wilcoxon(stab[2], stab[3])
    print(f'   ARI of the uncapped label fits (k2/k3_alltrials_stability, 5 seeds): Short median K2 '
          f'{stab[2].median():.3f} vs K3 {stab[3].median():.3f}; K2 > K3 in '
          f'{int((stab[2] > stab[3]).sum())}/14 mice, exact paired Wilcoxon {C.ptxt(pv)}')
    print('   (behavior_summary_v2 dwell times 1.8 / 7.4 / 52 trials and its Friedman tests are '
          'pooled over 31 mice: not used)')


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'plot'
    if mode == 'run':
        build()
    plot()
    numbers()


if __name__ == '__main__':
    main()
