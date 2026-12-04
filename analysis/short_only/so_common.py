"""Shared config, style and loaders for the Short-BG-only committee-talk behavior figures.

Brief: SHORT_BEHAVIOR_TALK.md (repo root). One script per slide, `sb<k>_<name>.py [run|plot]`;
`run` rebuilds the cached CSVs in RESULTS_DIR, `plot` draws from them. Every number the talking
points use is printed by a script.

Two data sources, never mixed within one estimate:
  behavior cohort   trials_cleaned.csv, group 's' -- 14 mice, all training sessions.
  recording sessions the 26 Short-BG motor-cortex mouse-days of cheerios/short_mc (9 mice), read
                    from the neural session pickles (the same trials the neural slides use).
                    Only 11 of the 26 are in trials_cleaned, and RZ049 is not in the behavior
                    cohort, so recording-session numbers always come from the pickles
                    (cached by `sb0_inventory.py extract` -> rec_trials.csv / rec_licks.csv).

Style is copied from cheerios/short_mc/smc_style.py (talk mode) so these slides read as the
same series as the neural ones: previous outcome blue/red, gray = null, mouse colors keyed on
the cheerios canonical mouse order (a recording mouse keeps its neural-slide color).
"""

import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

# ---- Figure 1 common: paths, reward model, late_sessions, RANDOM_SEED --------------------
_FIG1_COMMON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'fig1', 'common.py')
_spec = importlib.util.spec_from_file_location('fig1_common', _FIG1_COMMON)
C1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C1)

DATA_FOLDER = C1.DATA_FOLDER
TRIALS_PATH = C1.TRIALS_PATH
SESSIONS_PATH = C1.SESSIONS_PATH
RANDOM_SEED = C1.RANDOM_SEED
reward_prob = C1.reward_prob
reward_rate = C1.reward_rate
optimal_wait = C1.optimal_wait
late_sessions = C1.late_sessions
sem = C1.sem

RESULTS_DIR = os.path.join(C1.OUTPUT_ROOT, 'results', 'short_only')
FIG_DIR = os.path.join(C1.OUTPUT_ROOT, 'figures', 'short_only')
for _d in (RESULTS_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)

# ---- cheerios: the mouse-level inference module the neural slides use -------------------
CHEERIOS = '/Users/rebekahzhang/Documents/code/cheerios'
sys.path.insert(0, os.path.join(CHEERIOS, 'behavior_neural'))
import bn_inference as INF   # noqa: E402  headline() = mouse random intercept + wild bootstrap

SMC_OUT = '/Users/rebekahzhang/data/neural_data/short_mc'
PICKLE_DIR = '/Users/rebekahzhang/data/neural_data/session_pickles'
REC_SESSION_CSV = os.path.join(SMC_OUT, 'fig1_session_behaviour.csv')   # has_mc -> the 26
DECODER_CSV = os.path.join(SMC_OUT, 'trial_posteriors.csv')             # the 16 decoder sessions
LABEL_CSV_K3 = os.path.join(C1.RESULTS_DIR, 'trial_modes_k3_alltrials.csv')
REC_TRIALS_CSV = os.path.join(RESULTS_DIR, 'rec_trials.csv')
REC_LICKS_CSV = os.path.join(RESULTS_DIR, 'rec_licks.csv')

# ---- task constants ---------------------------------------------------------------------
GROUP = 's'
N_MICE = 14
T_BG = C1.BG_MEAN_S['s']         # 1.0 s, mean drawn background
T_C = C1.CONSUMPTION_S           # 3.0 s consumption
BG_RANGE = (0.8, 1.2)            # bg_drawn ~ U[0.8, 1.2] s
WINDOW = 0.7                     # the neural slides' analysis window, [cue_off - 0.7, cue_off)
MAX_WAIT = C1.MAX_WAIT_S         # misses sit at the 60 s cap
R2M_WINDOW, R2M_MIN = 100, 20    # cheerios bn_reward_wait_r2m: centered moving median
N_REC_LABEL = '26 sessions / 9 mice'
N_COH_LABEL = '14 mice'

# ---- style (smc_style talk mode) --------------------------------------------------------
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'svg.fonttype': 'none', 'pdf.fonttype': 42,
    'font.size': 8,
    'axes.titlesize': 8, 'axes.titleweight': 'normal',
    'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'legend.fontsize': 7, 'legend.frameon': False,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'figure.dpi': 150, 'savefig.dpi': 300,
})
PANEL_PT = 10

GRAND = '#1a1a1a'        # the summary statistic; must win every panel
NLIGHT = '#c8c8c8'       # reference lines (zero, chance)
BAND = '#e8e8e8'         # null bands
NULLC = '0.45'           # open "own null" markers
OUTCOME = {0: '#c8463c', 1: '#2166ac'}          # after omission red, after reward blue
OUTCOME_LAB = {0: 'after omission', 1: 'after reward'}
WINDOW_SHADE = '#efe3c2'                        # analysis-window band
LICK = '#4d4d4d'                                # lick ticks: a marker, not a category
CONS = '#2c6e63'                                # consumption-epoch things
CONS_LICK = '#6fbfb0'   # consumption-lick ticks in rasters: CONS lightened, so it separates from
                        # LICK gray by lightness at tick size (CONS itself reads as gray there)
SHORT_AMBER = '#ffb400'                         # Short BG group color: sbS3 only
LONG_PERI = '#9080ff'

# States: pt2c / pt4c put states on the x-axis and never color them, so there is no palette
# to copy. These avoid outcome red/blue, the amber/periwinkle groups and the mouse pastels.
STATES = ['reactive', 'engaged', 'satiated']    # GLM-HMM k=3 mode 0 / 1 / 2
STATE_COL = {0: '#e0822b', 1: '#2e8b57', 2: '#8e6bb0'}

# Mouse colors: cheerios' canonical order (the Short-BG motor-cortex census) first, so a
# recording mouse keeps its neural-slide color; the behavior-only mice follow.
_SMC_MOUSE_PALETTE = ['#d4878f', '#8fbc9e', '#a396c4', '#e0b088', '#8fa9c9',
                      '#d49fc4', '#7fb8b8', '#c4ab86', '#b39ca8', '#a8b878']
_EXTRA_PALETTE = ['#c99a6e', '#9bb0d6', '#d6a3a3', '#8fc0a0', '#b8a3d1']
SMC_CANON = ['RZ034', 'RZ036', 'RZ047', 'RZ049', 'RZ050', 'RZ051', 'RZ061', 'RZ062', 'RZ063',
             'RZ070']
CANON = SMC_CANON + ['RZ064', 'RZ069', 'RZ072', 'RZ083', 'RZ085']
MOUSE_PALETTE = _SMC_MOUSE_PALETTE + _EXTRA_PALETTE

VECTOR = False   # PNG only (Rebekah's convention); flip for editable PDF/SVG


def mouse_colors(mice=None):
    """Stable mouse -> color map over the canonical list (unknown mice appended)."""
    canon = list(CANON)
    for m in sorted(mice if mice is not None else []):
        if m not in canon:
            canon.append(m)
    pal = MOUSE_PALETTE
    return {m: pal[i % len(pal)] for i, m in enumerate(canon)}


def save(fig, name, vector=None):
    """PNG into FIG_DIR (plus pdf/svg only if VECTOR / vector=True)."""
    vector = VECTOR if vector is None else vector
    path = os.path.join(FIG_DIR, f'{name}.png')
    fig.savefig(path, bbox_inches='tight')
    if vector:
        for ext in ('pdf', 'svg'):
            fig.savefig(os.path.join(FIG_DIR, f'{name}.{ext}'), bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {path}' + ('  (+pdf, svg)' if vector else ''))


def panel(ax, letter, title=None, offset=None):
    """Bold panel letter above the axes' top-left corner (smc_style.panel, talk mode)."""
    if offset is None:
        offset = (-34, 24) if title else (-30, 6)
    ax.annotate(letter, xy=(0, 1), xycoords='axes fraction', xytext=offset,
                textcoords='offset points', fontsize=PANEL_PT, fontweight='bold',
                ha='left', va='bottom', annotation_clip=False)
    if title:
        ax.set_title(title, pad=14, loc='left')


def header(ax, text, y=1.01, size=7.0):
    """The small gray line above a panel: n, statistic, CI. Data only, no interpretation."""
    ax.text(0.5, y, text, transform=ax.transAxes, ha='center', va='bottom',
            fontsize=size, color='0.3', clip_on=False)


def stars(p):
    return C1.stars(p)


def ptxt(p):
    return f'p = {p:.1e}' if p < 1e-3 else f'p = {p:.3f}' if p < 0.1 else f'p = {p:.2f}'


# ---- statistics ---------------------------------------------------------------------------
def paired_wilcoxon(a, b):
    """Exact two-sided paired Wilcoxon across mice (the mouse is the unit). Returns (stat, p, n)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if ok.sum() < 5:
        return np.nan, np.nan, int(ok.sum())
    r = wilcoxon(a, b, method='exact' if ok.sum() <= 25 else 'auto')
    return float(r.statistic), float(r.pvalue), int(ok.sum())


def one_sample_wilcoxon(x, mu=0.0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)] - mu
    if x.size < 5:
        return np.nan, np.nan, int(x.size)
    r = wilcoxon(x, method='exact' if x.size <= 25 else 'auto')
    return float(r.statistic), float(r.pvalue), int(x.size)


def headline(df, value, mu=0.0, label=''):
    """Session-level estimate: mouse random intercept (REML) + mouse-clustered wild bootstrap
    (one Rademacher sign per mouse, 5,000 draws), ICC and n_eff. cheerios bn_inference."""
    return INF.headline(df, value, cluster='mouse', mu=mu, label=label)


fmt_headline = INF.fmt


# ---- behavior cohort ----------------------------------------------------------------------
BASE_COLS = ['mouse', 'group', 'dir', 'session', 'date', 'session_trial_num', 'block_num',
             'time_waited', 'reward', 'miss_trial', 'bg_repeats', 'num_bg_licks', 'bg_drawn',
             'bg_length', 'good_trial']


def load_short_trials(cols=BASE_COLS, verbose=True):
    """trials_cleaned.csv restricted to Short BG; asserts the 14-mouse cohort."""
    cols = list(dict.fromkeys(list(cols) + ['group', 'mouse']))
    df = pd.read_csv(TRIALS_PATH, usecols=cols)
    df = df[df['group'] == GROUP].copy()
    if 'miss_trial' in df:
        df['miss_trial'] = df['miss_trial'].astype(bool)
    if 'session_trial_num' in df:
        df['session_trial_num'] = df['session_trial_num'].astype(int)
    n = df['mouse'].nunique()
    assert n == N_MICE, f'expected {N_MICE} Short mice, got {n}'
    if verbose:
        print(f'[load_short_trials] {len(df):,} trials, {n} mice, '
              f"{df['dir'].nunique() if 'dir' in df else '?'} sessions")
    return df


def tag_thirds(df):
    """Add `phase` in {'early', 'late', NaN}: first / last ceil(n/3) sessions per mouse.
    'late' is exactly fig1 common.late_sessions (the trained window, D3)."""
    out = []
    for _, d in df.groupby('mouse'):
        sess = np.sort(d['session'].unique())
        k = int(np.ceil(len(sess) / 3))
        ph = pd.Series(np.nan, index=d.index, dtype=object)
        ph[d['session'].isin(sess[:k])] = 'early'
        ph[d['session'].isin(sess[-k:])] = 'late'
        out.append(d.assign(phase=ph))
    return pd.concat(out)


# ---- excess wait: verbatim port of cheerios bn_reward_wait_r2m ----------------------------
def add_excess(tt):
    """bn_reward_wait_r2m.add_excess, verbatim.
        excess(m) = wait(m) - moving_median(m-1), centered 100-trial moving median (min 20)
    computed on the session's non-missed trials in trial order."""
    w = tt['wait'].astype(float)
    moving_med = w.rolling(R2M_WINDOW, center=True, min_periods=R2M_MIN).median()
    excess_dt = (w.shift(-1) - w) - (moving_med - w)
    tt = tt.copy()
    tt['excess'] = excess_dt.shift(1)
    return tt


def behaviour_table(t):
    """bn_reward_wait_r2m._behaviour_table, verbatim, on a generic per-session trial table with
    columns trial_id, missed, wait, rewarded: drop missed trials, then wait / prev_rewarded /
    trial_num / excess. No block handling (cheerios has none: trials in trial order)."""
    t = t.copy().sort_values('trial_id')
    t = t.loc[~t['missed'].astype(bool)].copy()
    t['wait'] = t['wait'].astype(float)
    t['rewarded'] = t['rewarded'].astype(int)
    t['prev_rewarded'] = t['rewarded'].shift(1)
    t['trial_num'] = np.arange(len(t))
    return add_excess(t.set_index('trial_id', drop=False))


def cohort_behaviour_table(d):
    """behaviour_table for one trials_cleaned session (`dir`)."""
    t = pd.DataFrame({'trial_id': d['session_trial_num'].values,
                      'missed': d['miss_trial'].values,
                      'wait': d['time_waited'].values,
                      'rewarded': (d['reward'].values > 0).astype(int)}, index=d.index)
    extra = [c for c in d.columns if c not in ('session_trial_num', 'miss_trial',
                                               'time_waited', 'reward')]
    for c in extra:
        t[c] = d[c].values
    return behaviour_table(t)


# ---- recording sessions -------------------------------------------------------------------
def rec_session_ids():
    """The 26 Short-BG motor-cortex mouse-days (cheerios fig1_session_behaviour has_mc)."""
    s = pd.read_csv(REC_SESSION_CSV)
    return sorted(s.loc[s['has_mc'], 'session_id'])


def decoder_session_ids():
    """The 16 population-decoder sessions (trial_posteriors.csv)."""
    return sorted(pd.read_csv(DECODER_CSV, usecols=['session_id'])['session_id'].unique())


def load_rec_trials():
    if not os.path.exists(REC_TRIALS_CSV):
        raise FileNotFoundError(f'{REC_TRIALS_CSV} missing: run `python sb0_inventory.py extract`')
    return pd.read_csv(REC_TRIALS_CSV)


def load_rec_licks():
    if not os.path.exists(REC_LICKS_CSV):
        raise FileNotFoundError(f'{REC_LICKS_CSV} missing: run `python sb0_inventory.py extract`')
    return pd.read_csv(REC_LICKS_CSV)


# ---- shared plot primitives ---------------------------------------------------------------
def paired_lines(ax, a, b, mice, cmap, x=(0, 1), summary='median', ms=3.4, lw=0.9):
    """One line per mouse from x[0] to x[1] in its color; heavy black group summary on top."""
    for ai, bi, m in zip(a, b, mice):
        ax.plot(x, [ai, bi], '-', color=cmap[m], lw=lw, alpha=0.85, zorder=2)
        ax.plot(x, [ai, bi], 'o', ms=ms, mfc=cmap[m], mec='white', mew=0.4, zorder=3)
    f = np.nanmedian if summary == 'median' else np.nanmean
    sa, sb = f(np.asarray(a, float)), f(np.asarray(b, float))
    for xi, v in zip(x, (sa, sb)):
        ax.plot([xi - 0.16, xi + 0.16], [v, v], color=GRAND, lw=2.4, zorder=5,
                solid_capstyle='round')
    ax.plot(x, [sa, sb], color=GRAND, lw=1.0, zorder=4)
    return sa, sb


def sig_bracket(ax, x0, x1, y, text, h=None, fs=7.5):
    h = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.02 if h is None else h
    ax.plot([x0, x0, x1, x1], [y - h, y, y, y - h], color=GRAND, lw=0.7, clip_on=False)
    ax.text((x0 + x1) / 2, y, text, ha='center', va='bottom', fontsize=fs, color=GRAND)


def mouse_legend(fig, cmap, mice, loc=(0.995, 0.5), title='mouse', extra=()):
    h = [plt.Line2D([], [], ls='', marker='o', ms=3.6, mfc=cmap[m], mec='white', mew=0.4,
                    label=m) for m in sorted(mice)]
    h += list(extra)
    fig.legend(handles=h, loc='center left', bbox_to_anchor=loc, fontsize=6,
               handletextpad=0.4, labelspacing=0.4, title=title, title_fontsize=6.5)


# ---- example session (D4) -----------------------------------------------------------------
# RZ050 11-20 (pt2's example) is a recording day that is NOT in trials_cleaned.csv, so the brief's
# fallback rule applies: the mouse with the median late median wait (14 mice: rank 7 of 14 from
# the shortest, the lower middle), then that mouse's late session whose median wait is closest
# to its late median. Misses excluded (they are waits the mouse never made).
def example_session(trials=None, verbose=True):
    """Return (dir, mouse) of the D4 example session for sb3 / sb7a / sb8a."""
    if trials is None:
        trials = load_short_trials(['mouse', 'group', 'dir', 'session', 'time_waited',
                                    'miss_trial'], verbose=False)
    late = late_sessions(trials)
    late = late[~late['miss_trial'].astype(bool)]
    mm = late.groupby('mouse')['time_waited'].median().sort_values()
    mouse = mm.index[len(mm) // 2 - 1]
    d = late[late['mouse'] == mouse]
    sm = d.groupby('dir')['time_waited'].median()
    sdir = (sm - mm[mouse]).abs().idxmin()
    if verbose:
        print(f'[example_session] late median wait by mouse: '
              + ', '.join(f'{m} {v:.2f}' for m, v in mm.items()))
        print(f'[example_session] mouse {mouse} (rank {len(mm) // 2}/{len(mm)}, late median '
              f'{mm[mouse]:.3f} s) -> session {sdir} (median {sm[sdir]:.3f} s)')
    return sdir, mouse
