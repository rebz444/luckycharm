"""Follow-up Q3/Q4 — does hazard agree with CV, and does the anchor shift over training?

Q3 (agreement): on the meaningful anchor set {cue_on, cue_off, last_BG_lick,
    last_consumption_lick}, compute per mouse the CV-best (lowest median session CV) and the
    hazard-best (highest interior peakedness index PI) over the SAME trials, and report how
    often they agree. (The 7-anchor argmax was noisy because of sparse anchors; restricting
    to the 4 meaningful ones is the fair test.)

Q4 (drift): split each mouse's sessions into EARLY / MID / LATE thirds and recompute the
    CV-best anchor in each third. Does the winning anchor change across training? Also track
    cue_off CV (should stay worst) and the consumption-vs-restart balance over training.

Output: results/anchor_validation_*.csv + figure anchor_validation.png

Run:  python analysis/fig2/anchor_validation.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

import common as C
import anchors as A
from anchor_id import _hazard_pi, HAZ_BIN

MEAN_SET = ['cue_on', 'cue_off', 'last_BG_lick', 'last_consumption_lick']
SESSION_KEY = 'last_third'


# ----------------------------------------------------------------------------
# Q3 — hazard vs CV agreement on the meaningful anchor set
# ----------------------------------------------------------------------------

def hazard_best(haz_set, refs):
    rows = []
    for (group, mouse), g in haz_set.groupby(['group', 'mouse']):
        pis = {}
        for ref in refs:
            col = A.TIMING_REFS[ref]
            sub = g[[col, 'miss_trial']].dropna(subset=[col])
            if len(sub) < A.MIN_TRIALS:
                continue
            times = sub[col].values
            events = (~sub['miss_trial'].astype(bool)).astype(int).values
            hits = times[events == 1]
            res = _hazard_pi(times, events, np.quantile(hits, 0.95) if hits.size else np.nan)
            if res is not None:
                pis[ref] = res[2]   # PI
        if pis:
            rows.append({'mouse': mouse, 'group': group,
                         'hazard_best': max(pis, key=pis.get)})
    return pd.DataFrame(rows)


def q3_agreement(df):
    sset = C.SESSION_SETS[SESSION_KEY](df)
    filt = A.filter_trials(sset)
    haz = A.filter_trials(sset, keep_miss=True)

    sc = A.per_session_cv(filt, refs={r: A.TIMING_REFS[r] for r in MEAN_SET})
    cv_best = (sc.groupby(['mouse', 'group', 'reference'])['cv'].median().reset_index()
               .pivot_table(index=['mouse', 'group'], columns='reference', values='cv')
               .reindex(columns=MEAN_SET).idxmin(axis=1).rename('cv_best').reset_index())
    hz_best = hazard_best(haz, MEAN_SET)
    m = cv_best.merge(hz_best, on=['mouse', 'group'])
    m['agree'] = m['cv_best'] == m['hazard_best']

    print("=== Q3 — hazard vs CV best anchor (set: cue_on, cue_off, last_BG_lick, last_consumption_lick) ===")
    for g in C.GROUP_ORDER:
        s = m[m['group'] == g]
        print(f"  {C.GROUP_LABELS[g]}: agree {int(s['agree'].sum())}/{len(s)}")
        print(f"     CV best:     {s['cv_best'].value_counts().to_dict()}")
        print(f"     hazard best: {s['hazard_best'].value_counts().to_dict()}")
    m.to_csv(os.path.join(A.RESULTS_DIR, 'anchor_validation_q3.csv'), index=False)
    return m


# ----------------------------------------------------------------------------
# Q4 — anchor drift across training thirds
# ----------------------------------------------------------------------------

def training_thirds(df):
    """Label each trial EARLY/MID/LATE by its mouse's session terciles."""
    df = df.copy()
    lab = pd.Series(index=df.index, dtype=object)
    for mouse, g in df.groupby('mouse'):
        sess = np.sort(g['session'].unique())
        cut = np.array_split(sess, 3)
        for name, block in zip(['early', 'mid', 'late'], cut):
            lab.loc[g.index[g['session'].isin(block)]] = name
    df['stage'] = lab
    return df


def q4_drift(df):
    df = training_thirds(df)
    rows = []
    for stage in ['early', 'mid', 'late']:
        sub = A.filter_trials(df[df['stage'] == stage])
        sc = A.per_session_cv(sub, refs={r: A.TIMING_REFS[r] for r in MEAN_SET})
        pm = (sc.groupby(['mouse', 'group', 'reference'])['cv'].median().reset_index()
              .pivot_table(index=['mouse', 'group'], columns='reference', values='cv')
              .reindex(columns=MEAN_SET))
        pm['best'] = pm.idxmin(axis=1)
        pm['stage'] = stage
        rows.append(pm.reset_index())
    drift = pd.concat(rows, ignore_index=True)

    print("\n=== Q4 — best anchor by training stage (early/mid/late thirds) ===")
    for g in C.GROUP_ORDER:
        print(f"\n  {C.GROUP_LABELS[g]}:")
        for stage in ['early', 'mid', 'late']:
            s = drift[(drift['group'] == g) & (drift['stage'] == stage)]
            print(f"    {stage:5s}: {s['best'].value_counts().to_dict()}  | "
                  f"cue_off CV {s['cue_off'].mean():.2f}, "
                  f"cons CV {s['last_consumption_lick'].mean():.2f}, "
                  f"BG CV {s['last_BG_lick'].mean():.2f}")
    # per-mouse: did best anchor change early->late?
    piv = drift.pivot_table(index=['mouse', 'group'], columns='stage', values='best',
                            aggfunc='first')
    piv['shifted'] = piv['early'] != piv['late']
    for g in C.GROUP_ORDER:
        s = piv[piv.index.get_level_values('group') == g]
        print(f"  {C.GROUP_LABELS[g]}: best anchor shifted early->late in "
              f"{int(s['shifted'].sum())}/{len(s)} mice")
    drift.to_csv(os.path.join(A.RESULTS_DIR, 'anchor_validation_q4_drift.csv'), index=False)
    return drift


def plot(m, drift):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    # Q3 agreement
    ax = axes[0]
    refs = MEAN_SET
    x = np.arange(len(refs)); w = 0.38
    for k, col in enumerate(['cv_best', 'hazard_best']):
        cnt = m[col].value_counts()
        ax.bar(x + (k - 0.5) * w, [cnt.get(r, 0) for r in refs], w, label=col, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(refs, rotation=40, ha='right', fontsize=8)
    ax.set_ylabel('n mice'); ax.set_title('Q3 — CV-best vs hazard-best anchor')
    ax.legend(fontsize=8)
    # Q4 drift: cue_off / cons / BG CV across stages, per group
    ax = axes[1]
    stages = ['early', 'mid', 'late']
    for g in C.GROUP_ORDER:
        for ref, ls in [('cue_off', ':'), ('last_consumption_lick', '-'), ('last_BG_lick', '--')]:
            ys = [drift[(drift['group'] == g) & (drift['stage'] == st)][ref].mean()
                  for st in stages]
            ax.plot(stages, ys, ls, color=C.PALETTE[g], lw=2,
                    label=f'{C.GROUP_LABELS[g]} {ref}' if ref != 'cue_off' else None)
    ax.set_ylabel('mean per-mouse CV'); ax.set_title('Q4 — anchor CV across training')
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    out = os.path.join(A.FIG_DIR, 'anchor_validation.png')
    fig.savefig(out, dpi=200); plt.close(fig)
    print(f"\n  saved {out}")


def main():
    df = A.load_anchor_trials()
    m = q3_agreement(df)
    drift = q4_drift(df)
    plot(m, drift)


if __name__ == '__main__':
    main()
