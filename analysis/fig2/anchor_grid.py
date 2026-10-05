"""Full anchor grid: group x bg-performance (good/bad) x previous outcome (rew/omission).

Combines the two splits (trial type and reward outcome) into the complete 2x2x2 grid and
reports, per cell, the best (lowest-CV) timing anchor across mice. This is the definitive
"which clock in which situation" table.

  - bg performance: good  = no background restart lick (clean trial)
                    bad   = had a background restart lick (bg penalty)
  - prev outcome:   rewarded / omission of the immediately preceding trial

On GOOD trials `last_BG_lick` is undefined (no restart) and is dropped from that cell's
candidate set. CV is per-SESSION then per-mouse median (the project-standard method, same as
every other anchor analysis here), so the grid is directly comparable; cells need a mouse to
have >= MIN_SESS valid sessions.

Output: results/anchor_grid.csv + figure anchor_grid.png

Run:  python analysis/fig2/anchor_grid.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C
import anchors as A
from anchor_by_outcome import load_with_counts

SESSION_KEY = 'last_third'
MIN_SESS = 3          # min valid sessions per (mouse, cell) for a per-mouse median CV
GOOD_REFS = ['cue_on', 'cue_off', 'last_consumption_lick', 'last_reward']
BAD_REFS = ['cue_on', 'cue_off', 'last_BG_lick', 'last_consumption_lick', 'last_reward']
ALL_REFS = ['cue_on', 'cue_off', 'last_BG_lick', 'last_consumption_lick', 'last_reward']


def best_in_cell(sub, refs):
    """Per-mouse median session-CV per anchor (project-standard); returns long rows."""
    sc = A.per_session_cv(sub, refs={r: A.TIMING_REFS[r] for r in refs})
    pm = (sc.groupby(['mouse', 'group', 'reference'])
          .agg(cv=('cv', 'median'), nsess=('cv', lambda x: x.notna().sum())).reset_index())
    pm = pm[pm['nsess'] >= MIN_SESS]
    piv = pm.pivot_table(index=['mouse', 'group'], columns='reference', values='cv')
    piv = piv.reindex(columns=refs)
    piv = piv.dropna(how='all')
    piv['best'] = piv.idxmin(axis=1)
    return piv.reset_index()


def main():
    df = load_with_counts()
    filt = A.filter_trials(C.SESSION_SETS[SESSION_KEY](df)).copy()
    filt['bg_perf'] = np.where(filt['good_trial'].astype(bool), 'good', 'bad')
    filt['prev_outcome'] = np.where(filt['previous_trial_reward'] > 0, 'rewarded', 'omission')

    rows = []
    for bg_perf in ['good', 'bad']:
        refs = GOOD_REFS if bg_perf == 'good' else BAD_REFS
        for outcome in ['rewarded', 'omission']:
            sub = filt[(filt['bg_perf'] == bg_perf) & (filt['prev_outcome'] == outcome)]
            cell = best_in_cell(sub, refs)
            for _, r in cell.iterrows():
                rows.append({'group': r['group'], 'mouse': r['mouse'], 'bg_perf': bg_perf,
                             'prev_outcome': outcome, 'best': r['best'],
                             **{f'cv_{k}': r.get(k, np.nan) for k in ALL_REFS}})
    grid = pd.DataFrame(rows)
    grid.to_csv(os.path.join(A.RESULTS_DIR, 'anchor_grid.csv'), index=False)

    # ---- print the 8-cell grid ----
    print("=== Best anchor per cell: group x bg-performance x prev-outcome ===")
    print("    (counts of mice; cell n in parentheses)\n")
    for group in C.GROUP_ORDER:
        print(f"  {C.GROUP_LABELS[group]}:")
        for bg_perf in ['good', 'bad']:
            for outcome in ['rewarded', 'omission']:
                s = grid[(grid['group'] == group) & (grid['bg_perf'] == bg_perf) &
                         (grid['prev_outcome'] == outcome)]
                vc = s['best'].value_counts().to_dict()
                print(f"    {bg_perf:4s} / prev {outcome:8s} (n={len(s):2d} mice): {vc}")
        print()

    # ---- figure: heatmap of best-anchor counts (rows = 8 cells, cols = anchors) ----
    cell_order = [(g, b, o) for g in C.GROUP_ORDER for b in ['good', 'bad']
                  for o in ['rewarded', 'omission']]
    mat = np.zeros((len(cell_order), len(ALL_REFS)))
    labels = []
    for i, (g, b, o) in enumerate(cell_order):
        s = grid[(grid['group'] == g) & (grid['bg_perf'] == b) & (grid['prev_outcome'] == o)]
        labels.append(f"{C.GROUP_LABELS[g][:5]} | {b} | {o[:3]}")
        for j, ref in enumerate(ALL_REFS):
            mat[i, j] = (s['best'] == ref).sum()

    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(mat, aspect='auto', cmap='viridis')
    ax.set_xticks(range(len(ALL_REFS)))
    ax.set_xticklabels(ALL_REFS, rotation=40, ha='right', fontsize=8)
    ax.set_yticks(range(len(cell_order))); ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(cell_order)):
        for j in range(len(ALL_REFS)):
            if mat[i, j] > 0:
                ax.text(j, i, int(mat[i, j]), ha='center', va='center',
                        color='white' if mat[i, j] < mat.max() * 0.6 else 'black', fontsize=8)
    ax.axhline(3.5, color='red', lw=2)   # short | long divider
    fig.colorbar(im, ax=ax, label='# mice with this best anchor')
    ax.set_title('Best timing anchor per cell\n(group x bg-performance x prev-outcome)',
                 fontsize=11)
    fig.tight_layout()
    out = os.path.join(A.FIG_DIR, 'anchor_grid.png')
    fig.savefig(out, dpi=200); plt.close(fig)
    print(f"  saved {out}")


if __name__ == '__main__':
    main()
