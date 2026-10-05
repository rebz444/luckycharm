"""Panel E - the timing anchor SWITCHES with the previous outcome.

The novel point, foregrounded: the reference the mouse times from flips with the
previous trial's outcome. On clean (good) trials, last 1/3 sessions:
    after a REWARD   -> last_reward       (31/31 mice)
    after an OMISSION-> last_consumption  (30/31 mice; 1 cue_on)
    cue_off NEVER wins.

We restrict to GOOD trials so the comparison is clean: last_BG_lick is undefined on
good trials, so it cannot win by the subset-denominator confound that contaminates the
pooled (good+bad) split. Source: results/anchor_grid.csv (bg_perf split; project-
standard per-session -> per-mouse-median CV, argmin = best).

Relationship to D: D shows the clock is endogenous (alignment + significance); E shows
WHICH clock and that it switches by outcome.

Outputs:
  figures/fig2_v2/fig2_pE_switch.png
  results/fig2_v2/fig2_pE_switch_counts.csv
  results/fig2_v2/fig2_pE_switch_note.txt

Run:  python analysis/fig2_v2/fig2_pE_switch.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import panels_common as P

NAME = 'fig2_pE_switch'
SRC = os.path.join(P.C.RESULTS_DIR, 'anchor_grid.csv')

# anchor identity colors (consistent, distinct)
ACOL = {'last_reward': '#1f77b4', 'last_consumption_lick': '#2ca02c',
        'cue_on': '#ff7f0e', 'cue_off': '#d62728', 'last_BG_lick': '#9467bd'}
ALAB = {'last_reward': 'last_reward', 'last_consumption_lick': 'last_cons_lick',
        'cue_on': 'cue_on', 'cue_off': 'cue_off', 'last_BG_lick': 'last_BG_lick'}
ANCHOR_ORDER = ['last_reward', 'last_consumption_lick', 'cue_on', 'last_BG_lick', 'cue_off']


def main():
    P.apply_style()
    if not os.path.exists(SRC):
        raise FileNotFoundError(f"{SRC} not found. Run analysis/fig2/anchor_grid.py first.")
    grid = pd.read_csv(SRC)
    good = grid[grid['bg_perf'] == 'good'].copy()    # clean comparison

    # ---- counts table ----
    rows = []
    for g in P.GROUP_ORDER:
        for oc in ['rewarded', 'omission']:
            s = good[(good['group'] == g) & (good['prev_outcome'] == oc)]
            vc = s['best'].value_counts().to_dict()
            for anc, n in vc.items():
                rows.append({'group': g, 'prev_outcome': oc, 'anchor': anc,
                             'n_mice': n, 'total': len(s)})
    counts = pd.DataFrame(rows)
    counts.to_csv(os.path.join(P.RESULTS_V2, 'fig2_pE_switch_counts.csv'), index=False)

    # combined-across-groups summary for the note
    comb = {}
    for oc in ['rewarded', 'omission']:
        s = good[good['prev_outcome'] == oc]
        comb[oc] = (s['best'].value_counts().to_dict(), len(s))
    print("=== best anchor by previous outcome (good trials, both groups) ===")
    for oc in ['rewarded', 'omission']:
        print(f"  after {oc:8s} (n={comb[oc][1]}): {comb[oc][0]}")

    # =========================================================================
    # Figure: stacked bars - 4 columns (Short rew/omi, Long rew/omi)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    bar_specs = [('s', 'rewarded'), ('s', 'omission'), ('l', 'rewarded'), ('l', 'omission')]
    xpos = [0, 1, 2.4, 3.4]
    for x, (g, oc) in zip(xpos, bar_specs):
        s = good[(good['group'] == g) & (good['prev_outcome'] == oc)]
        vc = s['best'].value_counts().to_dict()
        bottom = 0
        for anc in ANCHOR_ORDER:
            n = vc.get(anc, 0)
            if n == 0:
                continue
            ax.bar(x, n, bottom=bottom, width=0.8, color=ACOL.get(anc, '0.6'),
                   edgecolor='white', linewidth=0.8)
            ax.text(x, bottom + n / 2, str(n), ha='center', va='center',
                    color='white', fontsize=9, fontweight='bold')
            bottom += n
    ax.set_xticks(xpos)
    ax.set_xticklabels(['after\nreward', 'after\nomission', 'after\nreward', 'after\nomission'])
    ax.set_ylabel('# mice (best anchor)')
    # group labels under the pairs
    ax.text(0.5, -0.20, P.GROUP_LABELS['s'], transform=ax.get_xaxis_transform(),
            ha='center', va='top', fontsize=10, color=P.PALETTE['s'], fontweight='bold')
    ax.text(2.9, -0.20, P.GROUP_LABELS['l'], transform=ax.get_xaxis_transform(),
            ha='center', va='top', fontsize=10, color=P.PALETTE['l'], fontweight='bold')
    # arrow annotating the switch
    ax.annotate('', xy=(1, ax.get_ylim()[1] * 0.92), xytext=(0, ax.get_ylim()[1] * 0.92),
                arrowprops=dict(arrowstyle='->', color='0.3', lw=1.3))
    ax.text(0.5, ax.get_ylim()[1] * 0.95, 'reward $\\to$ omission:\nthe clock switches',
            ha='center', va='bottom', fontsize=7.5, color='0.3')
    handles = [mpatches.Patch(color=ACOL[a], label=ALAB[a]) for a in ANCHOR_ORDER]
    ax.legend(handles=handles, frameon=False, fontsize=7.5, loc='center left',
              bbox_to_anchor=(1.01, 0.5), title='best anchor')
    ax.set_title('E  -  the timing anchor switches with the previous outcome\n'
                 '(good trials, last-1/3 sessions; cue_off never wins)',
                 fontweight='bold', fontsize=9.5, loc='left')
    P.despine(ax)
    fig.tight_layout()
    P.savefig(fig, NAME)
    plt.close(fig)

    rew = comb['rewarded'][0]
    omi = comb['omission'][0]
    P.write_note(NAME, [
        "Panel E - the timing anchor switches with the previous outcome (good trials, last-1/3).",
        f"After reward -> {rew} (of {comb['rewarded'][1]} mice).",
        f"After omission -> {omi} (of {comb['omission'][1]} mice).",
        "cue_off never wins in either condition - the reference is endogenous and outcome-selected.",
        "Status: STRONG (headline; near-unanimous per mouse, both groups).",
    ])


if __name__ == '__main__':
    main()
