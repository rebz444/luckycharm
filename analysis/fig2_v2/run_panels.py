"""Build every Figure 2 v2 panel individually (for review; no assembled figure yet).

Outputs land in:
    figures/fig2_v2/   (one named PNG per panel)
    results/fig2_v2/   (derived tables + per-panel text notes)

Run:  conda activate LUCKYCHARM && python analysis/fig2_v2/run_panels.py
"""

import importlib

PANELS = [
    'fig2_pA_context',        # A  - context sets the policy
    'fig2_pB_update',         # B  - outcome updates it, asymmetrically
    'fig2_pC_model',          # C1/C2 - predictive model + reward-history necessity
    'fig2_pD_anchorID',       # D  - endogenous, outcome-contingent anchor (+ CV backbone)
    'fig2_pE_switch',         # E  - the anchor switches with previous outcome
]

if __name__ == '__main__':
    for name in PANELS:
        print(f"\n{'='*70}\n{name}\n{'='*70}")
        mod = importlib.import_module(name)
        mod.main()
    print("\nAll Figure 2 v2 panels built. See figures/fig2_v2/ and results/fig2_v2/.")
