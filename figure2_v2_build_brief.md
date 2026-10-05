# Figure 2 version 2 build brief — behavioral strategy (rev. 2)

**Audience:** Claude Code in the `luckycharm` repo.
**Purpose:** Build the **panels** for Figure 2 *individually, for review*. **Do NOT assemble the publication figure yet** — produce each panel as its own named output so Rebekah can check content and flow before assembly.
**One-sentence thesis:** mice don't track the reward function — they run a **context-set, outcome-updated, internally-anchored timing policy.** The results are the beats of that sentence and must read as one argument; the figure also sets up the neural analysis.

Read fully before plotting. If a data source is missing, stop and ask — don't substitute.

---

## Hard constraints (do not violate silently)

1. **Trials = the last 1/3 of each mouse's training sessions.** Do NOT use "expert sessions" — no expert criterion was ever defined. This matches Figure 1. Per-mouse throughout; never pool trials across mice for a statistic.
2. **Panel B uses R2M-corrected ΔT, NOT raw `w_{n+1}-w_n`.** Raw dw is confounded by reward–wait selection (reward prob rises with wait → rewarded trials are length-biased and regress down). Reuse the existing R2M correction; do not reimplement; do not plot raw dw.
3. **No clock-speed / additive-vs-multiplicative panel anywhere.** Fragile and subset-dependent; out of scope for this figure.
4. **Lead the anchor evidence (D) with outcome-resolved alignment distributions, not a pooled CV heatmap.**
5. **Show every mouse.** Unanimity (31/31, 30/31, all-same-sign, N/31 improved) is the selling point; per-mouse marks are the hero, group summaries secondary.

## Build process

- One panel = one script = one **named, standalone** output in `figures/panels/`: e.g. `fig2_pA_context`, `fig2_pB_update`, `fig2_pC1_predict`, `fig2_pC2_reward_necessity`, `fig2_pD_anchorID`, `fig2_pE_switch` (`.pdf` + `.png`).
- Each panel must stand alone and carry a working title. **Do not build the assembled multi-panel figure** — assembly happens only after content/flow sign-off.
- Each script also writes a 2–3 line note: what it shows, key numbers, status (confirmed/provisional/negative).

## Global style

- **Palette:** `PALETTE = {'s': '#ffb400', 'l': '#9080ff'}` (Short = amber, Long = periwinkle). Define once at top; use everywhere.
- Per-mouse marks at low alpha (~0.35); group summary (median + bootstrap CI) opaque on top. Despine. Vector PDF + PNG.

---

## Panels

### A — context sets the policy  [PROVISIONAL — may move to Figure 1]
- **Message:** identical reward function, separated policies.
- **Data:** raw trial table, last-1/3 sessions: `time_waited`, `group`, `mouse`; analytic `p(t)=0.9*(1-exp(-t/3))`.
- **Plot:** per-mouse wait distributions Short vs Long (violin/KDE) + per-mouse median dots; annotate shared `p(t)`; optionally mark the optima (3.86 / 5.03 s) faintly.
- **Stats:** animal-level group difference (per-mouse medians, Mann–Whitney across mice); report p + effect size.
- **Accept:** clear animal-level separation; identical p(t) visible.

### B — outcome updates it, asymmetrically
- **Message:** omission lengthens the next wait more than reward shortens it; robust across mice.
- **Data:** R2M-corrected per-mouse ΔT for after-reward vs after-omission. **[CONFIRM path]** (Task-5 / `delta_t` output). Do not recompute R2M.
- **Plot:** paired per-mouse lines (reward-ΔT down, omission-ΔT up), colored by group; group medians bold. Orient so |omission| > |reward| is visible.
- **Stats:** per-mouse paired test |omission| vs |reward| (Wilcoxon, per group); reference values to reproduce: Short ≈ +319 ms, Long ≈ +818 ms.
- **Accept:** asymmetry visible at a glance; test reported.

### C — a predictive model captures the wait, and reward history is necessary  [REVISED]
Two sub-panels. The point is affirmative (the model predicts behavior and needs reward history), not just convergent validity.

**C1 — model predicts; simple model ≈ ceiling.**
- Out-of-sample prediction of the next wait, per mouse, cross-validated by held-out sessions, **same target/units** across models.
- Show (i) a **random forest as the predictability ceiling** and (ii) the **interpretable Stage-1 model reaching ~that ceiling** → the named features capture the predictable structure ("we understand the behavior").
- **Report performance as the increment over an AR(1)+R2M baseline, NOT absolute R²** (absolute R² is mostly autocorrelation).

**C2 — reward history is necessary.**
- Per mouse, the **drop in held-out performance when reward-history features are removed** (Δscore). This is the clean "reward modulates wait" claim.
- **Do NOT use raw RF impurity importance** (biased toward continuous/high-cardinality features; splits credit across correlated features). Use held-out Δscore; permutation importance or partial-dependence/ALE acceptable, with the correlated-feature caveat noted.

- **Demoted to supplement:** the model-free vs model-based agreement check (still worth keeping as convergent validity).
- **Data:** **[CONFIRM paths]** for the Stage-1 model + RF per-mouse CV scores, with and without reward-history features.
- **Stats:** N/31 mice where history improves held-out prediction; median Δscore; median gap between simple model and RF ceiling.
- **Accept:** model beats baseline; simple model ≈ RF ceiling; removing reward history reliably hurts.

### D — timed from an endogenous, outcome-contingent anchor  [REVISED]
- **Primary visual = alignment, not a heatmap.** For each scenario, plot the distribution of **(decision − anchor)** for the candidate anchors: the correct anchor → tight peak, cue_off → broad smear. This shows the mechanism directly.
- **Quantitative backbone:** per-mouse CV of the interval by anchor, with a test that **one anchor is significantly best**, across the 8 scenarios (group × bg_perf × outcome).
- **Stats caution:** the 7 anchors are not independent; some are subset-defined (`last_BG_lick` = bad trials only) or outcome-contaminated (`last_consumption`). Cleanest defensible claims: winner CV < cue_off (external-cue null) AND winner < next-best *self-generated* anchor, with multiple-comparison correction. Don't call CVs "tight" — they're ~0.26–0.43.
- **Hazard curves (Rebekah's idea):** thematically apt but keep **optional/supplement** — noisy in the tail, and they speak more to the commitment rule than to anchor identity; aligned densities make the anchor point more cleanly.
- **DATA PREREQ:** `anchor_grid.csv` has only 5 anchors. The 7-anchor × 8-scenario version needs the full per-anchor interval/CV table (all 7 anchors, split by group × bg_perf × outcome) re-output from the anchor analysis. **[CONFIRM / generate]**
- **Accept:** cue_off conspicuously worst; one anchor significantly best per scenario.

### E — the anchor switches with previous outcome
- **Message:** the reference flips with the previous outcome — the novel point; foreground it.
- **Data:** the per-anchor winner by outcome (last-1/3, good trials): rewarded → last_reward (31/31), omission → last_consumption (30/31), cue_off never.
- **Plot:** make the flip unmistakable — stacked bars (after-reward / after-omission) of best-anchor identity, or a slopegraph. Annotate the counts.
- **Relationship to D:** D shows it's an endogenous clock (alignment + significance); E shows *which* clock and that it switches by outcome.
- **Accept:** the switch is visible in one glance.

---

## How each panel hands off to the neural section (for legend / discussion)

- A → group = a between-subjects manipulation of interval length (rescaling/transfer check, not a head-to-head cross-group neural comparison).
- B/C → previous outcome is the clean trial-level label for the neural reward-history test; prediction is an **asymmetric** shift (omission > reward), larger in Long.
- D/E → re-anchor the neural decoder to the outcome-specific reference (last_reward after reward, last_lick after omission), not cue_off; behavior and the neural cue_off-null agree.

## Items to confirm

1. **Panel B/C data:** paths/columns for the R2M-corrected per-mouse ΔT, and the Stage-1 model + RF per-mouse CV scores (with/without reward-history features), same target/units.
2. **The 7-anchor × 8-scenario interval/CV table** for panel D (`anchor_grid.csv` has only 5 anchors); this also subsumes the `last_lick` question.
3. **Figure 2 = one column or two** (sets panel sizing; only matters at assembly, which is deferred).
4. **Target journal.** If Neuron/top-tier is the aim (vs Current Biology), the behavior likely needs a normative/mechanistic model of *why* mice use endogenous anchors (plus possibly a rate-efficiency "why this policy" panel from the flat-landscape result), and may lead the paper. Decide before over-investing.
