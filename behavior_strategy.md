# Behavior strategy — Figure 2 v2 (panel build)

Living compilation of the **Figure 2 v2** behavioral-strategy panels, built
*individually for review* per `figure2_v2_build_brief.md` (rev. 2). We are **not**
assembling the publication multi-panel figure yet — each panel stands alone so
content and flow can be checked before assembly.

**One-sentence thesis.** Mice don't track the reward function — they run a
**context-set, outcome-updated, internally-anchored timing policy.** The panels are
the beats of that sentence and read as one argument; the figure also sets up the
neural analysis.

> Relationship to `behavior_summary.md`: that document is the full task-by-task
> record (Tasks 4–6 + the timing-anchor account). This document is the **v2 figure
> narrative** — the same evidence, re-cut into the five panels Rebekah specified, with
> the panel-specific numbers and files. Where the two differ on framing, the v2 brief
> wins (e.g. Panel D leads with alignment, not a CV heatmap).

---

## Code / outputs

- **Code:** `analysis/fig2_v2/` — one script per panel, reusing the validated
  `analysis/fig2/{common,anchors}.py` so panel numbers stay identical to the locked-in
  results. `panels_common.py` holds the palette, v2 output paths, and save/note helpers.
  `run_panels.py` builds everything.
- **Figures:** `behavior_data/analysis/figures/fig2_v2/` — named PNG per panel
  (vector, editable fonts: `pdf.fonttype=42`).
- **Results / notes:** `behavior_data/analysis/results/fig2_v2/` — derived tables + a 2–4
  line `*_note.txt` per panel (what it shows / key numbers / status).

```bash
conda activate LUCKYCHARM
python analysis/fig2_v2/run_panels.py
```

## Conventions & hard constraints (from the brief — not violated silently)

1. **Trials = last 1/3 of each mouse's sessions** (no expert criterion; matches Fig 1).
   Per-mouse throughout; **never pool trials across mice for a statistic** (pooling only
   for descriptive density shape, labelled as such).
2. **Panel B uses R2M-corrected ΔT** (reuses the Task-5 / `delta_t` output), never raw
   `w_{n+1}−w_n`.
3. **No clock-speed / additive-vs-multiplicative panel** (out of scope for this figure).
4. **Panel D leads with outcome-resolved alignment distributions**, not a CV heatmap.
5. **Show every mouse** — unanimity (31/31, 30/31, all-same-sign, N/31 improved) is the
   selling point; per-mouse marks are the hero, group summaries secondary.
- **Palette:** Short = amber `#ffb400`, Long = periwinkle `#9080ff`.
- n = **14 Short + 17 Long mice**.

---

## The argument, in five beats

| Panel | Beat | One-line claim | Status |
|---|---|---|---|
| **A** | *context sets it* | identical p(t), separated policies | CONFIRMED (provisional placement) |
| **B** | *outcome updates it* | omission lengthens next wait > reward does | CONFIRMED |
| **C** | *we can predict it, and reward history is necessary* | simple model ≈ RF ceiling; removing reward history hurts | CONFIRMED |
| **D** | *timed from an endogenous anchor* | cue_off is the worst clock; a self-generated anchor is tightest | STRONG |
| **E** | *the anchor switches by outcome* | reward → last_reward; omission → last_consumption; cue_off never | STRONG (headline) |

---

## Panel A — context sets the policy  *(`fig2_pA_context`)*  [PROVISIONAL — may move to Fig 1]

**Message.** Under one shared reward function `p(t)=0.9(1−e^{−t/3})`, the two background
groups settle on **separated waiting policies** — the only difference is the background
duration.

**Method.** last-1/3 sessions, hits only (misses excluded, fig2 convention). The **mouse
is the unit of evidence**: per-mouse median (and mean) wait; Mann–Whitney U across mice;
Cliff's δ effect size.

**Key numbers.**
- Per-mouse **median**: Short **1.34 s** vs Long **1.83 s** — MWU U=60, **p=0.020 \***, δ=0.50.
- Per-mouse **mean**: Short **2.05 s** vs Long **3.55 s** — MWU **p=9.2e-5 \*\*\***, δ=0.83.
- The median compresses the gap because **both groups share a tall reactive mode ~1 s**; the
  mean (the policy descriptor Fig 1 uses) separates strongly. Both groups sit **below** their
  rate optimum (3.86 / 5.03 s) — the **Fig-1 hinge**.

**Files.** `figures/fig2_v2/fig2_pA_context.png`; `results/fig2_v2/fig2_pA_per_mouse.csv`.
**Status.** CONFIRMED (animal-level difference). *Placement provisional — overlaps Fig 1's
group-difference panel; Rebekah to decide whether it lives here or in Fig 1.*

## Panel B — outcome updates it, asymmetrically  *(`fig2_pB_update`)*

**Message.** The previous trial's **outcome** shifts the next wait, and the shift is
**asymmetric** — an omission lengthens the next wait more than a reward does.

**Method.** Reuses Task-5 **R2M-corrected excess ΔT** (regression-to-the-median corrected;
*not* recomputed, *not* raw dw). Per-mouse paired Wilcoxon, excess(omission) vs excess(reward),
per group. **Honest framing:** excess ΔT is positive after *both* outcomes (R2M removes
mean-reversion, not slow within-block drift); only the **asymmetry** is load-bearing.

**Key numbers.**
- Short: reward **+218 ms**, omission **+538 ms** → asymmetry **+319 ms** (Wilcoxon **p=4.3e-4**, **12/14** mice).
- Long: reward **+451 ms**, omission **+1269 ms** → asymmetry **+818 ms** (Wilcoxon **p=1.5e-5**, **16/17** mice).

**Files.** `figures/fig2_v2/fig2_pB_update.png`; source `results/task5_r2m_asymmetry_per_mouse.csv`.
**Status.** CONFIRMED (asymmetry near-unanimous per mouse, both groups). Larger in Long
(descriptive — partly dynamic-range scale; not a tested interaction).

## Panel C — a predictive model captures the wait, and reward history is necessary  *(`fig2_pC1_predict`, `fig2_pC2_reward_necessity`)*  [REVISED]

Two sub-panels; the point is **affirmative** (the model predicts behavior and needs reward
history), not just convergent validity. Per-mouse, **whole-session-held-out CV**, target
log(wait).

**C1 — model predicts; simple model ≈ RF ceiling.** Performance reported as the **increment
over an AR(1)/R2M baseline** (absolute R² is mostly autocorrelation). A small set of
**interpretable strategy features (RF)** reaches the **kitchen-sink RF ceiling**:
- strategy-RF recovers **86%** of the ceiling in absolute R² (0.228 vs 0.265; matches
  `behavior_summary`), **79%** by the stricter increment-over-AR median (gap **0.038 R²**).
- strategy-linear recovers **69%** (absolute). → the RF's accuracy **is** the strategy, not
  hidden complexity.

**C2 — reward history is necessary.** The **held-out drop** when reward-history features are
removed (Δscore), *not* RF impurity importance (biased / splits credit across correlated
features). Adding reward history to the AR(1)+R2M baseline improves held-out R² in **31/31
mice**:
- Short median Δ **+0.043** (**14/14**, Wilcoxon p=6.1e-5); Long median Δ **+0.056** (**17/17**, p=7.6e-6).

**Demoted to supplement.** The model-free vs model-based agreement check (convergent
validity) — kept elsewhere, not a Fig-2 panel.

**Files.** `figures/fig2_v2/fig2_pC1_predict.png`, `fig2_pC2_reward_necessity.png`;
sources `results/rf_bridge.csv`, `results/task5_model_per_mouse.csv`.
**Status.** CONFIRMED (simple model ≈ RF ceiling; reward history necessary, unanimous).

## Panel D — timed from an endogenous, outcome-contingent anchor  *(`fig2_pD_anchorID` + `fig2_pD_cv_backbone`)*  [REVISED]

**Message.** The wait is timed from a **self-generated anchor**, not the experimenter's
cue-off. cue_off is the **worst** clock everywhere; a self-generated anchor is the tightest.

**Primary visual = alignment** (`fig2_pD_anchorID`): per scenario, the distribution of
**(decision − anchor)** for the candidate anchors — the self-generated winner (filled) is a
tight peak, **cue_off (red dashed) is a broad smear**. **Quantitative backbone**
(`fig2_pD_cv_backbone`): per-mouse CV by anchor across the 8 scenarios (group × bg_perf ×
prev_outcome), winner starred, cue_off conspicuously worst.

**New computation.** This panel **generates the full 7-anchor × 8-scenario per-mouse CV
table** the brief flagged as a prerequisite (`anchor_grid.csv` had only 5 anchors). Anchors:
cue_on, cue_off (external) · last_lick, last_lick_bout, last_reward, last_BG_lick,
last_consumption_lick (endogenous).

**Stats (defensible-claim set, Bonferroni × 8 scenarios).** Winner CV < cue_off (external
null) **AND** winner CV < next-best *self-generated* anchor.
- **cue_off wins 0/8 scenarios.** A self-generated anchor is tightest in every scenario.
- Winner **beats cue_off in 8/8** scenarios (Bonferroni p ≤ 6e-4).
- Winner **beats the next-best endogenous anchor in 7/8**; the lone exception is
  **Long / bad / rewarded** (winner last_reward vs last_lick, Bonferroni p=0.20) — the known
  subset-confound region where the BG-restart lick competes.
- Winner CVs **~0.22–0.44** vs cue_off **~0.73–1.29**. CVs are not absolutely tight — we say
  "**tightest**", not "tight" (per brief).

**Files.** `figures/fig2_v2/fig2_pD_anchorID.png`, `fig2_pD_cv_backbone.png`;
`results/fig2_v2/fig2_pD_anchor_cv.csv` (the full 7×8 table), `fig2_pD_anchor_stats.csv`.
**Status.** STRONG (cue_off worst everywhere; endogenous winner significant), with the
non-independence of the 7 anchors explicitly noted.

## Panel E — the anchor switches with the previous outcome  *(`fig2_pE_switch`)*

**Message — the novel point, foregrounded.** The reference the mouse times from **flips with
the previous outcome**.

**Method.** **Good trials only** (clean comparison: `last_BG_lick` is undefined on good
trials, so it cannot win by the subset-denominator confound that contaminates the pooled
split). Best anchor per mouse per outcome from the project-standard per-session → per-mouse-
median CV (`anchor_grid.csv`, bg_perf split). Stacked bars of best-anchor identity.

**Key numbers (last-1/3, good trials).**
- After **reward → last_reward** (**31/31** mice).
- After **omission → last_consumption** (**30/31**; 1 Short mouse → cue_on).
- **cue_off never wins** in either condition.

**Files.** `figures/fig2_v2/fig2_pE_switch.png`; `results/fig2_v2/fig2_pE_switch_counts.csv`.
**Status.** STRONG (headline; near-unanimous per mouse, both groups). **D vs E:** D shows it's
an endogenous clock (alignment + significance); E shows **which** clock and that it switches.

---

## Hand-off to the neural section (for legend / discussion)

- **A** → group = a between-subjects manipulation of interval length (rescaling/transfer
  check, not a head-to-head cross-group neural comparison).
- **B/C** → previous outcome is the clean trial-level label for the neural reward-history
  test; the prediction is an **asymmetric** shift (omission > reward), larger in Long.
- **D/E** → re-anchor the neural decoder to the **outcome-specific reference** (last_reward
  after reward, last_lick/last_consumption after omission), **not cue_off**; behavior and the
  neural cue_off-null agree.

## Open items / to confirm (carried from the brief)

1. **Panel A placement** — keep in Fig 2 or move to Fig 1 (overlaps the group-difference panel)?
2. **Figure 2 = one column or two** — sets panel sizing; only matters at assembly (deferred).
3. **Target journal** — if Neuron/top-tier (vs Current Biology), the behavior likely needs a
   normative/mechanistic model of *why* mice use endogenous anchors (and possibly a
   rate-efficiency "why this policy" panel from the flat-landscape result). Decide before
   over-investing in assembly.
4. **Assembly is deferred** until content/flow sign-off on these individual panels.

## Changelog

- *2026-06-26* — Initial v2 panel build: A–E created and reviewed individually; Panel D
  generates the full 7-anchor × 8-scenario CV table (new); all panels reuse locked-in
  `analysis/fig2` machinery so numbers match `behavior_summary.md`.
