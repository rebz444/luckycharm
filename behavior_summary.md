# Behavior summary — Figure 1 (novel task + learnability)

Data: `/Users/rebekahzhang/data/behavior_data/exp2/trials_cleaned.csv` (one row per
trial) + `sessions_cleaned.csv`. **31 mice** already cleaned by Rebekah in
`6_data_cleaning` (mice training <10 sessions removed; outlier mice RZ038, RZ049
removed): Short BG `s` = 14 mice, Long BG `l` = 17 mice; 593,721 trials.
Code: `analysis/fig1/`. Figures: `figures/fig1/`.

**Narrative — Figure 1 sets up the puzzle that Figure 2 solves:**
1. **Task mechanics** — the trial layout (background → wait → consumption) and the
   reward function `p(t)`, with the reward-rate optimum per group (Task 1).
2. **Mice acquire competent, context-adapted behavior** — per-group acquisition curves:
   reward rate rises, misses fall, timing stabilizes over training (Task 2). They clearly
   engage and improve. (This is acquisition of *performance* — NOT a claim that they
   converge to the normative optimum; see point 4.)
3. **Short vs Long groups wait significantly different amounts** under the *same* reward
   function — the only difference is the background — so mice **adapt wait to background
   context** (Group difference).
4. **Yet both groups undershoot the reward-rate optimum** (Short −1.7 s, Long −0.6 s; shown
   in the group-difference panel). → **The puzzle: they clearly learn and adapt, but do not
   wait optimally — so what strategy are they actually using?** Figure 2 answers this, and the
   answer (cue-off anticipation via endogenous, outcome-selected anchors) explains all three
   observations at once: the **undershoot** (aiming *at* cue-off, not seconds past it), the
   **group difference** (different backgrounds → different anchors/intervals), and the
   **acquisition itself** (the timing anchor is *learned* — it drifts over training, Fig 2 §7).
   So Fig 1's "learning" and Fig 2's "strategy" are the same process at two resolutions, not a
   setup-then-reversal: the mice learn *their* solution, not the experimenter-intended optimum.

There is **no separate expert/novice criterion.** Neural data is collected on late
sessions and learnability is shown by the curves themselves, so where "trained
behavior" is needed (Task 1 empirical waits, group difference) we use each mouse's
**last 1/3 of sessions** as the trained-behavior proxy (`C.late_sessions`).

**Conventions (fixed with Rebekah):**
- All statistics per-mouse, then aggregated across mice — never pooled-trial
  (brief §0.1; pooling inflates n and fakes significance).
- Miss trials are kept and counted at the **60 s cap** wherever wait is used.
- Reward rate = session `rewards` / `session_time` (rew/s), from `sessions_cleaned`.

---

## Task 1 — Task characterization — CONFIRMED

- Optimal-wait values recovered numerically from `p(t)=0.9(1-e^{-t/3})` and
  `rate(t_w)=p(t_w)R/(t_bg+t_w+t_c)` (R=5, t_c=3): **Short 3.859 s** (expected 3.86),
  **Long 5.027 s** (expected 5.03). Match within rounding (|err| < 0.004 s).
  Figure `task1_reward_model.png` (reward-rate panel y-axis capped at 0.45).
- Empirical group-mean waits using the **last 1/3 of each mouse's sessions**
  (all 31 mice, per-mouse means then averaged, misses at 60 s; `C.late_sessions`):
  **Short 2.13 ± 0.20 s (n=14)**, **Long 4.44 ± 0.44 s (n=17)**.
  Figure `task1_empirical_waits.png`.
  - Both groups **undershoot** their optimum (Short by 1.72 s, Long by 0.58 s);
    Short < Long preserved. Matches the brief's ~2.08 / 4.29 s.

## Task 2 — Learning curves — CONFIRMED

Six per-mouse / per-session metrics (`task2_session_metrics.csv`): median
`time_waited`, CV of `time_waited`, reward rate, BG-violation rate (mean
`bg_repeats`/trial), miss-trial rate, fraction rewarded.

- **Time-course curves** (`task2_learning_curves.png`): each metric vs training
  session, mean ± SEM across mice, per group, + a "mice contributing per session"
  panel (late sessions thin out as cohorts end).
- **Paired early-vs-late box plots:** per mouse, first 5 sessions vs last 1/3, per
  group, with per-mouse connecting lines. Stars = per-group phase LMM (each group its
  own variance; `task2_stats.py`). Two layouts from one function:
  `task2_early_vs_late_box.png` (full 6-metric 2×3 grid) and the **Figure-1 panel**
  `task2_early_vs_late_box_4panel.png` (compact 1×4: **BG-violation rate, reward rate,
  miss rate, CV of wait** — the four metrics that cleanly show acquisition; median wait
  moves to the group-difference figure, fraction rewarded is redundant with reward rate).

**PRIMARY learning stat — per-group log(session) LMM (locked in):**
For each group separately (so each uses its own variance), fit
`metric ~ log1p(session)`, mouse random intercept + slope. log(session) gives a
monotonic rise-then-plateau learning curve (captures the curvature a straight line
dilutes) without the non-monotonic baggage of a `session²` term. Random intercept +
slope is the conservative "maximal" structure. All Task 2 stats live in one module,
`task2_stats.py`. Figure: `task2_logsession_fits.png` (data = per-session mean ± SEM,
curve = fitted model). Stats: `task2_lmm_logsession.csv`.

| Metric | Short BG | Long BG |
|---|---|---|
| **Reward rate** | ↑ ** (p=1e-3) | ↑ *** (p=3e-7) |
| **Miss-trial rate** | ↓ * (p=0.03) | ↓ ** (p=7e-3) |
| CV of wait | ↓ ** (p=3e-3) | n.s. |
| BG-violation rate | n.s. (p=0.09) | ↓ *** (p=2e-6) |
| Median wait | n.s. | n.s. |
| Fraction rewarded | n.s. | n.s. |

- **Narrative:** in *both* task variants mice significantly **increase reward rate**
  and **reduce miss trials** over training; **Short** additionally **sharpens timing
  precision** (CV ↓), **Long** additionally **suppresses background licking**
  (BG-violation ↓). Different variants, different learning signatures — both learn.
- **BG-violation (Short)** is a real but modest, front-loaded effect (mean 2.0→1.6,
  11/14 mice ↓): significant by the early/late contrast (`**`) and under random-
  intercept-only (`**`), but only trend-level (p=0.09) under the maximal random-slope
  model — reported honestly as such.
- Median wait and fraction rewarded are genuinely **flat** (n.s. every way) — stated
  as stable, not forced.
- Other models explored and removed as non-primary: paired Wilcoxon (underpowered),
  linear-only session trend (plateau-diluted), and trial-level + quadratic (over-reads
  transient curvature). The combined group×phase model is **kept** in `task2_stats.py`
  but used only for the **group difference + group×phase interaction**
  (`task2_lmm_group_phase.csv`), since its pooled variance distorts per-group learning
  when group variances differ.

## Group difference — Short vs Long wait time — CONFIRMED

The key Figure-1 claim: with an **identical reward function** (only the background
differs), the two groups wait significantly different amounts. Code:
`group_difference.py`. Figure: `group_wait_difference.png` (3 panels). Stats:
`group_wait_stats.csv`; per-mouse means `group_wait_per_mouse{,_late}.csv`.

Between-subjects design (14 Short vs 17 Long mice) → the **mouse** is the unit of
evidence (brief §0.1). The bracket statistic is a per-mouse Mann-Whitney U (and Welch
t) on the per-mouse mean waits, matched to the plotted unit.

| Window | Short (n=14) | Long (n=17) | Mann-Whitney | Welch t |
|---|---|---|---|---|
| **Late (last 1/3)** | 2.13 ± 0.20 s | 4.44 ± 0.44 s | U=12, **p=2.4e-5** *** | t=−4.74, p=9.9e-5 |
| All sessions | 2.18 ± 0.21 s | 4.48 ± 0.38 s | U=9, **p=1.4e-5** *** | t=−5.33, p=1.6e-5 |

- **Three-panel figure:**
  - **A (the claim):** per-mouse mean wait on **late** sessions, box + mouse dots +
    significance bracket; optima (3.86 / 5.03 s) overlaid faintly (Fig-2 undershoot
    preview). The two groups separate at the animal level (only ~1–2 mice overlap).
  - **B (robustness):** per-session mean ± SEM across mice over the **full** training
    progression — the gap is present from the first sessions and stable throughout, so
    it is a group property, not a late-session / learning artifact.
  - **C (distribution):** pooled-trial wait KDE per group (late sessions, descriptive,
    n=trials; sharp bandwidth `KDE_BW=0.03` over a faint histogram). Short has a tall
    narrow reactive peak ~1 s; Long's mode is later with heavier mass out to ~3–8 s —
    the trial-level shift behind the group means, previewing the Fig-2 mode story.
- **Robustness:** late-only and all-session windows give essentially identical means
  and effect sizes (both p < 1e-4). Because late sessions are the neural-recording
  window, the behavioral difference relating to neural data is fully present there.
- **Corroboration:** the trial-level LMEM in `7_LMEM.ipynb`
  (`time_waited ~ group * (session + session²) + trial`, mouse random intercept +
  slope) confirms the group effect controlling for the learning trajectory.

**→ The hinge into Figure 2.** Panel A overlays the per-group optima: **both groups settle
*below* their reward-rate optimum** despite the learning curves above. So Figure 1 ends on a
puzzle, not a victory lap — the mice acquire competent, context-tuned behavior yet do not wait
optimally. *What strategy produces competent-but-undershooting, context-adapted waiting?* That
is exactly what Figure 2 characterizes (and the strategy turns out to explain the undershoot,
the group difference, and the acquisition together).

---

### Reproduce

```bash
conda activate LUCKYCHARM
cd analysis/fig1
python run_all.py        # Task 2 -> Task 2 stats -> Task 1 -> Group difference
python task2_stats.py     # all Task 2 LMMs (log-session, phase, group×phase)
```

Outputs land in `results/` and `figures/fig1/`. Random seed fixed
(`common.RANDOM_SEED=0`); used only for jitter in scatters and KDE subsampling.

---
---

# Behavior summary — Figure 2 (behavioral strategy)

Code: `analysis/fig2/` (reuses `fig1/common.py` for the reward model + styling).
Figures: `figures/fig2/`. Same cleaned data as Fig 1.

**Conventions (fixed with Rebekah, Task 4):**
- Per-mouse, then aggregate across mice — never pooled-trial (brief §0.1).
- **Miss trials EXCLUDED** from the decomposition (≈0.95% of trials, pinned at the
  60 s cap; the cap spike would fake a second mode). Reported separately.
- There is **no expert/novice criterion** (Fig 1 dropped it); Task 4 reports two
  trained-mouse proxies: **all sessions** and the **last 1/3 of each mouse's sessions**
  (`C.late_sessions`, the same trained-behavior proxy used in Fig 1).
- Two trial filters are run and compared: **all trials** vs **`good_trial`** (no
  background licks). 2 session-sets × 2 filters = 4 conditions.
- Work done in **natural-log wait** space; mixture = Gaussian on log-wait (= lognormal
  modes). Components labeled by role and all reported (we do not pick one to call
  "the timed mode", since the choice flips the result): **reactive** = fastest
  (lowest log-mean), **dominant** = highest-weight (principal mode), **slow** =
  slowest (patient tail).

## Task 4 — Wait-time distribution decomposition — PROVISIONAL / MIXED

Outputs: `task4_per_mouse.csv`, `task4_group_summary.csv`,
`task4_tertile_control.csv`; `figures/fig2/task4_distributions_<cond>.png` (per-mouse
panel grids), `task4_dip_summary.png`, `task4_modes_vs_optimum.png`,
`task4_tertile_control.png`.

**(1) Multimodality (Hartigan dip test, committed falsifier).**
*What the test is:* the Hartigan & Hartigan (1985) dip test is a **non-parametric test
of unimodality** — null = the sample is drawn from *some* unimodal distribution (any
shape), alternative = ≥2 modes. The **dip statistic** is the largest vertical gap
between the empirical CDF and the nearest unimodal CDF (the best "flattened" fit); its
p-value compares that gap to the null dip distribution (the uniform is the
least-favorable unimodal reference). p<0.05 (our α) rejects unimodality. It assumes
nothing about component shape and **does not count or locate modes** — it only answers
unimodal vs. not (mode *locations/weights* come from the mixture in (2)). Run per mouse
on natural-log `time_waited` via the `diptest` package; summarized across the 4
conditions in `task4_dip_summary.png` (left panel) and shown per mouse (dip p in each
panel title) in `task4_distributions_<cond>.png`.
Condition-dependent:
- **All trials:** strongly non-unimodal — Short **14/14**, Long **16/17** (all
  sessions). The dip survives restricting to the last 1/3 of sessions (Short 11/14,
  Long 9/17).
- **`good_trial` only:** Short stays non-unimodal (**14/14** all sessions, 11/14 last
  1/3); **Long collapses toward unimodal** (8/17 all sessions, **3/17** last 1/3).
- Reading: a chunk of the "second mode" in the Long group is **background-lick
  trials** (BG restarts → short experienced waits). Short BG mice are robustly
  multimodal regardless of filter. So the *separable-mode* premise holds clearly for
  **Short**, and only **partially / fragile-to-filtering** for **Long**.
- **Power caveat (parallels the BIC caveat below):** the dip test detects *departure
  from unimodality*; it does not fabricate modes, but at large n it has the power to
  flag even small, behaviorally-minor departures, and significance ≠ effect size.
  `all_sessions` (~19k trials/mouse) therefore reads as more multimodal than
  `last_third` (~6k) partly for power reasons, not necessarily biology. The dip cannot
  count modes (≥2, not specifically 2): GMM lands on **K=3 more often than K=2** when
  there is structure (reactive + dominant + slow), so "multimodal", not "bimodal".

**(1b) Control — is the early→late drop in multimodality a training effect or a
power artifact?** The `all_sessions` vs `last_third` contrast confounds training stage
with sample size. De-confounded by comparing **first-third vs last-third sessions at
MATCHED n per mouse** (median ~5,365 trials/tertile; `task4_tertile_control.csv`,
`task4_tertile_control.png`): multimodality is **flat** (Short 12/14 → 11/14; Long
9/17 → 8/17) and the **reactive fraction** (mixture weight of the fastest log-wait
component — same definition as (2), *not* a dip-test output) **does not decline** (Short 0.217 → 0.218,
p=0.81; Long 0.178 → 0.216, p=0.43, if anything ↑). **Conclusion: the modes are real,
but the early/late difference is a sample-size/power effect, not a training-stage
loss of reactive trials.** (This control is *across-training*; it does not bear on a
*within-session* satiety mode, which would appear in both early and late sessions and
is a Task-6 question, not a marginal-distribution one.)

**(2) Mixture (descriptive only — BIC over-splits at large n).** Method (a *different*
test from the dip in (1), which only flags unimodal-vs-not): a **Gaussian mixture on
log-wait**, components K∈{1,2,3} selected per mouse by **BIC** (sklearn
`GaussianMixture`). The **reactive component is defined as the fitted cluster with the
shortest wait** (lowest log-mean), and its **"reactive fraction" = that component's
mixture weight**. With ~6–19k trials/mouse, BIC picks K≥2 for essentially every mouse,
so we lean on the **dip test** for the modality claim and treat component locations as
descriptive. Values in `task4_per_mouse.csv` (`reactive_loc_s`, `reactive_frac`) and
`task4_group_summary.csv`; visualized in `task4_dip_summary.png` (right panel = reactive
fraction per group) and the per-mouse mixtures in `task4_distributions_<cond>.png`.
- A **reactive component is consistent**: fastest mode ≈ 0.3–0.6 s carrying
  **≈21% of trials** in *both* groups (last 1/3, all trials: Short 0.22, Long 0.22).
  This is the candidate impulsive/reactive mode.

**(3) "Undershoot is a mixture artifact" hypothesis — partially supported, group-split.**
Figure `task4_modes_vs_optimum.png` (per-mouse dominant mode, slow mode, and overall mean
vs the reward-rate optimum, by group; values in `task4_group_summary.csv` /
`task4_per_mouse.csv`):
- **Long BG:** the **slow mode mean lands on the optimum** (≈5.13 s vs opt 5.03 s,
  last 1/3 / all trials), while the dominant mode (≈1.8 s) and overall mean (≈3.55 s)
  sit well below. So for Long, the mean's undershoot is consistent with a mixture
  artifact — a reactive mode + a sub-optimal dominant mode drag the average below an
  optimum that a patient sub-population does reach. (Slow-mode variance is high:
  per-mouse slow components range ≈3.5–12 s.)
- **Short BG:** **no mode reaches the optimum.** Slow mode ≈2.1 s, dominant ≈1.9 s,
  overall mean ≈2.0 s — all far below opt 3.86 s. The Short undershoot is **not** a
  mixture artifact; these mice genuinely under-wait even in their most patient mode.

**Status:** PROVISIONAL/MIXED. Separable modes confirmed for Short, fragile for Long
(filter-dependent). Reactive mode (~21%) present in both. Mixture-artifact account of
the undershoot holds for Long, fails for Short. Mixture component counts are *not*
claimed (BIC over-splits); the dip test is the load-bearing modality result.

**Caveats / open items:**
- BIC-selected K is unreliable here (large n); a per-mouse cross-validated or
  parametric-bootstrap mode count would firm up the K claim if needed.
- "Reactive" for K=2 mice can be ≈1 s rather than sub-second — the fast component is
  cleaner under K=3 / all-trials.
- Trained behavior is the **last-1/3** proxy throughout (no expert/novice criterion);
  both the all-sessions and last-1/3 session-sets are reported.

## Task 5 — Reward-history dependence (Stage-1 model) — CONFIRMED

Code: `task5_history_dependence.py`. Decisions (with Rebekah): uniform `time_waited`
(cue_off→decision) for both groups; **all sessions; all 31 mice**; misses excluded
from the predictive model. Per-mouse, then aggregate (brief §0.1).

**Part 1 — R2M-corrected ΔT asymmetry (reuses `delta_t_analysis.py`, NOT reimplemented).**
The repo engine computes ΔT(n+1)=T(n+1)−T(n) corrected for regression-to-the-median
(decile medians within block, "method A"); we aggregate its `excess_delta_t` per mouse,
stratified by trial-N outcome. Outputs `task5_r2m_asymmetry_{per_mouse,summary}.csv`,
`figures/fig2/task5_r2m_asymmetry.png`.
- **Omission updates > reward updates**, both groups (excess ΔT = how much the mouse
  lengthens the next wait beyond R2M):
  - Short: after reward **+219±57 ms**, after omission **+538±55 ms**;
    asymmetry **+319 ms** (Wilcoxon p=8.5e-4, **12/14** mice).
  - Long: after reward **+451±88 ms**, after omission **+1269±89 ms**;
    asymmetry **+818 ms** (Wilcoxon p=3.1e-5, **16/17** mice).
- Confirms the pre-existing asymmetry result and surfaces it as a Fig 2 panel.

**Part 2 — Stage-1 predictive model: does outcome history beat AR(1)+R2M out-of-sample?**
5-fold GroupKFold CV with whole **sessions held out** (so the AR structure can't be
memorized). Baseline = log(previous wait) [AR(1)+R2M]; +history adds previous reward
1–3 back; +full adds rolling reward rate, this-trial bg_length / bg_repeats /
num_bg_licks, within-session index. Targets: **direction** (longer/shorter than last,
logistic→AUC) primary; **log(wait)** (ridge→R²) stretch. Outputs
`task5_model_{per_mouse,summary}.csv`, `task5_predictive_model.png`.
- **History adds for every mouse, both targets, both groups:**
  - Direction AUC: baseline already **0.78 / 0.76** (R2M alone predicts direction well);
    Δ(+history) **+0.013 (Short, 14/14 mice ↑)**, **+0.025 (Long, 17/17 ↑)**, Wilcoxon
    p=1.2e-4 / 1.5e-5.
  - log-wait R²: baseline low (0.036 / 0.101 — continuous wait is hard, expected per
    §0.4); Δ(+history) **+0.043 (Short)**, **+0.057 (Long)**, all mice ↑, same p-values.
- Per §0.3 the reportable result is the **delta over baseline**, and it is positive and
  unanimous across mice → the "reward-history-driven" claim is **supported** (the
  Task-5 falsifier is *not* triggered).

**Status:** CONFIRMED. Two methodologically independent tests agree — a model-free
asymmetry (Part 1) and a cross-validated model-based delta (Part 2). That convergence
is why this is a confirmed finding, not a fitting artifact.

**What we can solidly conclude:**
1. **Wait time carries outcome history beyond autocorrelation/R2M**, and it generalizes
   **out-of-sample** (whole sessions held out → AR structure can't be memorized).
   Adding previous reward improves direction prediction for **31/31 mice** — the
   *unanimity* is the result.
2. **The history signal is asymmetric and behaviorally sensible:** omissions drive
   larger upward wait adjustments than rewards (after an omission the mouse lengthens
   the next wait more than R2M predicts). This is the clean, defensible quantity.

**What NOT to over-claim (locked-in qualifiers):**
- **The effect is modest.** Most *predictable* structure in "direction" is R2M itself
  (baseline AUC ~0.78/0.76); history adds only **~+0.01–0.03 AUC**. History matters but
  is a small reliable increment on a large R2M component — not the dominant driver.
- **Continuous wait stays hard to predict** (log-wait R² ~0.04–0.16 even with the full
  model; brief §0.4). We predict *tendency/direction*, not the precise wait.
- **Long > Short is descriptive, not a tested interaction.** Part-1 asymmetry is in ms
  and Long mice wait longer (bigger dynamic range), so part of that gap is scale; the
  scale-free Part-2 ΔAUC/ΔR² also favor Long, which is more convincing but still not a
  formal group×effect test. **[OPEN: optional group-level mixed model to firm this up.]**
- **Absolute ΔT level is not strongly interpretable** — excess ΔT was positive after
  *both* outcomes (R2M corrects mean-reversion, not slow within-block drift); only the
  asymmetry is load-bearing.
- **No mechanism/learning rule is established** — history *matters* and is *asymmetric*;
  we did not fit an RL update rule or show causality.
- Wilcoxon p hits its floor because all mice move the same way — p reflects n, not size.
- "Previous trial" = previous non-miss trial (misses dropped before lagging; <1%).

**Not addressed by Task 5 (→ Task 6):** whether history dependence is **uniform or
mode-specific** (e.g. carried by "engaged" trials but not "reactive" ones). Stage-1
pools all trials per mouse and cannot separate that — it is the Stage-2 GLM-HMM
question. Note the tension to carry forward: Task 4 found modes robustly separable for
**Short** but fragile for **Long**, whereas Task 5's history effect is *larger* in
**Long** — so expect cleaner GLM-HMM state separation for Short; treat Long cautiously.

## Task 6 — Trial-type modes (Stage-2 GLM-HMM) — SUPPORTED (reactive / engaged / timed)

Code: `task6_glmhmm_modes.py` + `glmhmm.py`. Decision (with Rebekah): **self-implemented
Bernoulli GLM-HMM** (numpy/scipy/sklearn only — no `ssm`/`dynamax`; zero env risk).
Engine validated on synthetic 2-state data: **state-recovery 0.92, weight correlation
0.999, transition matrix recovered exactly** (`python glmhmm.py`).

**Design (updated after Rebekah's review):**
- Emission = **direction** (longer/shorter than last). *Open question flagged: an
  ABSOLUTE short/long (or quartile) target may recover reactive/timed trial-types more
  cleanly than this difference target — see "(4)" below.*
- **Sequences = `[mouse, dir, block_num]`** (FIXED): `block_num` marks separate
  recordings **~1.7 h apart** (median block-boundary gap 6065 s vs ~0 s within-block),
  so blocks are independent chains — the latent state must not carry across a recording
  gap. (Matches the `8_HMM.py` convention.)
- **Inputs (12, all pre-decision):** log(prev wait), prev reward 1–3 back, rolling reward
  rate, this-trial **bg_length, log1p(num_bg_licks), mean_bg_lick_phase**,
  **log1p(prev consumption licks)**, **log1p(prev num_bg_licks)** (impatience carryover),
  **prev_miss** (was the last trial a miss — satiety signal, read from the raw sequence so
  it sees dropped misses), within-session index. *`bg_repeats` dropped — ~identical to
  num_bg_licks (equal in 99.8% of trials). bg-lick counts log1p'd (heavy-tailed, max ~700).*
  (Post-decision/outcome measures — current wait, current consumption licks, miss — are
  NOT inputs; used as independent validators in (4).)
- **Three emission targets compared:** `direction` (relative), **`short_long`** (absolute:
  wait > per-mouse median; Bernoulli) and **`logwait`** (continuous z-log-wait; Gaussian,
  closed-form WLS M-step — `glmhmm.GaussianGLMHMM`, also synthetic-validated). Outputs
  suffixed `_shortlong` / `_logwait`.
- K∈{2,3} by **session-held-out 3-fold CV log-lik** (whole `dir` held out; chains stay
  block-level). All sessions, all 31 mice.
- **Training-quality metrics (held-out):** **pseudo-R²** 0.12–0.17 (short/long 0.135 S /
  0.173 L; logwait 0.115 / 0.155) — modest, as expected for noisy trial-by-trial behavior;
  **state lift** over a single GLM is positive everywhere (+0.03 short/long, +0.08–0.09
  logwait) → the hidden states earn their keep. (Add a feature → watch pseudo-R²/CV-LL to
  test whether it helps; `task6_model_selection*.csv` carries all three numbers.)
Outputs: `trial_modes.csv` (**582,607 trials**, keyed mouse/group/dir/block_num/trial +
`state` + posteriors — neural-join key), `task6_state_weights.csv`,
`task6_state_behavior.csv`, `task6_model_selection.csv`,
`figures/fig2/task6_{model_selection,falsifier_contiguity,state_weights,state_validation}.png`.

**(1) State count.** **K=3 preferred for all 31 mice**, but the CV-LL margin over K=2 is
**modest** — do not over-claim exactly 3.

**(2) Falsifier (committed): do states differ in outcome-history weights?** **NOT
triggered for 23/31 mice** (triggered 3/14 Short, 5/17 Long; across-state |history-weight|
range mean 0.47 Short / 0.35 Long). → states **do** weight reward history differently —
this part is solid.

**(3) Temporal structure.** Contiguity is **target-dependent**: the binary models give
slow regimes (stickiness ~0.996, dwell ~150 trials), but **`logwait` switches far faster**
(stickiness ~0.87, dwell ~21 trials) — genuinely trial-resolved, still ≫ chance (~0.42).
So the continuous target gives the more trial-type-like (less session-regime-like)
decomposition. States are organized within the session by wait type (see (4)): reactive
(short) concentrates early, timed (long) late.

**(4) State-identity validation — the three states map onto reactive / engaged / timed.**
Two targets were run: `direction` (relative) and **`short_long`** (absolute: wait > per-mouse
median; outputs suffixed `_shortlong`). The right way to read identities is to **rank a
mouse's 3 states by mean wait, then profile them** (a single linear correlation is
mis-specified — the history-weight relation is an inverted-U, not monotonic). Canonical
profile (short/long target, mean across mice; `task6_canonical_profile_shortlong.png`):

| state (by wait) | mean wait | history weight | bg licks | reward frac | session position | next-miss rate |
|---|---|---|---|---|---|---|
| **short = reactive** | 1.25 s | 0.51 | **3.97 (most)** | 0.26 (lowest) | **0.41 (earliest)** | 0.0002 |
| **mid = engaged** | 2.20 s | **0.66 (highest)** | 2.88 | 0.37 | 0.52 | 0.0018 |
| **long = timed/satiating** | 5.21 s | 0.52 | 1.66 (least) | **0.53 (highest)** | **0.59 (latest)** | **0.018 (~90×)** |

**Satiety confirmed (Rebekah's prediction):** the late/long state precedes a miss **~90×**
more than the reactive state, and is the **most-miss state in 23/31 mice (short/long),
26/30 (logwait)**. So the late state is **timed AND satiating** — longest waits + highest
reward when it responds, but also where the mouse most often gives up. This *resolves the
earlier "timed vs satiated" ambiguity*: it is both faces of late-session disengagement, not
a pure "good" state. (`next_miss_rate` in `task6_state_behavior*.csv`.)

Per-mouse consistency (short/long target): short-state-is-most-impulsive (most bg licks)
**12/14 Short, 16/17 Long**; short-state-is-earliest **11/14, 16/17**; long-state-is-highest-reward
**14/14, 17/17 (unanimous)**. Within-session position is monotonic short→mid→long
(**0.41 → 0.49 → 0.62**) = **reactive-early → engaged-mid → timed-late**, exactly the
predicted ordering. The `direction` target recovers the **same** profile — so direction was
*not* muddled; the earlier "failure" was the bad linear metric, now corrected.

**Two framing corrections vs the a-priori prediction:**
- It is **not** "reactive has the lowest history weight." The **engaged (middle) state has
  the HIGHEST** history weight (inverted-U; strong in Short BG 0.53→0.86→0.46, flatter in
  Long). Reactive and timed (the extremes) both weight history *less*. Reactive is defined
  by **impulsivity + short wait + early position**, not by minimal history weight.
- The late-session long-wait state is **both timed AND satiating** (UPDATED with the
  `next_miss` validator, §"Satiety confirmed" above): longest waits + highest reward when
  it responds, but also where misses cluster (~90× the reactive state; most-miss state in
  23/31 mice). So the a-priori "satiated" expectation is partly realized — late session
  carries elevated misses — but it coincides with the best-timed trials rather than being a
  pure performance collapse.

**(5) How many states, really? — K by reproducibility, + the all-sessions neural labels.**
CV log-likelihood creeps up *monotonically* with K for both targets (logwait
−1.26→−1.23→−1.21→−1.20 for K=2→5; short_long −0.61→−0.59→−0.58→−0.58), so it **cannot
pick K**. The decisive criterion is **reproducibility** — refit each mouse from several
random inits, measure pairwise Adjusted Rand Index (`task6_k_selection.py`,
`task6_k_selection.csv`, `figures/fig2/task6_k_selection.png`):
- **`logwait` is most reproducible at K=2** (mean ARI **0.72**) and *declines* with K
  (0.62 / 0.45 / 0.47). Per-mouse best-K-by-ARI: **18/31 K=2, 12/31 K=3**, 1 K=5.
- **`short_long` has no stable low-K structure** (ARI only **0.16** at K=2, rising solely
  by fragmenting — 0.32 / 0.44 / 0.40 at K=3/4/5; best-K mostly 4).
→ The **continuous (logwait) target gives the stable decomposition; K=2 (reactive/timed)
is the reproducible, defensible choice**, with K=3 (reactive/engaged/timed) the richer
descriptive model a sizeable minority of mice still prefer. This **resolves the earlier
"K=3 margin is small" worry**: by likelihood K is genuinely ambiguous; by reproducibility
logwait-K=2 wins.

**All-sessions labels for the neural pipeline (with Ferran).** For the neural handoff we
relabel every trial with the **session cap removed** — all sessions incl. 71–98 where
recordings live (source `trials_training_analyzed.csv`, the 31 cohort mice; mean ~21k
trials, ~57 sessions/mouse). Per mouse: fit the **K=2 logwait** GLM-HMM, order states by
mean wait (0 = reactive, 1 = timed); a K=3 version is also provided. Reproducibility
across random inits: **K=2 mean ARI 0.61** (min 0.32), **K=3 mean ARI 0.67** (min 0.42).
The K=2 all-trials profile reproduces the capped fit — **reactive** (occ 0.42, wait
**1.60 s**, **most bg-licks 3.3**, reward 0.27, earlier pos 0.46) vs **timed** (occ 0.58,
wait **3.85 s**, reward **0.46**, later pos 0.54, ~3× next-miss). Per-trial labels keyed
mouse/dir/block_num/session_trial_num: **`trial_modes_k2_alltrials.csv`** (and `_k3_`) for
the neural join; profiles in `k2/k3_alltrials_{weights,behavior,stability}.csv`. Tier-1
figures: `make_tier1_plots.py` (K=2), `make_tier1_k3.py` (K=3); methods-slide figures
`make_methods_figs.py`.

**Status:** SUPPORTED. ~3 contiguous states (falsifier passes — they differ in history
weighting, 26/31 mice short/long) that map cleanly onto **reactive (short, impulsive,
early) / engaged (mid, history-tracking) / timed+satiating (long, high-reward but
miss-prone, late)**, consistent
across both targets and both groups. Labels are now evidence-backed (impulsivity, reward,
session-position signatures), not assumed. Reproducibility (ARI) favors **K=2
(reactive/timed) as the stable label set** for the neural handoff (mean ARI 0.61, all
sessions); K=3 is the richer descriptive split — see (5).

**→ Recontextualized by the timing-anchor account below (Figure 2 cont.).** The reactive/timed
split is corroborated as the two programs (§4), but that account also shows the *timing
reference* these states are organized around is **outcome-contingent** (§3) and currently
absent from this model's cue_off-anchored features. So the per-trial labels for the neural
decoder should ultimately come from the **per-anchor re-fit** (Figure 2 cont., "Next"), with
this fit as the validated baseline. Everything from here on is the consolidated strategy story.

**Caveats (important):**
- **Slow regimes, not fast trial-type interleaving** (stickiness ~0.996, ~2–3 switches/session).
  The states are slow within-session blocks, not trial-by-trial alternation.
- **"Reactive" (HMM) ≈ Task 4's reactive mode here** (short impulsive trials) — but the HMM
  one is a temporal regime; Task 4's is a marginal-distribution peak. Related, not identical.
- **K by likelihood is ambiguous** (CV-LL creeps up with K); now resolved by
  reproducibility — see (5): logwait K=2 is the stable label set (ARI 0.72), K=3 the
  richer descriptive model. The 3-way split is supported but not dramatic.
- The **history-weight inverted-U is clearer in Short BG**; in Long it is closer to monotonic.
- `reward_frac` rises with wait partly by construction (longer wait → higher p(reward)); the
  *impulsivity* (bg-lick) and *position* signatures are the independent identity evidence.
- Per-mouse `task6_state_{weights,behavior}_shortlong.csv` are the primary record; cross-mouse
  alignment figures are heuristic.

### Reproduce

```bash
conda activate LUCKYCHARM
cd analysis/fig2
python task4_wait_distribution.py     # Task 4
python task5_history_dependence.py    # Task 5 (imports repo-root delta_t_analysis.py)
python glmhmm.py                      # validate the GLM-HMM engine (synthetic recovery)
python task6_glmhmm_modes.py          # Task 6 capped fit (parallel; ~15 min, 8 workers)
python task6_k_selection.py           # K by reproducibility (ARI) — task6_k_selection.csv
python run_alltrials_labels.py        # all-sessions (uncapped) labels for the neural join
python make_tier1_plots.py            # K=2 tier-1 figures   (make_tier1_k3.py for K=3)
```

Outputs land in `results/` (CSVs) and `figures/fig2/`. Needs `diptest` (now in
`environment.yml`). Random seed fixed (`common.RANDOM_SEED=0`); used for GMM init,
scatter jitter; sklearn CV and GLM-HMM EM are deterministic (fixed seeds, GroupKFold).

---

# Figure 2 (cont.) — The timing-anchor account of strategy

Consolidated, **final** reading of the behavioral strategy. Where it conflicts with the
task-by-task framing above, this section wins (notably §3: the timing reference is set by reward
**outcome**, not by group). Tasks 4–6 feed in: Task 4's modes = the two programs (§4); Task 5's
history asymmetry = the reward-update story (§6); Task 6's GLM-HMM is to be **re-fit per-anchor**
once this account is locked (see "Next").

Primary condition throughout: **last-1/3 sessions, hit trials**; per-mouse statistic then
aggregated across mice (brief §0.1). Code: `analysis/fig2/anchors.py` (shared scaffolding) +
one script per analysis; state-tagged anchors precomputed by `build_state_anchors.py`.

**Method in one line.** A candidate "anchor" is a reference event; its *interval* to the
decision lick is a candidate internal clock. The reference a mouse times from is inferred as the
one whose interval has the **lowest per-session coefficient of variation (CV)** — the tightest
clock. Seven anchors: `cue_on`, `cue_off`, `last_lick` (pooled), `last_lick_bout`, `last_reward`,
and two built here from raw events — **`last_BG_lick`** (last background restart lick *within the
trial*) and **`last_consumption_lick`** (last consumption lick of the *previous* trial).

## The one-paragraph answer
Mice do **not** solve this as a patience / reward-maximization task. They reformulate it as
**cue-off anticipation**: predict when the background ends and respond there. They time from the
most recent salient event that locates them in the trial cycle — **the reward delivery when they
just got one, their own last lick when they didn't** — and **never from cue_off** (its worst
clock). They re-time a fixed interval from each action rather than integrating elapsed time, and
run two interleaved programs (react to cue_off / anticipate it). Because they aim *at* cue_off
rather than the rate-optimum seconds later, they systematically **undershoot** — a property of
the strategy, not a failure of patience. Reward history tunes where they aim. The two groups
reach different stable solutions to the identical reward function.

**This resolves the Figure-1 puzzle in one account:** the strategy explains the **undershoot**
(aiming at cue-off, not past it), the **group difference** (different backgrounds → different
anchors/intervals — §3/§5), and the **acquisition** (the anchor is learned and drifts over
training — §7). Figure 1's "mice learn and adapt" and this strategy are the same process at two
resolutions — the mice learned *their* solution, not the experimenter-intended optimum.

## Findings & evidence (§1–§7 + modeling)

*Each claim carries its finding, method, and backing data/plot in one place. The clean
top-to-bottom read is the one-paragraph answer (above) and the refined narrative (below).*

**Shared conventions (apply throughout).** Unit of evidence = the **mouse** (per-mouse statistic,
then aggregate — never pooled-trial; brief §0.1); n = **14 Short + 17 Long**. Primary session set
= each mouse's **last 1/3 of sessions**. **Anchor filter** (`anchors.filter_trials`): drop misses;
`bg_length ≤` group 97th pct; `bg_repeats ≤ {Short 7, Long 15}`; drop anchor times < 0.5 s. **CV**
= std/mean per session (≥3 trials), per-mouse = median, **best anchor = argmin**. **State-tagged
anchors** (`build_state_anchors.py`) from the raw per-lick `state`: `last_BG_lick` = within-trial
last `in_background` lick → decision (NaN on good trials); `last_consumption_lick` = the previous
trial's last `in_consumption` lick → decision (adjacent non-miss only). Seed `RANDOM_SEED = 0`.
**Strength tags.** Confidence (one axis): **STRONG** = independent readouts converge
and/or a committed falsifier passes, near-unanimous per mouse; **MODERATE** = holds in a
subset / single condition, or a named alternative remains; **WEAK** = suggestive but
incomplete, could flip. An orthogonal **(descriptive)** flag marks a
quantification/characterization rather than a test against a falsifier — so e.g. "STRONG
(descriptive)" = a well-measured description, not a passed inference test. Other
parentheticals — (headline), (relative), (publication-critical) — are emphasis, not strength.

### §1 — Mice do not time from cue_off — STRONG
Of 7 candidate anchors, cue_off — the reference the reward function is written in — has the
**worst** CV in both groups (per-mouse mean median-CV ≈ **1.31 Long / 0.99 Short** vs 0.37–0.49
for the winners); the committed falsifier ("cue_off must not be worst") **passes**, and replicates
on all-sessions. 20/31 "strong" CV calls; the hazard corroborates (winner > cue_off in 13/14
Short, 10/17 Long) and the cue_off hazard is reactive-shaped, not anticipatory. *(Weber is the
weakest leg — k>0 both groups but CV-trend flat only for Short → Long WEAK.)*
- *Method.* Three readouts: **CV** (argmin of per-mouse median session-CV; session-cluster
  bootstrap B=2000 + per-mouse one-sided Wilcoxon for the "strong" call); **hazard** (binned
  discrete-time response hazard, misses right-censored; peakedness index PI, "supports" if
  PI(CV-winner) > PI(cue_off)); **Weber** (per-session SD vs mean of the winning anchor).
- *Data* `anchor_id_per_mouse.csv` · *Plots* `anchor_id_cv_heatmap.png`, `anchor_id_hazard.png`,
  `anchor_id_agreement.png`.

### §2 — They predict cue_off, re-timing a fixed interval — STRONG (descriptive)
The median first lick lands at the background duration (**Short 1.02 s, Long 5.23 s**; Long's
first-lick density peaks at ~5 s), and successive inter-bout intervals stay roughly constant
across restarts (Short ~1.0 s; Long ~2.6→3.3 s) → re-timing a fixed interval from each lick, not
integrating elapsed time. *(Raw lick-to-lick ILIs ≈ 0.17 s = within-bout 6 Hz — must collapse to
bouts first.)*
- *Method.* Trial-level `first_lick` (from cue_on) per group; from raw events, background licks
  collapsed into bouts (gap > 0.5 s), successive inter-bout-onset intervals keyed by restart index.
- *Data* `cueoff_prediction_ili.csv` · *Plot* `cueoff_prediction.png`.

### §3 — The timing reference is endogenous and set by reward OUTCOME — STRONG (headline)
Splitting every trial by group × bg-performance × previous outcome gives one rule, shared by both
groups: **after a reward → time from the reward delivery; after an omission → time from the last
lick**. bg-performance is secondary (only Long bad+rewarded uses the restart lick); cue_off never
wins. *(Corrects an earlier "Long times from the restart lick", which was a subset-denominator
confound; the consumption anchor is outcome-contaminated — 13 vs 3.7 licks rew/omi, p<1e-4 —
handled by the split.)* Definitive grid (best anchor, # mice):

| group | bg | prev rewarded | prev omission |
|---|---|---|---|
| Short | good | last_reward 14/14 | last_consumption 13/14 |
| Short | bad  | last_reward 14/14 | last_consumption 9/14, cue_on 5 |
| Long  | good | last_reward 17/17 | last_consumption 17/17 |
| Long  | bad  | last_reward 11/17, last_BG 6 | last_consumption 16/17 |

- *Method.* State-tagged anchors built first; 8-cell grid, per cell per-session CV → per-mouse
  median → best (`anchor_grid.py`). Supporting: pooled-vs-split last-lick CV + per-mouse Wilcoxon;
  outcome contamination; good/bad stratification with matched-n subsampling.
- *Data* `anchor_grid.csv`, `anchor_by_outcome.csv`, `anchor_by_trialtype.csv`,
  `lastlick_decomposition.csv`, `conditional_anchor.csv` · *Plots* the matching `*.png`.

### §4 — Two interleaved programs: reactive + timed — MODERATE
Wait-from-cue_off is multimodal in **all 31 mice** (reactive-program falsifier not triggered) — a
reactive component (<0.5 s) plus a deliberate timed one (reactive fraction 0.17 Short / 0.06 Long).
*(The generative model shows the short-wait mode can emerge from one mechanic, so this is the
descriptive split, not a proven two-process necessity.)*
- *Method.* Per-mouse Gaussian mixture on log(wait-from-cue_off) (K=1–3 by BIC, floor 0.05 s) +
  Hartigan dip test; reactive = component < 0.5 s; matched-n tertile power control. Reuses
  `task4_wait_distribution.py`.
- *Data* `two_programs_per_mouse.csv` · *Plot* `two_programs.png`.

### §5 — The undershoot is a consequence of the strategy — STRONG
Long times ≈ the background duration (mean-BG, 5 s) from the restart lick (all 17, +1.2 s; rejects
min-BG and the optimum), landing near cue_off → undershoot by construction. The overall mean
undershoots both groups (p<0.001); for Long a patient sub-mode reaches the optimum (+0.10 s, p=0.75,
8/17 → mixture artifact), for Short none does (3/14 → real undershoot).
- *Method.* Mixture timed-component location; restart-frame target vs mean-BG/min-BG/optimum
  (per-mouse Wilcoxon of location − candidate); cue_off-frame dominant/slow component vs optimum.
- *Data* `target_interval_partA.csv`, `target_interval_partB.csv` · *Plot* `target_interval.png`.

### §5b — How costly is the undershoot? (rate efficiency) — STRONG (descriptive)
They do **not** maximize reward rate — the realized policy reaches only **~67% of max** (variability
is the cost). But the rate peak is *flat*, so the **mean** wait sits at **93% (Long, inside the 95%
band [3.35,7.47] s) / 85% (Short)**: undershooting the mean wait costs little rate.
- *Method.* Deterministic per mouse: `rate(t_w)=p(t_w)·R/(t_bg+t_w+t_c)` (R=5, t_c=3); realized =
  `mean_i p(w_i)·R/(t_bg+mean_i w_i+t_c)`; 95%-of-max tolerance band; efficiency = realized/max.
- *Data* `reward_rate_efficiency.csv` · *Plot* `reward_rate_efficiency.png`.

### §5c — What objective do they optimize? (inverse optimal control) — MODERATE (descriptive)
The group difference is diagnostic: a shared reward-probability target or a linear time-cost
predicts equal waits (both **rejected**); only a **rate** objective makes the wait depend on the
background. A single impatience parameter — counting only **~47% of the trial overhead** —
reproduces both groups (predicted 2.84 / 3.77 s vs empirical 2.50 / 4.01 s; per-mouse α = 0.39
Short / 0.67 Long). The undershoot is rate-optimization with quantified impatience.
- *Method.* Three one-parameter objectives; group difference as the eliminator; single global α
  (rate with subjective overhead `p(t)/(α·(t_bg+t_c)+t)`) fit by least squares of predicted vs
  empirical deliberate-mean wait (t* = mean of ≥0.5 s trials).
- *Data* `inverse_optimal.csv` · *Plot* `inverse_optimal.png`.

### §6 — Reward history tunes the aim — STRONG (asymmetry) / MODERATE (clock-speed)
An omission lengthens the next wait (**+740 ms Short / +1426 ms Long** on clean good→good pairs,
p<0.001); the update is multiplicative (clock-speed-like) for **Long on clean trials** (p=0.007)
and additive for Short. It is a **genuine interval update, not anchor displacement** — it survives
anchor-distance control and is *larger* in the anchor frame (+1954 / +3010 ms).
- *Method.* AR-controlled omission coef (per-mouse OLS `wait_n ~ wait_{n-1} + omission_{n-1}`,
  good→good pairs); additive-vs-multiplicative by session-blocked 5-fold CV out-of-sample RMSE;
  mediation with anchor-to-cue_off distance as covariate and in the anchor frame. Builds on Task 5.
- *Data* `clock_speed_per_mouse.csv`, `reward_good_trials.csv`, `anchor_distance_control.csv` ·
  *Plots* the matching `*.png`.

### §7 — The strategy is learned, and group-specific — MODERATE
Long is stable from early training (1/17 shift; cue_off always worst); Short drifts toward the
reward clock (10/14) as its restart-lick timing degrades (CV 0.50→0.56). The **bridge to Figure 1**:
the acquisition curves are this strategy being refined. *(Per-stage argmax uses the full set, so the
BG-lick subset-confound applies; the drift itself is robust.)*
- *Method.* Anchor-ID (CV best) recomputed within early/mid/late session thirds; per-mouse
  early→late shift; hazard-vs-CV agreement on the 4 meaningful anchors.
- *Data* `anchor_validation_q4_drift.csv`, `anchor_validation_q3.csv` · *Plot* `anchor_validation.png`.

### Caveat — post-reward restart licks are consummatory spillover — STRONG (descriptive)
After a reward the next trial is far more likely "bad" (P(bad) 0.61/0.39 Short, 0.67/0.33 Long,
p<1e-4), but those licks land at cue_on (phase **0.045** vs 0.365 after omission, p<1e-5) — the
mouse is still licking from the reward. ~⅓ are the same continuous bout as the consumption (32–49%
of post-reward bg licks; ~8–11% of all trials) → the 3 s window sometimes truncates the bout —
**bounded, and immaterial to the timing claims** (these licks are at cue_on, non-timing). Robustness
re-run (reclassify same-bout licks) still to do.
- *Method.* P(bad | prev outcome) per mouse; first-bg-lick phase within the background; same-bout
  gap (last consumption lick n−1 → first bg lick n) vs a 0.25/0.5 s within-bout threshold, from raw
  events.
- *Data* `reward_spillover.csv`, `consumption_spillover.csv` · *Plots* the matching `*.png`.

### Predictive bridge — strategy features recover the RF — STRONG (relative)
Under per-mouse, session-held-out CV, **8 strategy-named features recover 86% of a kitchen-sink
random forest's R²** (Long 0.29 vs 0.33; Short 0.15 vs 0.19) vs **21%** for an AR baseline
(strategy-linear 69%) — the RF's accuracy *is* the strategy, not hidden complexity. Absolute R² is
modest (continuous wait is noisy); the claim is *relative* (matches the ceiling).
- *Method.* Per-mouse, whole-session-held-out 5-fold GroupKFold, target log(wait), R². Models: AR
  (prev wait), strategy-linear (8 named features, Ridge), strategy-RF (same 8), kitchen-sink RF
  (~25 legal pre-decision features).
- *Data* `rf_bridge.csv` · *Plot* `rf_bridge.png`.

### Generative model — strategy simulator vs baselines + ablations — STRONG (publication-critical)
A per-mouse simulator (re-timing an interval from each lick + a reactive mixture + a reward-tuned
interval), fit by ABC and tested on held-out sessions. **M_optimal rejected** (cannot undershoot);
**M_cueoff fits the wait distribution but predicts zero restarts** (real ~47%) → the mechanism is
identified by **held-out structure**, not the marginal. **M_full reproduces the wait distribution,
the undershoot, and — unfitted — the restart rate (Long 0.40 ≈ 0.47), the wait–bg slope, and the
omission shift**, with fitted interval μ ≈ the BG duration. Ablations: reward update **necessary**;
reactive program **marginally redundant** (short-wait mode emergent). *Nuance: ABC fits summary
stats, not the full likelihood; the anchor identity (§3) is not in the generator.* Held-out ladder:

| | held-out LL↑ | restart (held-out) | wait~bg slope | omission (ms) |
|---|---|---|---|---|
| **Long** real | — | 0.47 | −0.25 | +1322 |
| M_full | −1.62 | **0.40** | −0.13 | **+1325** |
| M_cueoff | −1.61 | **0.00** | −0.03 | — |
| M_optimal | **−2.00** | 0.00 | −0.03 | — |
| M_noupd (ablation) | — | — | — | **−2** |

- *Method.* ABC fit on TRAIN sessions (wait quantiles + reactive fraction + undershoot); held-out
  test eval = per-trial wait log-likelihood (histogram density) + unfitted restart rate &
  wait-vs-bg slope + AR-omission coef from a sequential reward-update sim; ladder M_full / M_cueoff
  / M_optimal + ablations M_noupd / M_noreact.
- *Data* `generative_model.csv` · *Plots* `generative_model.png`, `generative_model_comparison.png`.


## The refined narrative (paper-facing)
Mice reframe a waiting-for-reward task as a **cue-off anticipation** task. They predict the end of
the background and respond there, timing a learned interval — re-set from each action, not
integrated — from the **most recent salient landmark that locates them in the trial cycle**: the
**reward** when they just received one, **their own last lick** when they did not. The timing
reference is therefore **endogenous and dynamically selected by reward outcome**, never the
experimenter-defined cue-off (its least reliable clock). Behavior is a mixture of reacting to
cue-off and anticipating it. Because they aim *at* cue-off rather than the reward-rate optimum
seconds later, they **systematically undershoot** — an emergent signature of the anticipation
strategy, not a failure of patience or precision (real undershoot in Short; a mixture artifact in
Long, whose patient sub-population reaches the optimum). Reward history **tunes the aim** —
proportionally / clock-speed-like in the long-background group, by a fixed offset in the short.
The two groups reach **different stable solutions to the identical reward function**, shaped by
how much usable timing structure their background provides.

The throughline: **the timing reference is the dependent variable.** The discovery is that
animals choose *what to time from* based on outcome, and that this — not impatience — explains the
canonical undershoot.

## Publication assessment (candid)
**Novel / publishable hook:** (1) the timing reference is **endogenous and outcome-contingent** —
most timing/waiting work assumes the animal times from the task-defined event; showing
rigorously and at scale (31 mice, ~594k trials) that it instead times from its own reward/action
and *switches* reference by outcome is a genuine conceptual contribution; (2) **reframing
undershoot as an anticipation signature** rather than suboptimal patience. Supporting structure
(fixed-interval re-timing, two programs, multiplicative-in-Long reward updating) is solid.

**What reviewers will press, and our answers:** (a) the anchor inference is correlational
(CV-argmin) — **answered** by the trial-by-trial outcome switch (§3) and the generative model
(Phase 2), which identifies the mechanism via held-out structure the baselines cannot produce;
(b) prior art — using self-generated actions to bridge delays connects to **mediating / collateral
behavior** and behavioral theories of timing (Killeen); cite and differentiate (the novelty is the
*outcome-contingent switching* and scale, not the mere existence of self-cuing) — **still to
write**; (c) reward-history effects are well-trodden, so the asymmetry alone won't carry novelty —
mitigated by the genuine-update control (§6) and the generative reproduction; (d) the spillover
robustness control (caveat 2) is quantified but the same-bout-excluded re-run is **still to run**.

**Verdict (updated — the model is now built).** The publication-critical generative
model-comparison is **done**: M_full reproduces the wait distributions, the undershoot, the
restart structure, and the reward-history shift while reward-rate-optimal and cue_off-timing
models cannot (Phase 2 above). That converts the battery from a rich characterization into a
result and directly answers the correlational critique. **Paired with the neural data** (anchor /
program labels feeding the decoder) this is a strong foundation for a high-impact paper; an
anchor- or program-specific neural signal would elevate it substantially. As a **standalone**
behavioral paper it is now a credible specialized-venue submission (eLife / J Neurosci / PLoS Comp
Biol; Current Biology a stretch alone), with the remaining lifts being mostly writing: situate
against the timing literature, run the same-bout-excluded robustness check, and (optional) fold
the explicit anchor identity into the generator so it reproduces the anchor-CV pattern too.

## Next (before the neural portion)
1. ~~Anchor-distance covariate test~~ **DONE** (§6) — the reward-history effect is a genuine
   interval update, not anchor displacement (it survives anchor control and grows in the anchor
   frame). `anchor_distance_control.py`.
2. ~~Generative model-comparison~~ **DONE** (publication-critical piece) —
   - **Phase 1** predictive bridge: strategy features recover 86% of the RF (`rf_bridge.py`).
   - **Phase 2** generative simulator (`generative_model.py`): M_full reproduces the wait
     distribution + undershoot + (held-out) restart rate, wait-bg slope, and omission shift;
     M_optimal & M_cueoff fail; fitted μ ≈ BG duration (Long); reward-update ablation necessary;
     reactive-program ablation shows the short-wait mode is emergent (parsimony). The one piece
     not yet modeled: the anchor *identity* (§3) — the generator reproduces wait *structure*, not
     the anchor-CV pattern; folding the explicit reward/last-lick anchor in is a future refinement.
3. **Re-fit Task 6 GLM-HMM per-anchor** with leakage-safe, anchor-specific features, now that the
   anchor account and the outcome/trial-type contingency are settled — this produces the per-trial
   state labels for the neural decoder.

## Reproduce (full strategy battery)
```bash
conda activate LUCKYCHARM
cd analysis/fig2
python build_state_anchors.py     # state-tagged anchors -> results/state_tagged_anchors.csv
python anchor_id.py               # §1 cue_off worst; CV+hazard+Weber readouts
python lastlick_decomposition.py  # last-lick split (pooled vs BG vs consumption)
python anchor_by_trialtype.py     # anchor by good/bad trial
python anchor_by_outcome.py       # consumption-lick outcome contamination + CV split
python anchor_grid.py             # §3 DEFINITIVE grid: group x bg-perf x outcome
python two_programs.py            # §4 reactive + timed mixture
python target_interval.py         # §5 undershoot + mean-BG vs min-BG vs optimum
python reward_rate_efficiency.py  # §5b rate-efficiency: flat maximum, realized ~67% of max
python inverse_optimal.py         # §5c inverse optimal control: rate obj. underweighting overhead
python conditional_anchor.py      # trial-type-contingent anchor (matched-n)
python clock_speed.py             # §6 additive vs multiplicative (all trials)
python reward_good_trials.py      # §6 reward modulation on clean good->good pairs
python anchor_validation.py       # §7 drift over training + hazard-vs-CV cross-check
python cueoff_prediction.py       # §2 first-lick density + restart re-timing (raw events)
python reward_spillover.py        # caveat 2: spillover vs probe
python consumption_spillover.py   # caveat 2: same-bout / task-design check
python anchor_distance_control.py # §6: reward effect genuine vs anchor-displacement (mediation)
python rf_bridge.py               # Phase 1: strategy features recover the RF ceiling
python generative_model.py        # Phase 2: strategy simulator vs M_cueoff / M_optimal ladder
```
Outputs: `results/*.csv` + the matching `figures/fig2/*.png`. Reuses `timing_anchor_cv.ipynb`
(CV/filter), `hazard.ipynb` (hazard estimator), `task4_wait_distribution.py` (mixture),
`delta_t_analysis.py` (Item-6 conventions). Seed `common.RANDOM_SEED=0`.
