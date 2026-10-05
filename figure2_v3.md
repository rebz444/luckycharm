# Figure 2 — Strategy Frameworks & Test Plan (converged)

The actionable plan from working through Fig 2's strategy. **Supersedes** the critical-review
memo's undershoot / interval sections (`§0.2`, `§2.3`, `H1`), which framed the undershoot as
rate-efficiency / impatience-discounted-optimum — we've since moved to the mixture + censoring
account below. The memo's claim inventory (`§1`), other holes, neural hand-off (`§4`), and
strength-graded prose (`§5`) still stand.

---

## Read this first: the observation model censors the behavior

Everything downstream depends on one fact about the task:

- **You only observe waits *after* cue_off.** Any intended lick *before* cue_off lands in the
  background → restart → it is recorded as a **bg restart, not a wait**. So a population that
  aims *at* cue_off has its early (undershooting) tail **hidden inside the bg restarts**; you
  see only its right tail. "No left tail in the wait distribution" is therefore *not* evidence
  against cue_off-aiming, and the dip test — run on the observed post-cue_off wait — structurally
  cannot see this population.
- **Not all bg restarts are anticipatory.** Early-phase restart licks (near cue_on, phase ≈0.05,
  concentrated after reward) are **consummatory spillover** from the previous trial
  (`reward_spillover` result), not aims at cue_off. **Late-phase** restart licks (near the
  background's end) are the anticipatory-aim candidates. Any restart-based test must split licks
  by within-background phase, or spillover will contaminate it.

Consequence: raw restart counts conflate spillover with anticipation, and modality tests on the
observed wait under-detect the censored population. Every test below accounts for this.

---

## The three frameworks

The question reduces to: *what is the short / undershooting mass, and why is Short farther from
its optimum (2.1 vs 3.86) than Long (4.44 vs 5.03)?*

| | The short mass is… | Group difference is… | Standing evidence |
|---|---|---|---|
| **A. Single discounted target** | the real target — they aim short (slowly-rising reward curve and/or can't time long) | a real difference in the timed **target** (Short's ≈2.1) | Long slow-mode at optimum & Short's robust multimodality both sit awkwardly with A |
| **B. Two timing populations** *(current lead)* | a distinct **cue_off-timing** population; its early aims are censored into bg restarts | a **proportion** difference (Short = more cue_off-timers); timed target may be fine but diluted | first-lick at BG end; short cluster is history-modulated; censoring; Short multimodal |
| **C. Timed + reactive/impulsive** | genuine reaction / impulsivity, not timing toward anything | more impulsive trials in Short | weakened by the short cluster's history-modulation + censoring, but a pure-impulsive sub-component may still coexist with B |

**The decisive unknown:** whether Short's *clean-timed* trials aim short (**A**) or only look
short because the mean is diluted by cue_off-timers (**B**). Dynamics (engagement drift +
outcome-driven anchor switching) overlay whichever wins — not a separate rival.

---

## Tests

Four framework tests (**1–4**), each confirms or kills a framework (core decisive set = **1, 3, 4**;
**2** is a cheap rider on **1**), plus **Test 5** — a *mechanism* test characterizing what kind of
clock the timing is (added after 1–4). All per-mouse then aggregate; last-1/3 sessions; misses
excluded unless noted.

### Test 1 — Is there a censored cue_off-aiming population? · **B existence** · do first
- **Trials:** non-`good_trial` (≥1 bg lick), per mouse; last-1/3; misses excluded; crazy-restart
  outliers dropped (committed cutoff `bg_repeats ≤ {s:7, l:15}`). Restart licks = bout onsets
  (6 Hz bursts collapsed, `BOUT_GAP=0.25 s`). **Phase = per-cycle ISI / `bg_drawn`** (time since the
  previous lick ÷ the drawn required interval), so **phase→1 IS the cue_off censoring boundary**:
  early (< 0.2) = spillover/impulsive, late (> 0.6) = anticipatory near-miss of cue_off. Condition on
  `previous_trial_reward` (spillover concentrates after reward).
- **1a — phase distribution:** density of restart-lick per-cycle phase, split by prev outcome.
  A late mode (phase→1), distinct from the near-0 spillover mode, is the anticipatory signature.
  → **Long:** clean phase→1 mode, bigger after omission (48% vs 24%, p=1.5e-5), all 17 mice multimodal.
  **Short:** spread (mode ~0.3, flat tail), no anticipation×outcome modulation.
- **1b — within-trial restart dynamics** (`test1b_restart_dynamics.py`): rank a trial's successive
  restart attempts; does mean phase home toward cue_off (location) and/or tighten (spread)?
  → **Short HOMES** (0.37→0.66; +ve slope 14/14 mice) — online correction toward cue_off; **Long does
  NOT** (4/17; flat/declining). Spread narrows in both (partly selection + phase-1 cap).
- **1c — censoring ↔ tw:** per mouse, regress `time_waited` on the count of late-phase restarts
  (covariates: early-phase count, `previous_trial_reward`, `bg_length`); all-non-miss and bad-only.
  B predicts negative. → **DROPPED: outlier-driven.** Long slope 14/17 neg (p=.013) uncapped →
  9/17 (median ~0, p=1) capped; Short positive throughout.
- **1d — aim reconstruction:** the **last late restart lick per trial** (final anticipatory approach,
  one per trial) + the decision lick, on a cue_off-relative axis (ISI−`bg_drawn` | `time_waited`) and
  a cue_on-absolute axis. A peak straddling cue_off is the censored population made visible.
  → Both groups peak at cue_off (Short +0.15 s, Long +0.85 s); 56% of Long vs 36% of Short bad trials
  make ≥1 late approach.
- **Verdict:** **B for Long** on the outlier-robust evidence (1a + 1d). **Short does NOT** support B on
  1a/1d (spread phase, no modulation, positive 1c), but **1b shows Short corrects toward cue_off within
  a trial** — so its undershoot is unlikely to be simple censoring/dilution; leans **A/C** with a
  within-trial-homing wrinkle. **This inverts the memo prior** (which expected Short = more cue_off-timers).
- **Reuses:** `cueoff_prediction.py`, `reward_spillover.py` / `consumption_spillover.py` (phase), raw events.

### Test 2 — Is the short mode anticipatory or reactive? · **B-anticipatory vs C-reactive** · rider on 1
- **Trials:** short-wait subset defined by **HMM state = reactive** (run both K), per mouse.
- **Readout:** regress short-mode latency on `bg_length` per mouse. **B/anticipatory:** latency
  tracks `bg_length` (aim scales to the background). **C/reactive:** flat (fixed RT regardless of BG).
- **Verdict:** strong positive slope (≈1 in the cue_on frame) → anticipatory; slope ≈0 → reactive.

### Test 3 — Where does the clean-timed target sit, per group? · **A vs B for the group difference** · needs K decided
- **Trials:** **timed-state** trials (HMM), `good_trial`, per mouse, **both outcomes** (do *not*
  restrict to reward-anchored). Report in the **cue_off frame** (`time_waited`) for comparison to
  optimum; also split by `previous_trial_reward`.
- **Readout:** per-mouse median/mean timed-state `time_waited`; group summary vs optimum
  (Short 3.86, Long 5.03). **Descriptive** — do not assume rate-optimization (that interpretation
  is exactly what's open; revisit after the result, per your call).
- **Run under both K:** under **K=3**, estimate the target from the **reward-timing state
  excluding the satiated state** (satiety removed). Prediction: if satiety is dragging K=2's timed
  state short, K=3's target lands closer to optimum.
- **Verdict:** Short timed target ≈ 3.86 → undershoot was **dilution (B)**; ≈ 2.1 (well short) →
  **genuinely short target (A)**, at least for Short. Long expected near 5.03 either way.

### Test 4 — Do the states carry strategy (distinct anchors / adherence)? · **B vs C at state level; answers 0.3** · do first
- **Trials:** all last-1/3, per mouse, labeled by HMM state (both K).
- **Readout:** per state, (i) best anchor = argmin CV, and (ii) **outcome→anchor adherence** =
  fraction of trials whose realized best-anchor matches the outcome rule (reward→`last_reward`,
  omission→`last_consumption`), against a **wait-matched within-state null** (guards the mechanical
  wait↔adherence correlation).
- **Prediction B:** reactive state → cue_off-organized (or its censored analog); reward-timing state
  → `last_reward`/`last_consumption`-organized. **Prediction C:** reactive state impulsive — cue_off
  worst even there, no coherent anchor.
- Doubles as the **0.3 test** (adherence-by-state) and the **K anchor-distinctness criterion** below.
- **Method note (what we actually ran):** the load-bearing readout is the **outcome→anchor flip**
  (reward→`last_reward`, omission→`last_consumption`) via the committed backbone method (per-session→
  per-mouse-median CV, split by `bg_perf`); reproduces `fig2_pD` with no state label. The
  "cue_off is worst anchor" claim is **de-emphasized** — cross-anchor CV is confounded by anchor mean
  (small-mean anchors get higher CV), and anchors differing by a low-variance offset (cue_off ≈
  last_consumption) aren't separable by CV. The confound-free evidence is **within-anchor SD-by-outcome**
  (`last_reward` SD 3.2→16.6 s from after-reward→after-omission = the reward is a clock only when recent)
  and the **alignment-distribution peakedness** (`fig2_pD` primary), not cross-anchor CV.
- **Result:** every GLM-HMM state is organized by a **self-generated** anchor that **flips with outcome**
  (never cue_off); reactive state is coherently anchored, not impulsive → **C refuted, B supported at the
  state level**. K=3's extra state is **not anchor-distinct** → **K=2 committed**.

### Test 5 — Is the self-timed interval a scalar (Weber) clock? · **licenses "internal clock"** · added after 1–4
Beyond A/B/C: once 1–4 establish an internally-anchored, outcome-updated policy, this asks *what kind*
of timing it is — a genuine **scalar** clock (SD ∝ mean, CV constant) vs a **Poisson** counter
(SD ∝ √mean, CV↓) vs a **fixed** reaction/threshold (SD constant). Three scripts.
- **Frame & conditions:** PRIMARY frame = **cue_off** (`time_waited`, the reset origin from Test 2 — we do
  *not* pick the min-CV anchor); cue_on & last_lick supplementary. Mean-varying **external** conditions
  (wait-quantile binning would be circular): **GLM-HMM K=2 state × prev-outcome × reward-context tertile**.
  **NO floor** (only `wait > 0` — a hard floor left-truncates and biases the SD/CV it measures, and
  deletes the reactive state). Per (mouse × cell, ≥50 trials): mean, SD, CV; per mouse fit
  SD = b·mean / c·√mean / a by AIC.
- **5 — pooled scalar test** (`test5_scalar_weber.py`): in the clean **timed** cells scalar is the best-fit
  for most mice and CV is **flat vs mean** (slopes ~0, n.s.) → genuine scale-invariance (Weber). BUT the
  raw Weber fraction/CV ≈ **1.0–1.3** — near the memoryless (exponential, CV=1) level, so scalar *form*
  alone can't tell a real clock from a memoryless threshold. (Pooling all states makes raw CV *decline*
  with mean = the across-state Weber-fraction change, not Poisson — use the timed cells.)
- **5b — tail-robust CV** (`test5b_scalar_robust.py`): the CV≈1 is inflated by a heavy right tail (lapses).
  Trim/MAD/log → **core CV ~0.5–0.9** (Short a touch tighter than Long), well below 1 → a **genuine but
  imprecise** clock, not memoryless. Robust SD ∝ median through the origin (scale-invariance holds), with
  a mild **super-scalar** drift (log-SD rises with the interval).
- **5c — precision by engagement state** (`test5c_scalar_by_state.py`): scalar form in every state;
  precision is **engagement-gated in an inverted-U** — tightest in the **engaged** state (Weber b ≈ 0.7),
  looser in **reactive** (impulsive, heavy-tailed, b ~1.7–2.2) and **satiated** (b ~1.1). Even the engaged
  peak never reaches the tight band (0.2–0.5).
- **Verdict:** a **scale-invariant (scalar-form), moderately-loose (core CV ~0.5–0.9), engagement-gated**
  internal clock — obeys Weber's law *within* a state, sharpest when engaged; the raw CV≈1 was the lapse
  tail, not memorylessness. License **"internal clock"** but **not a tight metronome**. Bears on **A**:
  Short's genuinely-short target rides a *loose* clock (weak Weber) — consistent with a 1-s background
  offering little structure to build a long precise interval.

---

## K = 2 vs K = 3 — decide by pre-declared criteria, not by the target you prefer

Run both. Choose K by, **in order** (declare before reading Test 3 targets):

1. **Stability** (reproducibility ARI): already favors **K=2** (0.72 vs 0.62).
2. **Anchor-distinctness** (Test 4): K=3 earns its keep **only if** the 3rd (satiated) state has a
   *distinct* anchor/behavior signature — not merely K=2's timed state with more misses. If satiated
   ≈ timed-minus-misses with the same anchor, it's a **satiety split, not a strategy split** → use
   K=2 for the strategy story and treat satiety as a within-timed sub-state.
3. **Held-out behavioral prediction:** does K=3 beat K=2 on held-out behavior beyond overfitting?

Report the Test-3 target under **both** K, but let 1–3 (not the nicer-looking target) pick K. This
keeps the K choice out of the confirmation loop and satisfies the pre-registration rule.

- **K=2 states:** aim-for-cue_off · aim-for-reward.
- **K=3 states:** aim-for-cue_off · aim-for-reward · satiated.

---

## How the results select the spine

- **T1 (late-restart censoring +) & T4 (reactive state cue_off-organized)** → a real cue_off-timing
  population exists → **B or C over A**.
- **T2** → anticipatory (tracks BG) = **B**; flat RT = **C**.
- **T3** → Short clean-timed ≈ optimum = group difference is **dilution (B)**; Short clean-timed
  short = **genuine short target (A)** for Short.

**Most likely converged spine** (if T1+T2+T4 line up): **two timing populations** — a cue_off-aim
population whose censored left tail *is* the bg restarts, and a reward-aim population reaching toward
the optimum — **mixed by engagement (state) and outcome (anchor)**, with Short carrying a larger
cue_off-aim proportion. The undershoot is then **censoring + mixing**, not a discounted target. If
T3 additionally shows Short's reward-aim target is itself short, append the one place **A** survives:
"and Short's reward-aim interval is genuinely short" (plausibly because a 1-s background offers too
little structure to build a long interval — consistent with Short's drifting anchor and weak Weber).

This spine unifies four results you already have — two programs (§4), engagement states (Task 6),
outcome-contingent anchor (§3), group-split undershoot (§5) — and makes 0.3 the linchpin: the
engagement states *are* the mixing variable, and Test 4 is the evidence.

---

## Sequencing

1. **T1 + T2** — cheap, raw events, establishes whether the censored cue_off-aim population exists.
2. **T4** — ties HMM states to anchors, decides K anchor-distinctness, answers 0.3.
3. **T3** — needs K settled; locates the clean-timed target and decides A vs B for the group gap.

Then the spine is determined and the memo's `§0.2/§2.3/H1` can be rewritten around the winner.
