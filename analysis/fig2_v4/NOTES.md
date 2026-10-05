# fig2_v4 — figure notes

The figures carry **data + axis labels only**. Every interpretation lives here, so that when a
conclusion changes we edit this file, not a PNG. Status tags: CONFIRMED / PROVISIONAL / NEGATIVE.

Figures: `behavior_data/analysis/figures/fig2_v4/`
Scripts: `analysis/fig2_v4/`  (`plot_glmhmm_k3.py`, `plot_glmhmm_extra.py`, `plot_arg2_D_aim.py`)
All built from **already-saved fits** — nothing is refit.

---

## GLM-HMM (Argument 4)

### `glmhmm_A_model_selection.png` — how many states? — CONFIRMED
**A/B:** held-out log-likelihood, whole sessions held out. null −1.42 → 1-state GLM −1.31 → K=2
−1.26 → K=3 −1.23. The per-mouse Δ(K=3 − K=2) is **positive in 30/31 mice**.
**C/D:** reproducibility (ARI across random inits), in both fits.
**Key point:** the *pooled* ARI **flips between fits** (capped 0.72→0.62 favours K=2; uncapped
0.61→0.67 favours K=3), so it is not shown. The **group split is identical in both fits**:
**Short → K=2, Long → K=3.** Short's three states are packed into 0.48/1.71/3.95 s and overlap, so
its third-state boundary wobbles across initialisations; Long's spread over 0.62/1.99/6.53 s.
**Say:** "Prediction picks K=3 (30/31 mice). Reproducibility splits by group — Short prefers 2, Long
prefers 3 — in both fits."
⚠️ `glm-hmm_summary.md` §8 contains a "correction" claiming the 0.72 was misattributed. It was not —
there are two different 0.72s (capped K=2 pooled, and uncapped K=3-Long). That section should be reverted.

### `glmhmm_B_state_profiles.png` — what the states are — CONFIRMED
Six behavioural metrics × 3 states. The names are **hypotheses here, earned in C**.
State 0 (cue-aiming): shortest wait (0.48 / 0.62 s), lowest reward, **most background licks**.
State 1 (engaged): mid.  State 2 (satiated): latest in session, **~25× next-miss rate**.
⚠️ Don't lean on `reward_rate` — it rises with wait partly by construction (p(t) increasing). The
identity evidence is the **background licks** and the **session position**.

### `glmhmm_C_state_weights.png` — what the states COMPUTE — CONFIRMED (headline)
Four **signed** GLM weights. Sign = direction; distance from zero = strength.
- `log_prev_wait`: cue-aiming **−0.09** (no carry-over) → engaged +0.12 → satiated **+0.25**.
  **Friedman p = 2.5e-11; 30/31 mice.** THE strongest state difference in the whole model.
- `bg_length`: cue-aiming most negative (−0.17 vs ≈−0.05). p = 6.4e-4.
- `prev_rew1`: negative everywhere (reward → shorter next wait). **Cue-aiming most sensitive**
  (−0.23, ~2× the others). p = 1.2e-3.
- `roll_rr`: positive; satiated most sensitive (+0.11). p = 1.9e-5.

**Message:** the cue-aiming state's wait tracks the **background** and carries **nothing** over from
the previous trial — it is not running an internal interval. The timed states are strongly
autocorrelated. **This is Program 1 vs Program 2, read off the model's own parameters.**

⚠️ **Three caveats to state, not bury:**
1. **`bg_length` is the REALIZED background (includes restarts) — it is endogenous.** It is long
   *because the mouse licked*. So its negative weight has a mundane reading (restart-heavy trials
   have short waits) and does **not** cleanly confirm the re-timing mechanic, which is about the
   *exogenous* `bg_drawn` — a variable that is not in this GLM at all.
2. **`roll_rr` is a 5-trial rolling mean, within block, strictly past** (`ROLL_RR = 5`). It is
   **not** a session-level or accumulated satiety signal. It also **contains `prev_rew1`**
   (measured r = 0.52), so with both in the GLM the coefficients partial against each other —
   the opposite signs may be a suppression artifact. **Do not claim "different timescales."**
   The genuine session-position signal is `trial_idx` (p = 6.0e-6, see fig D).
3. **Floor effect:** cue-aiming waits sit near ~0.5 s, so its near-zero AR weight could be partly
   range restriction rather than a true absence of carry-over.

`hist_norm` (the falsifier's quantity) is deliberately **not** a panel: it is a magnitude, so it
plots upside-down relative to the signed weights, and it bundles two opposing reward signals.
Reported in text only: cue-aiming 0.258 / engaged 0.157 / satiated 0.208, Friedman p = 2.9e-4.

**The falsifier.** Report it as declared: it **trips** (across-state range 0.16 < the 0.2 threshold,
25/31 mice). Then say why the statistic was poorly chosen — an arbitrary threshold, and a
max-minus-min range is positively biased by noise. Then show the properly-tested result: the states
*do* differ in reward weighting (p = 2.9e-4) and differ **far more** on the AR and background weights
the falsifier never examined. **The falsifier was looking at the wrong weight.** Do not move the threshold.

### `glmhmm_D_all_weights.png` — all 12 inputs — CONFIRMED
Ranked by Friedman p. Top separators: `log_prev_wait` (2.5e-11), **`log1p_num_bg_licks` (1.8e-7)**,
`trial_idx` (6.0e-6), `roll_rr` (1.9e-5), `prev_rew2` (2.6e-5). Bottom: `prev_rew3` (n.s.).
Background licks being the #2 separator is a free extra panel supporting the cue-aiming story.

### `glmhmm_E1/E2/E3_example_session.png` (+ `_linear`) — the raster — CONFIRMED
Three figures, each one Short + one Long mouse (top-ARI). Shading = decoded state; ticks = rewards.
**Message:** cue-aiming and engaged **interleave trial-by-trial**; satiety forms **long sticky blocks**.
**E2 is the clearest.** E1 (RZ047) is the honest counterexample — its satiety blocks recur rather
than arriving once. Say: "most mice show a single late satiety block; a minority cycle in and out."
Log axis is the primary: the emission is z-scored **log**-wait, and the states are separated
**multiplicatively** (0.48/1.71/3.95 s), so a linear axis crushes cue-aiming and engaged into one
line. `_linear` versions exist on request, capped at p98 with off-scale counts annotated.

### `glmhmm_F_wait_decomp.png` — the modes are the states — CONFIRMED (descriptive)
State-conditional wait distributions, scaled by occupancy. They carve the total — **but they overlap
heavily.** That is the same fact as the moderate ARI, seen a different way. Show it; don't hide it.

### `glmhmm_G_transitions.png` — transition structure — CONFIRMED
P(stay): cue-aiming **0.45** (dwell 1.8 trials; chance 1.5), engaged 0.86 (7.4), satiated **0.98** (52).
**The two programs interleave fast; satiety is a slow regime.** Do NOT say "sticky regimes" of all
three — cue-aiming is barely above chance.
Satiety is entered mostly *from* cue-aiming (0.05 vs 0.01 from engaged) and **only ever exited back
through cue-aiming** — P(satiated → engaged) = **0.00**.
⚠️ The "hub" reading is an observation, not a conclusion: cue-aiming is the short-wait state, so a
satiated mouse that licks fast once gets labelled cue-aiming almost by construction.

---

## Argument 2 — anticipation

> **Headline after building every panel: LONG anticipates cue_off. SHORT does not.**
> The dissociation is unanimous and appears in three independent measures (B, C, D). Argument 2 as
> written ("mice anticipate cue_off") is true of Long and false of Short, and two of its five
> supports (2.1, 2.5) do not survive at all.

### `arg2_A_first_lick.png` — 2.1 — ❌ **NEGATIVE. This is a tautology; cut it.**
The claim was: "the median first lick lands at the background duration (1.02 / 5.23 s), a 5×
between-subjects manipulation with a response slope of ~1."

**It is arithmetic.** `good_trial` is *defined* as "no background licks" = no lick before cue_off.
So on a good trial the first lick is necessarily **after** the background; on a bad trial,
necessarily **before** it. The good/bad split cuts the first-lick distribution exactly at cue_off.

| | frac good | median, GOOD | median, BAD | **pooled median** | background |
|---|---|---|---|---|---|
| Short | 52% | 2.31 s | 0.29 s | **1.11 s** | 1.0 s |
| Long | 55% | 7.05 s | 1.45 s | **5.38 s** | 5.0 s |

With ~50% good trials the pooled median **must** land at the background — it is the crossing point
between two halves that straddle it by construction. **Neither sub-population is anywhere near the
background.** "Median first lick ≈ bg" is a restatement of "the restart rate is ≈50%". It carries
no information about anticipation. Keep the panel only as a *control* showing the artifact, or cut it.

### `arg2_B_phase.png` — 2.2 — ✅ **CONFIRMED. This is the money panel for Argument 2.**
Per-cycle phase = ISI / bg_drawn; **phase 1 IS cue_off**, so the axis is scale-free and the only
one on which Short and Long are comparable.

**Long:** spillover spike below phase 0.2, a dip, then a clean **rise toward cue_off** — and the
after-omission curve sits **visibly above** the after-rewarded curve across the whole late region.
**Short:** spillover spike, a broad bump at phase ≈0.3, then a slow **decline** toward cue_off. The
two outcome curves nearly overlap.

**Outcome modulation (late fraction, phase > 0.6, per-mouse median):**

> ⚠️ **RETRACTED (2026-09-02) — the 22.3% → 48.4% outcome modulation is ~80%
> consummatory spillover.** §2.6's carry-over sits in the *denominator*: in Long,
> **75.5%** of post-reward first background licks land at phase < 0.2 vs 10.2%
> after omission, and the whole modulation lives at **rank 1** (ranks 2–8 carry
> none of it, in both groups). Cutting spillover harder on rank-1 onsets makes it
> decay monotonically — Δ = +55.5% (none) → +24.8% (≥0.5 s after cue_on) →
> +12.1% (≥1.0 s) → **+3.9%** (≥2.0 s, still 14/17 mice, p=0.011) — and it does
> **not** survive rank-matching (ranks 1–6 averaged: Long +0.7%, p=0.75).
> A residual is real and still group-specific (between-group p=1.5e-4 at the
> 0.5 s cut), but at roughly a fifth of the published size. **Do not quote
> 22.3% → 48.4%.** Script: `analysis/fig2_v4/control_late_fraction_spillover.py`.
> **The non-circular slope test is untouched** — it was already computed on
> non-spillover restarts, so "Long anticipates cue_off, Short does not"
> (15/17 vs 0/14) stands.



| | after reward | after omission |
|---|---|---|
| **Long** | **22.3%** | **48.4%** |
| Short | 26.7% | 28.8% (no modulation) |

This **replicates Test 1a exactly** (Long 24% → 48%).

**The non-circular test — does the density RISE toward cue_off?** (per-mouse slope, non-spillover
restarts, so it cannot be an artifact of the LATE filter):
**Long 15/17 mice rising (p = 2.1e-4). Short 0/14 (all declining, p = 1.2e-4). Between groups
p = 4.5e-6.** Complete separation.

### `arg2_C_homing.png` — 2.3 — ✅ **CONFIRMED.**
v3's `test1b_restart_dynamics.png` layout (location + spread, native rank windows), **with the
statistics added** — v3 computed the per-mouse slopes, printed a raw count, and discarded them; there
was no test anywhere in the script.

**Short homes: phase 0.37 → 0.66 across attempts. Long does not.** Per-mouse slope of phase on rank:

| | Short | Long | between |
|---|---|---|---|
| **native windows** (Short 1–6, Long 1–12) | **14/14 +ve, p = 1.2e-4** | 4/17 +ve, p = 0.013 (*declining*) | **p = 2.6e-6** |
| **matched window** (both 1–6) | **14/14 +ve, p = 1.2e-4** | 10/17 +ve, **p = 0.82** (*flat*) | **p = 9.6e-6** |

Both windows are shown, because the choice matters: on its **native** window Long looks like it
*declines*, but that is partly the rank 7–12 tail. On the **matched** window Long is simply **flat**.

**Say: "Short homes (p ≈ 1e-4); Long is flat (p = 0.82); the groups differ (p ≈ 1e-5)."** That is
immune to a "you compared different rank ranges" objection. Do **not** say "Long declines."

⚠️ **Neither group's mean phase reaches cue_off** within these attempts (Short tops out at ~0.66).
Long's *final* approach does reach it (panel D, phase 0.94) but that lick is often at rank > 6 — the
mean over all attempts is dragged down by short burst-restarts. Different statistics, different
pictures; both are true.

The **spread** panels (SD of phase by rank) reproduce v3: it narrows in both groups. That is partly
selection plus the phase-1 cap, so don't lean on it.

### `arg2_E_retiming.png` — 2.5 — ⚠️ **HALF SURVIVES.**
Median inter-bout interval by restart rank (BOUT_GAP = 0.25 s).

**What holds:** the interval does **not shrink** across successive attempts (Short 0.48 → 0.77 s;
Long 0.73 → 1.48 → 1.09 s). An animal *integrating elapsed trial time* would tolerate less and less
as the trial dragged on, so the integration account is refuted. Fine.

**What does NOT hold:** the intervals are **nowhere near the background duration**, especially in
Long — **~1–1.5 s against a 5 s background**. So the mouse is **not** "re-timing an interval ≈ bg
from each lick." The v3 numbers (Short ~1.0, Long ~2.6→3.3 s) came from `cueoff_prediction.py`, which
uses **BOUT_GAP = 0.5 s** (vs 0.25 s here) — a bigger gap merges more licks into one bout and inflates
the interval. The claim is bout-gap-dependent, which is itself a reason not to lean on it.
(The median is also dominated by short burst-restarts; the *last* restart in Long does hold ~4.7 s —
which is what panel D shows. Different statistics, different answers.)

### `arg2_D_aim_distribution.png` — 2.4 — ⚠️ **the peak is window-confounded; use B's slope test instead**
Three populations on one cue_off-relative axis (NOT pooled — under Reading B the restarts and the
decision lick are different programs and must not be summed):

| | spillover peak | restart licks | decision lick |
|---|---|---|---|
| **Long** | −4.5 s | **−0.10 s** (phase **0.94**) | **+0.80 s** |
| **Short** | −0.9 s | **−0.60 s** (phase **0.40**) | **+0.10 s** |

**Long anticipates cue_off** — its restarts climb toward the boundary and peak on it, then its
decision lick times a genuine interval past it. Textbook Reading B.
**Short does not** — its restarts stall mid-background, and its decision lick at +0.10 s is a
reaction-time latency, not a timed interval. **Short reacts; Long anticipates.**

**The non-circular test** (the shape, not the peak). Among non-spillover restarts (phase 0.2–1.0),
does the density **rise** toward cue_off? **Long 17/17 mice** (p = 1.5e-5). **Short 1/14**
(13/14 *declining*, p = 2.4e-4). **Between groups p = 2.6e-6.** Unanimous dissociation.

**Why v3's Test 1d said "both groups peak at cue_off" and was wrong.** Two choices pushed the same way:
1. The `phase > 0.6` filter **defines the window the peak must live in** — (−0.4 s, 0) for Short but
   (−2.0 s, 0) for Long. A five-fold different window. "The aim peaks near cue_off" is then close to
   guaranteed, and the two groups' peaks are not comparable.
2. **Pooling** restart licks with decision licks let Short's *reactive* decision mass (peaking at
   +0.1 s) dominate the combined histogram. Pooling is also a Reading-**A** move.

**The `phase > 0.6` filter is still right for COUNTING** — the late fraction is a valid, non-circular
statistic (Short 28.3% vs Long 37.4%, p = 0.0074), and it is what Test 1a's outcome modulation uses
(Long 48% after omission vs 24% after reward, p = 1.5e-5). Keep it for that; don't locate peaks with it.

**This resolves a contradiction already in the spine.** Test **1a** said exactly this (Long clean
phase→1 mode; Short spread, mode ~0.3). Test **1d** contradicted it. **1a was right.** It also makes
**1b** fit: Short homes 0.37 → 0.66 across restarts but never reaches 1 — consistent with an aggregate
peak at phase 0.40. Long doesn't home because it is already at 0.94.

**→ Argument 2's headline needs rewriting: "Long anticipates cue_off; Short reacts to it."**
Plausible mechanism: a 1 s background sits at the floor of the mouse's own lick dynamics (6 Hz bouts,
a 3 s consumption window spilling over), so Short cannot build the interval. This also predicts
Short's genuinely-short target (§5) and its looser clock (Test 5).
**AWAITING REBEKAH'S CALL on the framing before the spine is edited.**
