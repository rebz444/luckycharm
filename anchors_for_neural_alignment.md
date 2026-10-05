# Timing anchors and alignment windows — handoff for neural analysis

**Sources:** `figure2_v4_spine.md` (rev. 2, 2026-07-12) and **`analysis/fig2_v4/NOTES.md`
(2026-07-13, newer — supersedes the spine where they conflict)**. Numbers here are copied from those
documents; nothing new was computed. Where the spine flags a claim as corrected (⚠️/🔧), the corrected
value is used; where NOTES.md overturns the spine, NOTES.md wins and the change is marked **[NOTES]**.

> ⚠️ **One framing decision is still open.** NOTES.md concludes **"Long anticipates cue_off; Short
> reacts to it"** and is *awaiting Rebekah's call* before the spine is rewritten. The window guidance
> below is written to be correct either way — it treats Short's short-latency mass as reactive rather
> than anticipatory, which is the conservative choice for epoching.

**Purpose:** state which event each timing program is anchored to, so neural epochs are cut on the axis
the mouse is actually timing on. Getting this wrong is not a matter of a slightly suboptimal window —
in Long, aligning the anticipation program to `cue_on` averages across up to 12 timer resets.

---

## 1. The headline: anchors are per *program*, not per group

There is **no single anchor per group.** The task supports two interleaved programs with **different
anchors**, and the groups differ in how much they run each one.

⚠️ **[NOTES] The groups differ more than "mixture."** As of `analysis/fig2_v4/NOTES.md`, **Long runs
Program 1 and Short largely does not** — Short's background licks stall mid-interval rather than
climbing to the boundary, and its commitment lick looks like a reaction to cue_off (+0.10 s) rather
than a timed interval past it. Read §3 before choosing a Short window.

| program | what it times | **anchor** | frame for analysis |
|---|---|---|---|
| **Program 1 — anticipation** | predicts when the background will end | **the mouse's own last lick** | last background lick → next lick; or phase = ISI / `bg_drawn` |
| **Program 2 — the committed wait** | a further interval before committing | **`cue_off`** | `time_waited`, measured from `cue_off` |

Program 1's anchor is **enforced by the task**: every background lick restarts the timer, re-running the
*same* `bg_drawn` from that lick. So `scheduled_cue_off = last_bg_lick + bg_drawn`, which reconstructs the
real cue_off to within **0.3 ms**. This is an exact axis, not an estimated one.

The GLM-HMM weights show the same split directly, per latent state (Gaussian log-wait, uncapped fit —
the labels Figure 2 uses):

| | **cue-aiming (s0)** | engaged (s1) | satiated (s2) |
|---|---|---|---|
| `bg_length` weight | **−0.24 / −0.11** (most negative) | −0.07 / −0.05 | −0.05 / −0.03 |
| `log_prev_wait` weight | **−0.09** (no carryover) | +0.12 | **+0.25** (strong) |
| reward-history norm | **0.26** (highest) | 0.16 (lowest) | 0.21 |
| mean wait (Short / Long) | 0.48 / 0.62 s | 1.71 / 1.99 s | 3.95 / 6.53 s |
| background licks | **1.77 / 4.90** (most) | 1.94 / 4.31 | 1.23 / 2.64 |

(Short / Long where two numbers are given. Friedman across states: `log_prev_wait` **p = 2.5e-11**;
reward history **p = 2.9e-4**; Long `bg_length` **p = 4.7e-3**.)

**State 0 is anchored externally** — its wait tracks the background and carries nothing over from the
previous trial. **States 1–2 are running an internal interval** — strongly autocorrelated, weakly
background-dependent.

---

## 2. What was RETRACTED — do not use

The old anchor battery is **demoted; decision made** (`figure2_v4_spine.md` §"The anchor battery").
The retracted claim was: of 7 candidate anchors, CV-argmin selects a *self-generated* anchor whose
identity **flips with outcome** — reward → `last_reward` (31/31 mice), omission → `last_consumption`
(30/31) — and **never `cue_off`** (its worst clock, CV 0.73–1.29).

**Do not carry any of this into neural alignment.** Two independent problems:

1. **The post-reward result is arithmetic.** Consumption is a hard-coded **3.000 s** (SD 12 ms) and the
   ITI is ~35 µs; reward is delivered at the decision lick. Therefore
   **`cue_on(n) = decision_lick(n−1) + 3.000 s`, always**, and on the 37% of trials following a reward
   **`last_reward` = `cue_on` − 3.000 s exactly (measured r = 0.99999)**. They are the same event shifted
   by a constant — identical SD, mean 3 s larger — and since CV = SD/mean, CV *must* pick `last_reward`.
   The 31/31 would come out 31/31 on shuffled data.
2. **`cue_off`'s high CV was a pooling artifact.** The interval timed from cue_off is genuinely variable
   *because* it is reward-modulated (±1.4 s, §3.2) and state-dependent (0.48 → 3.95 s in Short alone). A
   single pooled CV averages across the very things that modulate it. Within a **state × outcome cell**
   the core CV is **0.5–0.9** — cue_off is a perfectly good clock once you stop pooling.

Affected and superseded: `fig2_pD_anchorID`, `fig2_pD_cv_backbone`, `fig2_pE_switch`, and §1/§3/§7 of
`behavior_summary.md`.

---

## 3. Group differences that change the window

**[NOTES] The headline is a dissociation, not a shared program:
"Long anticipates cue_off; Short does not."** It is unanimous and appears in three independent
measures (phase density, homing, aim distribution).

| | **Short** (bg drawn 0.8–1.2 s) | **Long** (bg drawn 4.0–6.0 s) |
|---|---|---|
| n mice | 14 | 17 |
| **anticipates cue_off?** | **[NOTES] no** — restarts stall mid-background | **yes** — restarts climb to the boundary |
| density **rises** toward cue_off? | **[NOTES] 1/14 mice** (13/14 declining, p = 2.4e-4) | **17/17 mice** (p = 1.5e-5); between p = 2.6e-6 |
| restart-lick peak vs cue_off | **[NOTES] −0.60 s** (phase 0.40) | **[NOTES] −0.10 s** (phase 0.94) |
| decision-lick peak vs cue_off | **[NOTES] +0.10 s** — a reaction latency | **+0.80 s** — a genuine timed interval |
| within-trial homing on cue_off | **homes**: phase 0.37 → 0.66, 14/14 mice, p = 1.2e-4 | **flat** on matched ranks 1–6: p = 0.82 |
| late-phase outcome modulation | **[NOTES] none**: 26.7% → 28.8% | ⚠️ **RETRACTED** — 22.3% → 48.4% is ~80% consummatory spillover; residual ≈ +4 to +12% depending on the cut (`analysis/fig2_v4/control_late_fraction_spillover.py`) |
| Program-1 interval (own lick → next) | **[NOTES] 0.48 → 0.77 s** | **[NOTES] 0.73 → 1.48 → 1.09 s** (bout-gap-dependent) |
| Program-2 timed mode | **2.1 s** (below the 3.86 s optimum) | **5.13 s** (reaches the 5.03 s optimum) |
| deliberate mean wait (≥0.5 s) | 2.50 s | 4.01 s |
| late fraction (phase > 0.6) | 28.3% | 37.4% (between p = 0.0074) |

**Three spine claims that did NOT survive** — do not use them to justify a window:

- **"Median first lick lands at the background duration (1.02 / 5.23 s)"** — ❌ tautology. `good_trial`
  is *defined* as "no background licks," so the good/bad split cuts the first-lick distribution exactly
  at cue_off; with ~50% good trials the pooled median **must** land at the background. Neither
  sub-population is near it (Short 2.31 s good / 0.29 s bad; Long 7.05 / 1.45).
- **"Both groups' aim peaks at cue_off (Short ≈ 0.00 s, Long +0.85 s)"** — ❌ window-confounded. The
  `phase > 0.6` filter defines a (−0.4, 0) s search window for Short but (−2.0, 0) s for Long, and
  pooling restart licks with decision licks let Short's reactive mass dominate. Use the rise/slope test
  instead. (`phase > 0.6` is still valid for **counting** late approaches — just not for locating peaks.)
- **"The mouse re-times an interval ≈ bg from each lick"** — ⚠️ half survives. The interval does **not
  shrink** across attempts, so the elapsed-time-integration account is refuted. But the intervals are
  nowhere near the background, especially in Long (~1–1.5 s against a 5 s background), and the spine's
  larger numbers came from a **BOUT_GAP of 0.5 s** rather than 0.25 s. The claim is bout-gap-dependent;
  don't lean on it. (The *last* restart in Long does hold ~4.7 s.)

Also relevant: a **reactive component at 0.3–0.6 s carries ~21% of trials in both groups**.

---

## 4. Alignment windows

### 4.1 Program 1 (anticipation) — align to each background lick

**[NOTES] Expect this program in Long, not in Short.** Long's restart density climbs to the boundary
(17/17 mice); Short's declines (13/14). A ramp-to-cue_off signature is predicted in Long; in Short the
prediction is a *reaction* to cue_off, i.e. a post-cue_off response at ~0.1 s latency, not a ramp.

- **Anchor: background lick-bout onset.** Collapse licks into bouts with a **0.25 s gap** so 6 Hz bursts
  become one event (matches `test1b_restart_dynamics.py`). **Report the gap you use** — the inter-bout
  interval result changes materially between 0.25 s and 0.5 s.
- **Window:** bout onset → next bout onset (or → cue_off, whichever first). Practically
  **0 to ~1.4 s (Short)**, **0 to ~6.5 s (Long)** to cover the drawn range plus overshoot.
- **Do NOT align to `cue_on`.** The timer resets at every background lick; Long mice restart up to 12
  times per trial, so cue_on-aligned averaging smears a ramp across all resets.
- **Use reconstructed `scheduled_cue_off = last_bg_lick + bg_drawn`**, never `cue_on + group mean bg`.
  `bg_drawn` is drawn fresh each trial from Uniform(±20% of group mean) and is **uncued**, so the mouse
  targets the *expected* cue_off — part of any per-trial aim error is the draw, not the mouse. The
  reconstruction is exact to 0.3 ms, so a ramp-to-threshold signature should be sharp on this axis and
  blurred on any other. That contrast is itself a usable test.
- **A normalized axis is available and is the one behavior uses:** per-cycle
  **phase = (time since previous lick) / `bg_drawn`**, where **phase → 1 *is* cue_off by construction**.
  This makes Short and Long directly comparable despite the 5× interval difference. Note the censoring:
  a lick surviving a full `bg_drawn` *becomes* cue_off and is never recorded as a restart.

### 4.2 Program 2 (the committed wait) — align to cue_off

- **Anchor: `cue_off`.** `time_waited` is measured from it; it is Program 2's starting gun.
- **Window:** roughly **cue_off −0.5 s to +4 s (Short)** and **−0.5 s to +8 s (Long)** — covers the timed
  mode (2.1 / 5.13 s) plus tail. Misses cap at 60 s; handle or exclude explicitly.
- **[NOTES] In Short, a large part of this mass is reactive, not timed.** Short's decision-lick peak is
  at **+0.10 s** past cue_off — a reaction-time latency. Separate the reactive mode (0.3–0.6 s, ~21% of
  trials in both groups) before interpreting anything as a timed interval, or restrict to the slow mode.
- **The clock is scalar (Weber), so do not average in absolute seconds across conditions.** SD ∝ mean
  wins by AIC for most mice and CV is flat vs mean (slopes ~0, n.s.) — genuine scale invariance. Any
  ramp's slope should scale with the conditional mean. Normalize by the conditional mean, or compare
  slopes rather than absolute time courses.
- **Expected precision:** raw CV ≈ 1.0–1.3, but that is inflated by a heavy right tail (lapses);
  trimmed / MAD / log estimators put the **core CV at 0.5–0.9**. A genuine but imprecise clock — the
  language the spine permits is "internal clock," not "tight metronome."

### 4.3 Conditioning — required, not optional

Pooling is exactly the mistake that made cue_off look like a bad anchor (§2). At minimum split by
**previous-trial outcome**; ideally also by **GLM-HMM state**.

- **Previous outcome moves the interval a lot**, and causally: AR-controlled omission coefficient on
  clean pairs is **+740 ms (Short, 11/14 mice, p = 0.002)** and **+1426 ms (Long, 14/17, p = 0.008)**.
  In the anchor frame (interval from the mouse's own last lick) it is larger still: **+1954 ms Short**
  (14/14, p = 1.2e-4) / **+3010 ms Long** (15/17, p = 7.6e-5).
- **Precision is state-gated in an inverted U**: Weber fraction b ≈ **0.7 engaged**, **1.7–2.2 reactive**,
  **1.1 satiated**. Mixing states mixes clock qualities.
- **Consummatory carry-over contaminates the early background.** After a *reward*, the first background
  lick lands at phase **0.045** vs **0.365** after an omission (p < 1e-5), and **32–49%** of post-reward
  background licks are literally the *same continuous lick bout* as the previous trial's consumption
  (the fixed 3 s consumption window truncates the bout). Any early-background neural signal on
  post-reward trials is confounded with ongoing consumption.

### 4.4 The clean Program-2 trial set

To isolate Program 2 with no Program-1 contamination, use the **"clean good→good pairs"** filter:
(i) immediately consecutive by `session_trial_num`, (ii) same session *and* block, (iii) neither trial a
miss, (iv) **zero background licks on either trial**. Yield **66k of 203k pairs (32.5%)**. This is
precisely the set on which the restart mechanic never fired.

Conversely, **restart trials are where Program 1 is visible** — do not discard them, epoch them
differently.

---

## 5. Traps specific to neural data

1. **`cue_on` and the previous decision lick are the same event shifted by 3.000 s.** Because
   consumption is hard-coded 3.000 s (SD 12 ms) and the ITI is ~35 µs, anything at −3 s relative to
   `cue_on` **is** the previous trial's commitment lick, and `cue_on +0` sits at the end of a 3 s
   consumption epoch. These are **not separable by alignment** in this dataset. Any "cue_on response"
   claim needs an argument that it is not previous-trial consumption offset.
2. **Reward delivery has duration.** A 5 µl reward takes **~1.2 s of pump time**, so reward-aligned
   windows shorter than that are inside the delivery, not after it.
3. **`anchors.filter_trials()` (`analysis/fig2/anchors.py:105-129`) is the wrong filter for epoching.**
   It drops trials whose `time_waited_since_last_lick` / `..._bout` is below
   **`MIN_TIME_SINCE_LICK = 0.5 s`** — which deletes exactly the fast aims sitting right at cue_off, the
   mass Program 1 is about. It also drops `bg_length` above the group 97th percentile and
   `bg_repeats` above **7 (Short) / 15 (Long)** — i.e. the highest-restart trials, again where Program 1
   lives. Do not inherit it.
4. **Blocks are ~1.7 h recording gaps.** The GLM-HMM sequence unit is one block
   (`mouse × dir × block_num`) for that reason. Do not let any state, baseline, or drift term cross a
   block boundary.
5. **Sessions, not trials, are the held-out unit.** All behavioral CV uses `GroupKFold` on `dir` (whole
   sessions held out) because the trial sequence is serially autocorrelated. Any decoding on these data
   should do the same — a random row-wise split makes `previous_trial_time_waited` on trial n+1 the
   held-out target of trial n, verbatim.
6. **The unit of evidence is the mouse.** Per-mouse statistic → test across mice; never pool trials for
   a statistic.

---

## 6. Caveats to carry forward

- **Floor effect on state 0.** Its mean wait is 0.48 / 0.62 s, close to a floor, so the near-zero
  `log_prev_wait` weight may be partly range restriction rather than a genuine absence of carryover.
  If a neural claim rests on "the cue-aiming state is externally anchored," lean on the **`bg_length`**
  weight instead — and on **Long** (p = 4.7e-3), since Short's is only marginal (p = 0.07).
- **The mice cannot know the trial-specific `bg_drawn`** (±20%, uncued). They target the *expected*
  cue_off, so per-trial aim error contains an irreducible task component.
- **[NOTES] The two programs interleave FAST; only satiety is a slow regime.** P(stay) is
  **0.45 for cue-aiming (dwell 1.8 trials, chance 1.5)**, 0.86 engaged (7.4), **0.98 satiated (52)**.
  The spine's "slow sticky regimes, dwell ~21 trials" averaged over states and got the wrong picture.
  **Program 1 / Program 2 alternation is genuinely trial-by-trial**, so per-trial state labels are the
  right granularity for conditioning neural analyses — but cue-aiming is barely above chance, so its
  labels are the noisiest. Satiety, by contrast, forms long blocks and can be treated as a slow regime.
- **Use the K = 3 labels.** Held-out CV log-lik: K=3 **−1.225**, positive in **30/31 mice**, vs K=2
  −1.261. **[NOTES]** Reproducibility (ARI) does *not* settle it — the pooled ARI flips between fits —
  but the group split is identical in both: **Short prefers K=2, Long prefers K=3**, because Short's
  three states are packed into 0.48/1.71/3.95 s and overlap. Expect Short's state labels to be less
  reliable than Long's.
- **[NOTES] `bg_length` in the GLM is the REALIZED background, including restarts — it is endogenous.**
  It is long *because the mouse licked*. Its negative weight has a mundane reading (restart-heavy trials
  have short waits) and is **not** clean evidence for the re-timing mechanic, which concerns the
  *exogenous* `bg_drawn` — a variable that is not in the GLM at all. Use `bg_drawn` for neural work.

---

## 7. One-line summary for the pipeline

> Cut Program-1 epochs on **background lick-bout onset** (or on phase relative to
> `scheduled_cue_off = last_bg_lick + bg_drawn`); cut Program-2 epochs on **`cue_off`**; split every
> analysis by **previous outcome** and by **GLM-HMM state (K=3)**; never align anticipation to `cue_on`;
> and remember that `cue_on` is the previous decision lick plus exactly 3.000 s.
>
> **Expect the anticipation signature in LONG only.** Short's restart density declines toward cue_off
> (13/14 mice) and its decision lick sits +0.10 s past it — a reaction, not a timed approach.
