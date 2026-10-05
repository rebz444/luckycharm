# Figure 2 v4 — the argument spine (Reading B: two programs)

**Status: DRAFT for agreement.** No new analyses — this reorganizes results we already have.
Figures come after we sign off on the beats.

**rev. 2** (2026-07-12) — corrections folded in after auditing the source: K=3 (not K=2), the
generative-model claims softened, Test 1d's peak corrected, Test 1b's statistics computed, the
anchor battery demoted, and two real bugs found in the RF pipeline. Every changed claim is flagged
⚠️ or 🔧.

Supersedes the *framing* of `figure2_v3.md`. The tests in v3 are still valid and cited — what
changes is what they are evidence *for*.

---

## The spine in one paragraph

Mice do not solve this as a reward-maximization problem — both groups settle below their reward-rate
optimum, and a rate-optimal agent is decisively rejected by model comparison. Instead they run **two
interleaved programs**. **Program 1 (anticipation):** they predict when the background will end and
lick there, repeatedly, re-timing an interval from each of their own licks. Because any lick before
cue_off restarts the background, this program is largely *invisible* in the wait distribution — it
shows up as background restarts. **Program 2 (timing):** once the background has actually ended, they
time a further interval from cue_off before committing, and that interval is causally tuned by the
previous trial's reward outcome. The two programs are not mixed at random — a GLM-HMM recovers
distinct trial modes that correspond to them, plus a satiety/disengagement mode. The mean wait we
observe is a mixture of both programs, which is why it undershoots the optimum.

**Why the undershoot happens** (the Fig-1 hinge): the wait distribution is a mixture of a short
anticipation-overshoot mode and a longer timed mode. For **Long**, the timed mode actually *reaches*
the optimum (5.13 s vs 5.03 s) and the mean only undershoots because the anticipation mode drags it
down — a genuine mixture artifact. For **Short**, no mode reaches the optimum (slow mode 2.1 s vs
opt 3.86 s), so Short's undershoot is real and needs its own account (see §5).

---

## Argument 1 — Mice do not follow a reward-maximization strategy

### 1.1 Both groups settle below the reward-rate optimum

Reward probability is `p(t) = 0.9·(1 − e^(−t/3))` — **identical for both groups**. Reward rate is
`rate(t) = p(t)·R / (t_bg + t + t_c)` with R = 5, t_c = 3 s, t_bg = 1 s (Short) / 5 s (Long).
Numerical argmax on a 200,001-point grid gives **Short 3.859 s, Long 5.027 s**.

Empirically, on each mouse's **last 1/3 of sessions** (the trained-behavior proxy — there is no
expert criterion in this project), per-mouse means then averaged, misses at the 60 s cap:

| | empirical | optimum | undershoot |
|---|---|---|---|
| Short (n=14) | **2.13 ± 0.20 s** | 3.86 s | **−1.72 s** |
| Long (n=17) | **4.44 ± 0.44 s** | 5.03 s | **−0.58 s** |

The unit of evidence is the mouse throughout; we never pool trials for a statistic.

*Why this alone isn't enough:* a descriptive gap between an empirical mean and a computed optimum is
weak — a reviewer says the mice are noisy, or that the optimum is fragile to the assumed R and t_c.
1.2 and 1.3 are what carry the argument.

### 1.2 A rate-optimal agent is rejected by model comparison — `M_optimal`

**What the generative model is** (`analysis/fig2/generative_model.py`): a per-mouse behavioral
simulator, fit by ABC on training sessions and evaluated on held-out sessions (every 3rd session).

The core of **`M_full`** is the **re-timing mechanic**. On each trial the mouse draws a target
interval from a lognormal, `g ~ μ·exp(N(0, w²))` (median μ, log-SD w). Then:

```
repeat:
    g ~ μ · exp(N(0, w²))
    if g > bg:  break            # the lick lands after cue_off -> THIS is the wait
    else:       restart          # the lick lands inside the background -> background restarts
time_waited = g* − bg            # g* = the first draw exceeding bg
restarts    = number of failed draws
```

Free parameters: **μ** (base interval), **w** (log-SD, a Weber-like noise term), **p_react**
(mixture weight on a reactive program: an exponential RT with mean **rt**), and **upd** (after an
omission, μ is lengthened multiplicatively: `μ → μ·(1 + upd)`).

The elegance is that three things fall out of that mechanic *for free*: a non-zero restart rate, a
negative wait-vs-`bg_drawn` slope, and a truncated (not lognormal) wait distribution.

**The ladder.** `M_cueoff` removes the re-timing mechanic — the wait is drawn straight from cue_off,
independent of `bg`. `M_optimal` does the same but **pins μ at the rate optimum** (3.86 / 5.03), so
it is the normative benchmark. `M_noupd` is `M_full` with `upd = 0` (same other parameters, not
refit). `M_noreact` is `M_full` refit with `p_react = 0`.

**The result that holds: `M_optimal` is decisively rejected.** Held-out per-trial log-likelihood
(mean nats/trial, evaluated on the log-wait scale):

| | Long (n=17) | Short (n=14) |
|---|---|---|
| M_full | −1.619 | −1.479 |
| M_cueoff | −1.605 | −1.478 |
| **M_optimal** | **−2.004** | **−1.945** |

`M_optimal` is beaten by **0.39 nats/trial (Long) and 0.47 (Short)** — across thousands of held-out
trials that is an enormous Bayes factor — and **30/31 mice** favour `M_full` over it. Structurally it
*cannot* undershoot and it predicts a restart rate of **0.00** against a real **0.47**.

### ⚠️ 1.2b What the generative model does NOT show (say this before a reviewer does)

I previously overstated this. Three corrections, all verified in the source:

1. **`M_cueoff` is not beaten on likelihood — it slightly *wins*** (−1.605 vs −1.619 Long;
   −1.478 vs −1.479 Short), and only **16/31 mice** favour `M_full`. What kills `M_cueoff` is
   *entirely* the **unfitted structural predictions**: restart rate **0.00** vs a real 0.47, and a
   wait-vs-`bg_drawn` slope of **−0.03** vs a real **−0.25**. That is still a real argument — the
   re-timing mechanic is the only thing in the ladder that generates restarts at all — but it is a
   **structural** argument, not a likelihood argument. Present it that way.
2. **Two of the "predictions" are actually fits.** The **reactive fraction** is one of the 7 ABC
   summary statistics (`generative_model.py:108-109`), so it cannot be evidence. And **`upd` is
   grid-searched specifically to match each mouse's real AR-omission coefficient**
   (`fit_upd`, `:162-171`), so `M_full`'s "+1325 ms vs a real +1322 ms" is a fit by construction.
   The inferential content is only that a one-parameter multiplicative update *can* reach the
   empirical value (fitted upd ≈ **0.29 Long / 0.37 Short**, i.e. a 30–37% lengthening of μ after an
   omission) — and that `M_noupd` collapses it to ~0 (see 3.3).
3. **`M_noreact` is a no-op ablation.** Its likelihood is identical to `M_full`'s and it does not even
   lose the reactive fraction — because the re-timing mechanic already generates arbitrarily short
   waits (`g − bg → 0⁺` when g barely exceeds bg), and because the reactive fraction is in the ABC
   distance, so ABC just refits w and μ to reproduce it. **This ablation does not support a separate
   reactive program.** Only `M_noupd` works.

**Also worth owning:** `M_full`'s restart rate reproduces **Long** (0.397 vs 0.469) but badly misses
**Short** (0.123 vs 0.467). The ABC uses the same seed for every mouse, so it is effectively a fixed
600-point grid search rather than a per-mouse posterior, with no uncertainty. And the *structural*
statistics (`real_restart`, `real_slope`, `real_om`) are computed on the **full** dataset, not
test-only — so only the log-likelihood is a clean held-out quantity.

### 1.3 Only a *rate* objective can even explain the group difference — inverse optimal control

`analysis/fig2/inverse_optimal.py` asks: *if* the mice are optimizing something, what? It takes each
mouse's **deliberate** mean wait `t*` (waits ≥ 0.5 s only, so the reactive program can't contaminate
it — **Short 2.50 s, Long 4.01 s**, Mann-Whitney p = 9.2e-5) and inverts three one-parameter
objectives:

| objective | rule | inverted parameter | fitted |
|---|---|---|---|
| reward-probability target | stop when `p(t) = θ` | θ̂ = p(t\*) | 0.50 / 0.65 |
| linear time cost | max `p(t)·R − κ·(t_bg + t + t_c)` | κ̂ = R·p′(t\*) | 0.67 / 0.42 |
| **rate w/ subjective overhead** | max `p(t) / (α·(t_bg + t_c) + t)` | α = C_subj / (t_bg + t_c) | **0.39 / 0.67** |

**The rejection is a structural identification argument, not a statistical test — and that is its
strength.** `p(t)` and `p′(t)` **contain no `t_bg`**. So under objective 1, a shared θ implies the
*same* wait for both groups. Under objective 2, the first-order condition `p′(t) = κ/R` is likewise
`t_bg`-free, so a shared κ also implies the same wait. Both predict **3.05 s for Short *and* Long**.
Empirically the groups wait **2.50 vs 4.01 s**. **The group difference alone falsifies both, by
construction.** Only the *ratio* objective puts `t_bg` in the denominator, where it cannot cancel —
so it is the only family in which one parameter can generate two different waits.

A single global **α = 0.473** ("mice count only ~47% of the trial overhead as costly") then
reproduces both groups: predicted **2.84 / 3.78 s** vs empirical **2.50 / 4.01 s**. **α = 1 is exactly
rate-optimal**, so α < 1 is quantified impatience.

⚠️ *Caveats:* there is no formal test of model 3 against 1/2 with matched degrees of freedom — the
argument is structural. Per-mouse α is noisy in Long (SD 0.57; two mice come out *supra*-optimal,
α > 1), which is why the **global** α is the headline rather than the per-mouse mean.

### 1.4 The undershoot is cheap — which is *why* they can get away with it

`reward_rate_efficiency.py`. The realized policy attains only **~67% of maximum** reward rate — but
almost all of that loss is trial-to-trial *variability*, not the mean. The rate function is **flat
near its peak**: evaluated at the mean wait, Short is at **85%** of max and Long at **93%** (inside
the 95%-of-max tolerance band, [3.35, 7.47] s).

This defuses the obvious objection — "why would a well-trained animal be so suboptimal?" — by showing
the mean undershoot costs almost nothing.

### 1.5 They are not incompetent — Fig 1 already established that they learn

Reward rate rises (Short p=1e-3, Long p=3e-7) and miss rate falls (p=0.03 / 7e-3) over training;
Short additionally sharpens timing precision (CV ↓, p=3e-3) and Long suppresses background licking
(p=2e-6). Per-group log-session LMMs, mouse random intercept + slope. **So the undershoot is not a
failure to learn. This is the puzzle Figure 2 exists to solve.**

---

## Argument 2 — Program 1: mice anticipate cue_off

The licks during the background are not impulsive noise. They are **aimed at the end of the
background**, and the mouse re-times an interval from each of its own licks.

**Task mechanics that make this measurable.** `bg_drawn` — the required un-licked interval — is drawn
fresh each trial from Uniform(±20% of group mean): Short {0.8…1.2 s}, Long {4.0…6.0 s}. **Every
background lick restarts the timer**, re-running the *same* `bg_drawn` from that lick (verified: for
every restart trial, `nunique(time_bg) == 1`). So the mouse's own lick physically displaces cue_off,
and each background cycle's **scheduled cue_off is exactly `(last background lick) + bg_drawn`** —
which reconstructs the real cue_off to within 0.3 ms. This is what makes the cue_off-relative axis in
2.4 exact rather than approximate.

### 2.1 The first lick of the trial lands at the background duration

`cueoff_prediction.py` (§2). Median first lick, from cue_on: **Short 1.02 s** (background mean 1 s),
**Long 5.23 s** (background mean 5 s). Long's first-lick density peaks at ~5 s.

This is a **5× between-subjects manipulation of the interval, with a response slope of ~1**. It is the
cleanest single statement that the timed quantity is *the background duration*, not an arbitrary
latency.

*State honestly:* the mice cannot know the *trial-specific* draw (±20%, uncued), so they target the
*expected* cue_off. Part of any per-trial aim error is the draw, not the mouse.

### 2.2 There is a rise in the late phase, approaching cue_off

Test 1a (`test1_censored_cueoff.py`). For every background restart lick, compute its **per-cycle
phase** = (time since the previous lick) ÷ `bg_drawn`. Phase → 1 **is** cue_off, by construction —
a lick that survives a full `bg_drawn` *becomes* cue_off and is therefore never recorded as a restart.
This normalization is what makes Short and Long comparable.

**The claim is the late rise.** In **Long**, the phase density has a clean mode at **phase → 1** —
licks landing right at the scheduled cue_off — and **all 17 mice are multimodal**. The late mode is
**stronger after an omission (48%) than after a reward (24%), p = 1.5e-5**, so anticipation is itself
outcome-modulated (which is the bridge into argument 3). In **Short** the distribution is more spread
(mode ≈ 0.3, flat tail) — see 2.3, where Short's aim starts poor and corrects *within* the trial.

**The spillover result is supporting evidence, not a rebuttal.** `reward_spillover.py` /
`consumption_spillover.py` establish what the *other* (near-zero) mode is: **consummatory carry-over**
from the previous trial. After a reward the first background lick lands at phase **0.045**, versus
**0.365** after an omission (p < 1e-5), and 32–49% of post-reward background licks are literally the
*same continuous lick bout* as the previous trial's consumption (the fixed 3 s consumption window
truncates the bout). This is also why `P(bad trial | previous reward)` is so much higher (0.61 vs 0.39
Short; 0.67 vs 0.33 Long). Its job in the figure is to stop anyone claiming the late rise is an
artifact of a lumpy lick distribution — the two modes have different origins and different outcome
signatures.

### 2.3 Within a trial, successive restarts home in on cue_off — Short does, Long does not

Test 1b (`test1b_restart_dynamics.py`). Rank a trial's successive restart attempts (bout onsets,
`BOUT_GAP` = 0.25 s so 6 Hz bursts collapse to one attempt) and regress each mouse's mean phase on the
rank.

🔧 **The script currently reports NO statistics** — the "14/14 vs 4/17" in the note is a raw count,
printed and discarded; the per-mouse slopes are never saved. They are cheap to recover (the heavy
raw-event pass is cached in `test1_bg_bouts.csv`; a re-run is ~1 minute). Computed:

- **Short: 14/14 mice positive**, mean slope **+0.047 phase/attempt** (range +0.014 to +0.083).
  Wilcoxon signed-rank vs 0: **p = 1.2e-4** (the floor for n=14). One-sample t: p = 7.5e-7.
- **Between groups: Mann-Whitney U = 238, p = 2.6e-6** — *complete separation*. Short's smallest
  slope (+0.014) exceeds Long's largest (+0.010).

⚠️ **Rank-window caveat that must be fixed before this is written up.** The groups are currently fit
over **different rank windows** (Short ranks 1–6, Long 1–12, because Long restarts more), so Long's
apparently *negative* slope is partly a rank-7–12 decline. On **matched ranks 1–6**, Long is **flat**:
mean −0.003, median +0.009, 10/17 positive, **Wilcoxon p = 0.82**. The between-group test still gives
**p = 9.6e-6**.

**The defensible claim is therefore: "Short homes (p ≈ 1e-4); Long is flat (p = 0.82); the groups
differ (p ≈ 1e-5)."** That is immune to a "you compared different rank ranges" objection and says
exactly what we want without over-interpreting *why* Long doesn't home.

### 2.4 The aim distribution peaks *at* cue_off — the most direct evidence

Test 1d (`test1_censored_cueoff.py:297-350`). **This should be the hero panel for argument 2**; it is
currently buried in the v3 doc.

Take the **last late-phase restart lick of each trial** (phase > 0.6 — the final anticipatory approach,
one per trial) together with the **decision lick**, and put both on a single **cue_off-relative axis**:
restart licks at `ISI − bg_drawn` (negative — short of the scheduled cue_off), decision licks at
`time_waited` (positive). The task's restart mechanic makes this axis exact.

**Both groups peak at cue_off. 56% of Long / 36% of Short bad trials make at least one late approach.**

🔧 **The reported Short peak (+0.15 s) is a smoothing artifact — the true value is ≈ 0.00 s, and the
corrected number is a *stronger* result.** The peak-finder (`_density_peaks`, `:277-286`) runs on a
Gaussian-smoothed histogram (σ = 1.5 bins = 0.15 s) on a *different bin grid* from the one plotted, and
the marker's y-value comes from the smoothed curve rather than the drawn step. The distribution has a
hard left cliff (restart aims cannot go below `−bg_drawn`, so the density rises almost vertically to the
mode), and Gaussian smoothing across that cliff drags the argmax rightward into the tail:

| σ (bins) | Short mode | Long mode |
|---|---|---|
| **0 (raw)** | **+0.05 s** | +0.85 s |
| 1.5 (current) | +0.15 s | +0.85 s |
| 3.0 | +0.25 s | +0.85 s |

Long is stable at 0.85 s (its peak is genuinely broad and symmetric) — which is exactly why Long looks
right and Short looks off. On the grid that is actually plotted, Short's mode is **−0.003 s**.

**Corrected claim: Short's aim lands essentially exactly on cue_off (≈ 0.00 s); Long's lands +0.85 s
past it.** This also lines up with 2.3 (Short homes; its final approach is well-placed).

**Fix:** make the plot and the peak-finder share one bin grid, set `sigma_bins` to 0, take the marker's
y from the drawn curve, and replace the multiplicative text offset (`py * 1.06`) with a fixed
`offset points` offset. Then update the note and any text citing +0.15 s.

### 2.5 They re-time an interval; they do not integrate elapsed time

`cueoff_prediction.py`. Collapse background licks into bouts and measure successive **inter-bout
intervals** by restart index: they stay roughly **constant** across restarts (Short ~1.0 s; Long
~2.6 → 3.3 s) rather than shrinking as elapsed trial time accumulates.

Mechanistically this is what the task *enforces* — each lick resets the timer — so **Program 1 is
anchored to the mouse's own last lick**, and the task guarantees that is the true anchor of the
scheduled cue_off. This is where the surviving anchor claim lives (see the anchor section below).

---

## Argument 3 — Program 2: past cue_off, mice time an interval, and reward outcome tunes it

Once the background has actually ended, the mouse does **not** lick immediately. It times a further
interval — `time_waited`, measured **from cue_off** — and the length of that interval is causally set
by the previous trial's outcome.

### 3.1 The confound that every reward-history analysis must beat

State this before any result. Reward is **not randomly assigned**:
`p(reward | T) = 0.9(1 − e^(−T/3))` is **monotonically increasing in the wait**. Therefore:

> **Omission trials are systematically preceded by SHORT waits; rewarded trials by LONG ones.**

Any mean-reverting process then manufactures "omission → longer next wait" **with zero learning**.
Under a null AR(1) with no update at all, raw `ΔT` after an omission equals `δ(1 − b) > 0` — a purely
spurious positive effect. Everything below exists to beat this.

### 3.2 The AR-controlled omission coefficient — the causal estimate

Fit **per mouse** (`clock_speed.py:94-100`, applied by `reward_good_trials.py`):

```
w(n+1)  =  a  +  b·w(n)  +  c·1[omission on trial n]  +  ε
```

`c` is the omission effect **holding the previous wait fixed**; `b·w(n)` is the autoregressive control.

**Why `c` is causal, and this is the argument for the committee:** **conditional on `T(n)`, the reward
outcome is an exact Bernoulli coin flip with a known probability that depends on `T(n)` and nothing
else.** It is a designed, experimenter-controlled randomization. So conditioning on `T(n)` restores
**exact conditional randomization** — conditional ignorability holds *by construction of the task*, not
by assumption — and `c` estimates a genuine **causal effect** of omission on the next wait. Under the
null, `c = 0` exactly.

**Trial filter — "clean good→good pairs":** two trials that are (i) immediately consecutive by
`session_trial_num`, (ii) in the same session *and* block, (iii) neither a miss, (iv) **zero background
licks on either trial**. That is precisely the set on which the restart mechanic did *not* fire — so any
surviving reward modulation belongs to **Program 2**. Yield: 66k of 203k pairs (32.5%).

| | all pairs | **clean good→good** |
|---|---|---|
| **Short** | +665 ms (p=0.001, 12/14) | **+740 ms** (p = 0.002, 11/14 mice) |
| **Long** | +1287 ms (p=0.0002, 16/17) | **+1426 ms** (p = 0.008, 14/17 mice) |

**The effect gets *bigger* on the clean filter, not smaller.**

*Residual weakness to own:* the control for `T(n)` is **linear**, whereas `p(reward | T)` is
exponentially saturating. A spline or a matched design would tighten it.

### 3.3 Why this beats the R2M correction

The R2M "method A" (`delta_t_analysis.py:109-118`) computes `excess_ΔT = T(n+1) − m_local`, where
`m_local` is the median wait in a decile of the block. The `T(n)` terms **cancel exactly** — which
means R2M **hard-codes the shrinkage coefficient at complete reversion to the local median**, i.e. it
implicitly pins `b = 0`. The real shrinkage is partial (0 < b < 1). So:

| | bias under the null (AR(1), no learning) |
|---|---|
| **raw ΔT** | `+δ(1 − b) > 0` → biased **toward** the effect (the classic R2M artifact) |
| **R2M-corrected ΔT** | `≈ −bδ < 0` → biased **against** the effect (over-corrected, conservative) |
| **AR-controlled `c`** | **= 0 exactly** → unbiased, and causal |

R2M is also computed **per trial** (Wilcoxon over ~10⁵ non-independent trials), whereas the AR
coefficient is **per mouse** (Wilcoxon over 14/17 mice) — the correct unit.

**Keep the R2M result** (Short asymmetry +319 ms, 12/14 mice, p=8.5e-4; Long +818 ms, 16/17,
p=3.1e-5) — it is a model-free convergent readout, and being *conservatively* biased is a feature. But
**lead with the AR coefficient**, and say why.

### 3.4 It is a genuine interval update, not a displaced starting point

`anchor_distance_control.py`. This kills a specific and otherwise devastating alternative: suppose the
mouse times a fixed interval `T` from its **last consumption lick**. After an omission it stops licking
earlier (no consumption bout), so its anchor sits ~1.2 s further back. The geometry is
`time_waited = T − (cue_off − last_consumption_lick)`. On that story, "omission → longer wait" is just
**the anchor sliding backwards** — a change of reference frame, not of the timed interval.

**The test is decisive because the artifact predicts the WRONG SIGN.** With a fixed `T`, a *larger*
anchor-to-cue_off distance (which is what an omission produces) implies a **shorter** cue_off-referenced
wait. We observe a **longer** one. So anchor displacement is *suppressing* the effect, not creating it.

The numbers confirm it. Measured **in the anchor frame** — the interval the mouse actually times from
its own last lick — the omission effect is *larger*, not smaller:

| | cue_off frame (total) | anchor-controlled (direct) | **anchor frame (T itself)** |
|---|---|---|---|
| **Short** | +676 ms (11/14) | +518 ms (12/14) | **+1954 ms (14/14 mice, p = 1.2e-4)** |
| **Long** | +1681 ms (15/17) | +1654 ms (15/17) | **+3010 ms (15/17 mice, p = 7.6e-5)** |

Adding anchor distance as a covariate barely moves the coefficient (it retains **98% of the total in
Long**, 77% in Short) — mediation explains essentially none of the effect.

⚠️ Lead with the **sign-reversal** argument, not the mediation argument: the "mediation test" here is the
informal *does-the-coefficient-move* version, with no bootstrap on the indirect path. The sign argument
is stronger anyway.

### 3.5 The reward update is *necessary* to reproduce the behavior — `M_noupd`

`M_noupd` is `M_full` with the reward-update parameter set to zero (same μ, w, p_react, rt; not refit).
Its simulated omission coefficient is **−2.3 ms (Long) / −15.1 ms (Short)** against a real **+1322 /
+683 ms**. Removing the update doesn't degrade the effect — it **abolishes** it.

⚠️ Remember (1.2b) that `upd` was *fitted* to the real coefficient, so the ablation shows necessity, not
predictive accuracy.

### 3.6 The update is additive in Short, multiplicative in Long

`clock_speed.py`, out-of-sample: session-blocked 5-fold GroupKFold, additive (`w(n+1) ~ w(n) + om`) vs
multiplicative (`log w(n+1) ~ log w(n) + om`, back-transformed with the lognormal bias correction
`exp(σ̂²/2)` so both are scored in seconds). On clean good→good pairs: **Short additive**
(ΔRMSE −0.040 s, n.s. p = 0.10), **Long multiplicative / clock-speed-like** (ΔRMSE **+0.095 s,
p = 0.007, 12/17 mice**). The multiplicative signature survives in the anchor frame too (γ = +0.322,
**17/17 mice**, p = 1.5e-5), so it is not a frame artifact.

*(Note: the v2 build brief excluded a clock-speed panel as "fragile." Reinstate at your discretion —
the good→good version is stronger than the all-trials version the brief was reacting to.)*

---

## Argument 3b — The predictive model (the RF sub-figure)

**This deserves its own multi-panel block, not one bar.** We have far more material than the summary
docs use, and it is the part of the figure that demonstrates computational depth. See the dedicated
**RF sub-figure plan** at the end of this document.

⚠️ **Canonical code is `analysis/fig2/rf_bridge.py` + `rf_importance.py`.** Never
`train_models_by_group.py` / `train_models_simple.py` — those use a **random row-wise 80/20 split** on
a serially-autocorrelated trial sequence, so `previous_trial_time_waited` on trial n+1 *is* trial n's
held-out target, verbatim. They also report **impurity importance**, which the build brief forbids.

---

## Argument 4 — Mice occupy distinct timing modes

### 4.1 The wait distribution is genuinely multimodal

`task4_wait_distribution.py`. **Hartigan dip test** per mouse on log(wait) — a non-parametric test of
unimodality that assumes nothing about component shape. Non-unimodal in **Short 14/14** and **Long
16/17** mice (all sessions, all trials).

- **Filter dependence, stated honestly:** restricting to `good_trial` leaves Short robustly multimodal
  (14/14) but **collapses Long toward unimodal** (3/17 on last-1/3). A chunk of Long's second mode *is*
  the restart trials. **Under Reading B this is expected, not embarrassing** — restart trials are
  exactly where Program 1 is visible.
- **Power control:** the early→late drop in multimodality is a **sample-size artifact**, not a training
  effect (matched-n tertile comparison: Short 12/14 → 11/14; Long 9/17 → 8/17; reactive fraction flat,
  0.217 → 0.218, p = 0.81).
- A **reactive component** sits at **0.3–0.6 s carrying ~21% of trials in both groups**.

⚠️ Component *counts* are not claimed — BIC over-splits at n ≈ 6–19k trials/mouse. **The dip test is the
load-bearing modality result**; the mixture is descriptive.

### 4.2 Under Reading B, this multimodality *is* the two programs

**This is the interpretive move that makes the figure cohere.** The short mode is Program 1
overshooting — the mouse aimed at cue_off (2.4: the aim peaks at ≈ 0.00 s in Short, +0.85 s in Long) and
landed just past it. The long mode is Program 2's deliberately timed interval.

And it explains the group asymmetry in the undershoot (`target_interval.py`, §5):

| | slow/timed mode | optimum | reaches it? |
|---|---|---|---|
| **Long** | **5.13 s** | 5.03 s | **yes** (+0.10 s, p = 0.75; 8/17 mice) → the mean's undershoot is a **mixture artifact** |
| **Short** | **2.1 s** | 3.86 s | **no** (3/14 mice) → Short's undershoot is **real** |

### ⚠️ 4.3 K = 3, not K = 2 — the record was wrong

**Correction.** The widely-cited "stability favours K=2, ARI 0.72 vs 0.62" is a **misattribution —
0.72 is the K=3-*Long* ARI**, not pooled K=2. This is flagged as a correction in `glm-hmm_summary.md`
§8. The actual numbers:

| | held-out CV log-lik | pooled ARI (reproducibility across inits) |
|---|---|---|
| null (marginal) | −1.419 | — |
| 1-state GLM | −1.312 | — |
| K = 2 | −1.261 | 0.612 |
| **K = 3** | **−1.225** (wins in **30/31 mice**) | **0.665** |

**Both statistical criteria favour K = 3.** Per group the ARI splits (Short more reproducible at K=2,
0.66 vs 0.59; Long at K=3, 0.72 vs 0.57), and both are only moderate (0.5–0.7). States are sticky
(Viterbi stickiness 0.87 vs chance 0.43), and predictability is modest (pseudo-R² ≈ 0.14).

### 4.4 The three states map onto Reading B

| | wait | reward | session pos | next-miss | bg-licks |
|---|---|---|---|---|---|
| **Short** state 0 | **0.48 s** | .11 | .45 | .001 | 1.77 |
| state 1 | 1.71 s | .35 | .48 | .000 | 1.94 |
| state 2 | 3.95 s | **.48** | **.59** | **.006** | 1.23 |
| **Long** state 0 | **0.62 s** | .11 | .41 | .003 | **4.90** |
| state 1 | 1.99 s | .38 | .44 | .001 | 4.31 |
| state 2 | 6.53 s | **.58** | **.62** | **.025** | 2.64 |

- **State 0 = cue-aiming (Program 1).** Wait **0.48 / 0.62 s** — right at cue_off, exactly where 2.4
  says the aim lands. Lowest reward. And **the most background licks in both groups**, which is the
  signature of an anticipation program that keeps triggering restarts.
- **State 1 = reward-aiming (Program 2).** Mid wait, mid reward.
- **State 2 = satiated / disengaged.** Latest in the session, **by far the highest next-miss rate**
  (25× state 1 in Long), fewest background licks.

*Note the ambiguity to own:* state 2 also has the **highest reward rate**, which reads like the *best*
timer rather than disengagement. Some of that is mechanical (longer waits → higher `p(t)`), but not all.
The honest label is "best-timer / satiety mix."

### 4.5 The states are computationally distinct — and the falsifier was testing the wrong weight

**RESOLVED 2026-07-13.** All numbers below come from `k3_alltrials_weights.csv` — the GLM weights that
were **already fitted and saved** (Gaussian log-wait, uncapped — *the labels Figure 2 actually uses*).
Nothing was refit. Per-mouse statistic → paired test across mice, per project convention (n = 31).

#### The falsifier as declared, and why it fails as a test

Task 6 pre-declared: *if the states do not differ in their reward-history GLM weights, the
reactive/engaged distinction is unsupported.* Each state's `hist_norm` = ‖weights on `prev_rew1–3`,
`roll_rr`‖; the falsifier trips if the **across-state range (max − min) < 0.2**. Observed range =
**0.16** → **it trips (25/31 mice).**

**But the statistic is badly chosen, and we should say so rather than move the goalpost.** Two problems.
The **0.2 threshold has no null behind it** — it was a guess. And a **max-minus-min range is positively
biased by noise**: three states with *identical* true weights would still yield a positive range from
estimation error alone, so "0.16 < 0.2" is uninterpretable. The correct test — and the project's own
convention — is a **per-mouse paired comparison across mice**, which needs no threshold: if the state
*ordering* is consistent across 31 mice, it is not noise.

#### What the paired tests actually show

**(a) Reward history — every state is modulated; the amounts differ; the CUE-AIMING state is modulated
MOST.**

| state | `hist_norm` mean | median |
|---|---|---|
| **0 cue-aiming** | **0.258** | 0.227 |
| **1 engaged** | **0.157** | 0.145 |
| **2 satiated** | **0.208** | 0.205 |

**Friedman across states p = 2.9e-4.** Engaged < cue-aiming (Wilcoxon **p = 2.2e-5**, 26/31 mice);
engaged < satiated (**p = 2.5e-3**, 23/31). Engaged is the **minimum in 21/31 mice**. Replicates within
each group separately (Short p = 8.4e-3; Long p = 3.3e-3).

This is a **U, not an inverted U** — and it **confirms Rebekah's prediction-error reasoning**: the
cue-aiming state has the **lowest reward rate (0.11)**, so a reward there is the most *surprising*, so it
drives the largest update. The original a-priori prediction ("the cue-aiming state should weight reward
history *least*, since it aims at cue_off not at reward") was wrong on theoretical grounds — a mouse that
did not expect a reward has *more* reason to update, not less.

**The sign is consistent and matches the RF.** `prev_rew1` is **negative in every state** (reward →
shortens the next wait; 14/14 Short and 16/17 Long mice in state 0), and it is **largest in magnitude in
state 0** (−0.28 Short / −0.19 Long, vs −0.15 / −0.13 in engaged). The `hist_norm` throws sign away; the
signed weight is the one to plot.

⚠️ **This CONTRADICTS `behavior_summary.md`**, which reports an inverted-U ("engaged has the HIGHEST
history weight, 0.53 → 0.86 → 0.46"). That number comes from a **different model** — the Bernoulli
`short_long` target on the *capped* fit. The labels Figure 2 uses are the **Gaussian log-wait uncapped**
fit, which gives the U above. **Retire the inverted-U claim from `behavior_summary.md`.**

**(b) The AR term — the falsifier's real answer, and the strongest state difference in the model.**

The falsifier's *conclusion* — "the states differ by wait **level**, not by distinct **computation**" —
does not survive. It only ever examined reward-history weights. The states separate enormously on the
**previous-wait** weight, which it never looked at:

| state | `log_prev_wait` weight | reading |
|---|---|---|
| **0 cue-aiming** | **−0.088** | **no carryover from the previous wait** |
| **1 engaged** | **+0.119** | |
| **2 satiated** | **+0.250** | **strong carryover** |

**Friedman p = 2.5e-11.** Monotonic and near-unanimous per mouse: engaged > cue-aiming in **29/31**,
satiated > cue-aiming in **30/31**.

**(c) `bg_length` — the Reading-B prediction, confirmed.** State 0's wait is the one most driven by the
background, and **negatively**: Short **−0.24**, Long **−0.11**, versus ≈ −0.05 in the other states
(Long Friedman **p = 4.7e-3**, 13/17 mice; Short state2-vs-state0 **p = 8.5e-3**, 11/14). A *negative*
`bg_length` weight is exactly what the re-timing mechanic predicts (`wait = g − bg`, so a longer
background eats into the overshoot — §1.2), and it is **strongest in the cue-aiming state**.

#### The synthesis — the two programs, visible in the model's own weights

| | **cue-aiming (s0)** | engaged (s1) | satiated (s2) |
|---|---|---|---|
| `bg_length` | **−0.24 / −0.11** (most negative) | −0.07 / −0.05 | −0.05 / −0.03 |
| `log_prev_wait` | **−0.09** (no carryover) | +0.12 | **+0.25** (strong) |
| reward history | **0.26** (highest) | 0.16 (lowest) | 0.21 |

**State 0 is anticipating cue_off:** its wait tracks the **background** and carries **nothing** over from
the previous trial — because it is not running an internal interval, it is aiming at an external landmark.
**States 1–2 are running an internal timed interval:** strongly autocorrelated, weakly background-
dependent. **This is Program 1 and Program 2, read directly off the GLM weights** — and it is the single
most direct evidence for Reading B in the whole figure.

#### How to present it (do not move the goalpost silently)

1. **Report the falsifier as declared.** It trips on reward-history weights (range 0.16 < 0.2, 25/31 mice).
2. **Say why the statistic was poorly chosen**: an arbitrary threshold, a noise-biased range statistic, and
   a directional prediction we now believe was wrong on theoretical grounds (see (a)).
3. **Then show the properly-tested result**: the states differ in reward-history weighting (p = 2.9e-4)
   *and*, far more strongly, in the AR (p = 2.5e-11) and background (p = 4.7e-3) weights the falsifier
   never examined. **The falsifier was looking at the wrong weight.**

A committee will respect this far more than a threshold that quietly moved.

#### ⚠️ Caveats

- **Floor effect on state 0.** Its mean wait is 0.48 / 0.62 s, close to a floor, so a compressed dynamic
  range could suppress its AR weight for uninteresting reasons. The near-zero `log_prev_wait` weight may
  be partly range restriction, not a genuine absence of carryover. Own this.
- **Multiple comparisons.** `log_prev_wait` (p = 2.5e-11) survives anything; `hist_norm` (p = 2.9e-4) is
  comfortable; **Short's `bg_length` (p = 0.07) is only marginal** — lead with Long there.
- Weights are per-state linear coefficients on z-scored log-wait, so state *level* lives in the intercept,
  not in these slopes — the comparisons above are within-state sensitivities, not level artifacts.

### 4.6 Other honest complications

- **These are slow regimes, not fast trial-type interleaving** (stickiness ~0.87 for the log-wait target,
  dwell ~21 trials). Genuinely trial-resolved, but not trial-by-trial alternation.
- The earlier a-priori prediction "reactive has the lowest history weight" is **wrong** — see 4.5(a); it is
  the *highest*. And the inverted-U in `behavior_summary.md` is from the wrong model. Both need retiring.

---

## Argument 5 — the interval is a scalar (Weber) clock, and its precision is state-gated

**This is what licenses the word *timing*.** Without it, a reviewer can read the whole figure as "mice
emit licks at a characteristic latency." Tests 5 / 5b / 5c answer *what kind of clock* Program 2 is.

**Method** (`test5_scalar_weber.py`, `test5b_scalar_robust.py`, `test5c_scalar_by_state.py`). To test
scale invariance the mean interval must vary for **external** reasons (binning by wait quantile would be
circular). Mean-varying conditions: **GLM-HMM state × previous outcome × reward-context tertile**. For
each (mouse × cell) with ≥50 trials, compute mean, SD, CV; per mouse, fit SD = b·mean (**scalar**) vs
c·√mean (**Poisson counter**) vs a (**fixed threshold**) by AIC. **No wait floor** (a floor
left-truncates and biases the very SD being measured).

**Frame: cue_off** (`time_waited`) — which under Reading B is the correct frame, since cue_off is
Program 2's starting gun.

**Results:**
- **Scalar form wins.** SD ∝ mean is the best fit for most mice, and CV is **flat vs mean** (slopes ~0,
  n.s.) → genuine scale invariance, i.e. **Weber's law**.
- **The clock is real but loose.** Raw CV ≈ 1.0–1.3 — suspiciously close to memoryless (exponential,
  CV = 1), so scalar *form* alone can't distinguish a clock from a random threshold. Test 5b shows this
  is inflated by a heavy right tail (lapses): trimmed / MAD / log estimators put the **core CV at
  0.5–0.9**, well below 1. **A genuine but imprecise clock — not a memoryless process.** We may say
  "internal clock"; we may not say "tight metronome."
- **Precision is engagement-gated, in an inverted U** (5c): Weber fraction **b ≈ 0.7 in the engaged
  state**, **~1.7–2.2 in reactive**, **~1.1 in satiated**. Even the engaged peak never reaches the tight
  band (0.2–0.5) of dedicated timing tasks.

**This ties argument 5 back to argument 4:** the GLM-HMM states are not just different wait lengths —
they are **different clock qualities**. Together with §4.5 (the states are also *computationally* distinct
— different background, AR, and reward weights), the state labels are now well earned from two
independent directions. **Note that this analysis needs K=3 to expose the 3-level precision gradient**,
which is an additional argument for K=3.

---

## §5 (open) — Why does Short undershoot for real?

4.2 leaves one loose end: Long's undershoot is a mixture artifact, but Short's is genuine. What bears
on it:

- **Short is dominated by Program 1.** It homes toward cue_off within a trial (2.3), its aim lands
  essentially *on* cue_off (≈ 0.00 s vs Long's +0.85 s), and its wait distribution is robustly
  multimodal under every filter. Short mice are, to a first approximation, *mostly anticipating*.
- **Short's clock rides a weaker Weber structure** (Test 5) — a 1 s background offers very little
  temporal structure from which to build a long, precise interval.
- **Short's strategy drifts over training** (`anchor_validation.py`, §7): 10/14 Short mice shift their
  timing organization across training; Long is stable from early on (1/17).

Present as an interpretation, flagged as such, not as a result.

---

## ⚠️ The anchor battery — DEMOTED (decision made)

**Affected: `fig2_pD_anchorID`, `fig2_pD_cv_backbone`, `fig2_pE_switch`, and §1/§3/§7 of
`behavior_summary.md`.**

The existing claim was: of 7 candidate anchors, the mouse times from a **self-generated** one whose
identity **flips with outcome** (reward → `last_reward`, 31/31 mice; omission → `last_consumption`,
30/31), and **never from cue_off** (its worst clock, CV 0.73–1.29 vs winners at 0.22–0.44). The
inference method is **argmin of the coefficient of variation** of the anchor→decision interval.

**Two independent problems kill the method:**

**(1) A collinearity that makes the headline arithmetic.** Consumption is a hard-coded **3.000 s**
(SD 12 ms) and the ITI is ~35 µs; reward is delivered at the decision lick. Therefore
**`cue_on(n) = decision_lick(n−1) + 3.000 s`, always** — and on the 37% of trials following a reward,
**`last_reward` = `cue_on` − 3.000 s exactly (measured r = 0.99999).** They are the *same event shifted
by a constant*: identical SD, mean 3 s larger. Since CV = SD/mean, CV **must** select `last_reward`.
**"After a reward → last_reward, 31/31 mice" would come out 31/31 on shuffled data.**

**(2) Rebekah's point — cue_off's high CV is *predicted* by Reading B, not evidence against it.** The
interval timed *from* cue_off is genuinely variable, because it is reward-modulated (±1.4 s swings, §3.2)
and mode-dependent (state means run 0.48 → 3.95 s in Short alone). **A single pooled CV from cue_off is
forced to be high, because you are averaging across the very things that modulate it.** The same
mean-confound also structurally penalizes cue_off, since it is by construction the *nearest* reference to
the decision and therefore has the smallest mean.

**And we already have the number that proves the point.** Test 5b computes the CV of the
cue_off-referenced interval **within a state × outcome cell**, and the **core CV is 0.5–0.9** — not the
0.73–1.29 the pooled anchor table reports. **cue_off is a perfectly good clock once you stop pooling.**

### What we do

1. **Drop the CV-argmin table and Panels D / E.** They are mean-confounded, pooled, and (for the
   post-reward cells) arithmetically determined.
2. **Argument 5 replaces them.** Test 5's scalar-clock result, conditioned on state and outcome, does the
   job Panel D was doing — showing the cue_off interval *is* a genuine scalar clock — on a confound-free
   footing.
3. **The surviving anchor claim moves to Program 1** (argument 2.5), where it is clean and where the task
   itself enforces the answer: every background lick resets the timer, so
   `scheduled_cue_off = last_bg_lick + bg_drawn`, and the mouse demonstrably re-times from its own lick
   (constant inter-bout intervals; the homing result).
4. **Nothing load-bearing is lost**, and two liabilities go away.

*Related, if any panel is ever rebuilt from these tables:* `anchors.filter_trials()`
(`analysis/fig2/anchors.py:105-129`) **drops anchor times below 0.5 s**, which deletes exactly the fast
aims sitting right at cue_off — the mass this whole story is about.

---

# The RF sub-figure plan (argument 3b)

**Canonical code:** `analysis/fig2/rf_bridge.py` (the ladder) + `rf_importance.py` (all importances) +
`rf_bridge_sensitivity.py`, `rf_model_adequacy.py`, `fig2_features_b_marginal.py`.
**Never** `train_models_by_group.py` / `train_models_simple.py` (leaky; see 3b above).

**Setup, identical across all panels.** Per mouse, last 1/3 of sessions, misses dropped, ≥400 trials.
Target = **log(time_waited)**, floored at 0.05 s. CV = **`GroupKFold` on `dir`**, i.e. **whole sessions
held out**, so trial autocorrelation cannot be memorized. Metric = R² on pooled out-of-fold predictions.

### The 8 strategy features — each one tied to a claim in the spine

| feature | what it is | which argument it encodes |
|---|---|---|
| `previous_trial_reward` | previous trial's reward (0 / 5) | **Arg 3** — the reward update |
| `previous_trial_time_waited` | previous wait | AR(1) / regression-to-the-median |
| `bg_length` | this trial's background | **Arg 2** — where cue_off is |
| `previous_trial_num_consumption_lick` | previous consumption-lick count | anchor-distance proxy (omission → fewer licks) |
| `reward_rate_past_5min_in_block` | rewards in the 300 s strictly before this trial's start | slow reward context |
| `trial_fraction_in_session` | position within the session | satiety / drift → **Arg 4** |
| `time_waited_rolling_mean_5` | mean wait over trials n−5…n−1 (shifted) | the drifting interval setpoint μ |
| `unrewarded_streak` | consecutive-unrewarded run (shifted) | reward history beyond one trial |

### Proposed panels

**RF-1 — the model ladder (the ceiling argument).** Per-mouse R², four models, all mice shown:

| | AR baseline | strategy-linear | **strategy-RF (8 feats)** | kitchen-sink RF (31 feats) |
|---|---|---|---|---|
| Long (17) | 0.092 | 0.241 | **0.294** | 0.326 |
| Short (14) | 0.014 | 0.111 | **0.149** | 0.191 |
| ratio of ceiling | **21%** | **69%** | **86%** | 100% |

**The claim: 8 named strategy features recover 86% of what an unconstrained forest with 31 features can
extract.** So the RF's accuracy *is* the strategy — not hidden complexity we failed to name. This is a
*relative* claim; absolute R² is modest because continuous wait is genuinely noisy.

**RF-2 — the model is at its ceiling (we are not underfitting).** `rf_model_adequacy.csv`: kitchen-RF
**0.258** vs a bigger RF **0.255** vs gradient boosting **0.229** (medians). More capacity and a
different algorithm both fail to beat it. This pre-empts "your RF is just badly tuned."

**RF-3 — reward history is necessary, in 31/31 mice.** From `task5_model_per_mouse.csv` (all sessions,
same held-out-session CV). Adding previous reward (1–3 back) to an AR(1) baseline improves held-out
performance in **every single mouse**:
- direction AUC: baseline 0.78 / 0.76 → Δ **+0.014 (Short, 14/14)**, **+0.025 (Long, 17/17)**
- log-wait R²: baseline 0.036 / 0.101 → Δ **+0.043 / +0.057**, all 31 mice ↑

**The unanimity is the result, not the p-value** (Wilcoxon hits its floor because every mouse moves the
same way). And be honest about size: most predictable structure in "direction" is
regression-to-the-median; reward history is a **small but perfectly reliable** increment.

**RF-4 — where the predictability lives (bracketed, two importance methods).** The build brief forbids
impurity importance (biased toward continuous/high-cardinality features, splits credit across correlated
features). We have two **held-out permutation** measures that bracket the truth — the *conservative*
grouped permutation (`rf_logo_importance.csv`) and the *generous* marginal ΔR² (`rf_marginal_importance.csv`):

| block | grouped permutation (l / s) | marginal ΔR² (l / s) |
|---|---|---|
| recent wait | 0.285 / 0.147 | 0.162 / 0.114 |
| **background** | 0.098 / 0.119 | **0.165 / 0.120** |
| **reward history** | 0.013 / 0.029 | **0.098 / 0.070** |
| reward rate | 0.015 / 0.013 | 0.064 / 0.030 |
| session position | 0.026 / 0.025 | 0.043 / 0.013 |

Showing both, and saying why they differ (correlated features), is more honest and more convincing than
either alone.

**RF-5 — the policy is shared across mice, not idiosyncratic.** `rf_loso.csv`: **leave-one-mouse-out**,
trained on the *other* mice in the same group, held-out R² = **0.322 (Long) / 0.176 (Short)** versus
within-mouse **0.336 / 0.181**. Predicting a mouse the model has *never seen* costs almost nothing. This
is a genuinely strong panel and it is currently unused anywhere.

**RF-6 — the direction of each effect** (`rf_strategy_coefs.csv`, standardized Ridge coefficients). Most
useful line: **`previous_trial_reward` is negative (−0.140 Long / −0.202 Short)** — a reward *shortens*
the next wait, which is the same asymmetry Arg 3 reports, recovered independently by the model.

### 🔧 Two real bugs to fix before this figure is built

1. **`trial_fraction_in_session` is an oracle feature.** It is computed as
   `(session_trial_num + 1) / len(trials)` — **the denominator is the session's total trial count, which
   is not knowable until the session ends.** It is not a same-trial-outcome leak (GroupKFold holds out
   whole sessions, so it doesn't leak *across* folds), but it is **not knowable before the mouse licks**,
   and the mouse's own waits partly determine how many trials fit in a session. It carries real weight:
   permutation ΔR² 0.029 / 0.022 and the **3rd-largest** Ridge coefficient (+0.158 Long). **Replace it
   with `session_trial_num` or raw elapsed time**, and re-run. If the numbers barely move, say so and the
   panel is bulletproof.
2. **`KITCHEN` contains duplicate entries** (`time_waited_rolling_mean_5` and `unrewarded_streak` each
   appear twice — once in `STRATEGY`, once in the appended block; 33 entries, 31 unique). In
   `rf_importance.py:145`, `col_idx = {f: i for i, f in enumerate(feats)}` maps each name to **only its
   last** column index — so permuting the `recent_wait` block shuffles column 24 but **leaves the
   identical column 6 intact**, and the same for `unrewarded_streak` in `reward_history`. **Both blocks'
   importances in `rf_logo_importance.csv` are therefore UNDER-estimated** — and `reward_history` is the
   block the paper's argument cares about most, so **fixing this should help us.** (`rf_model_adequacy.py`
   already de-duplicates with `dict.fromkeys(KITCHEN)`; `rf_bridge.py` and `rf_importance.py` do not. R²
   is unaffected by a duplicated column, so `rf_bridge.csv` is fine.)

Minor: `rf_bridge` computes lags on the **miss-inclusive** sequence and only then drops misses, so the
60 s miss cap can enter the AR term. `task5_history_dependence.py` drops misses *first* and re-derives
lags. Worth harmonizing.

---

# The GLM-HMM walkthrough (for the thesis committee)

A methods block, probably a supplementary figure plus a slide sequence.

**W-1 — What the model is.** A Gaussian GLM-HMM (`analysis/fig2/glmhmm.py`, self-implemented — numpy /
scipy / sklearn only, no `ssm`/`dynamax`). Each latent state has (i) its own **linear GLM** mapping
pre-decision inputs → the mean of z-scored log(wait), (ii) its own σ, and (iii) Markov transitions
between states. Fit by EM, best of multiple restarts. Schematic: inputs → per-state GLM → emission;
states connected by a transition matrix.

**W-2 — Engine validation.** Recovered from synthetic 2-state data: **state recovery 0.92, weight
correlation 0.999, transition matrix recovered exactly.** (`python glmhmm.py` reproduces this.) Show it —
a self-implemented model needs a recovery check on the slide before anyone will trust the fits.

**W-3 — Inputs and sequence unit.** 7 strictly pre-decision inputs: `log_prev_wait`, `prev_rew1/2/3`,
`roll_rr`, `bg_length`, within-session index. **Sequence = one block** (`mouse × dir × block_num`),
because block boundaries are ~1.7 h recording gaps and the latent state must not carry across them.

**W-4 — Model selection.** Held-out CV log-likelihood (whole sessions held out) *and* reproducibility
(ARI across random inits), both as a function of K. Both favour K=3 (§4.3). Also show the **1-state GLM**
baseline (−1.312) so the audience can see the states earn their keep (K=3 adds +0.087 over it).

**W-5 — Example session.** One mouse, one session: the wait time-course with the **posterior state
probability** underneath. This is the panel that makes the model concrete and shows the states are sticky
regimes (Viterbi stickiness 0.87 vs 0.43 chance), not flicker.

**W-6 — State profiles and identities** (the table in §4.4), with per-mouse consistency counts.

**W-7 — The falsifier, and the weights.** §4.5. Report the falsifier as declared (it trips on
reward-history weights), say why that statistic was poorly chosen, then show the per-state weight table:
the cue-aiming state's wait is driven by the **background** and carries **nothing** over from the previous
wait, while the timed states are strongly autocorrelated (p = 2.5e-11). **This is the slide where the two
programs appear in the model's own parameters** — it is the strongest GLM-HMM panel we have.

---

## Open questions for Rebekah

1. ~~**[4.5]** Read `k3_alltrials_weights.csv` to test the Reading-B prediction.~~ **DONE 2026-07-13 —
   confirmed, and it is now the strongest Reading-B evidence in the figure.** See §4.5. Two follow-ons:
   **retire the inverted-U claim from `behavior_summary.md`** (wrong model), and decide how to handle the
   state-0 floor-effect caveat.
2. **[3.6]** Reinstate the additive-vs-multiplicative (clock-speed) panel? The v2 brief cut it as
   "fragile," but the good→good version is stronger than what the brief was reacting to.
3. **[RF bugs]** Fix `trial_fraction_in_session` and the `KITCHEN` duplicates and re-run? Roughly a day,
   and it makes the RF block unattackable.
4. **[Arg 1]** The generative model does **not** implement Reading B — `M_full` is a one-program
   (anticipation-only) model and `M_cueoff` is a Program-2-only model; neither mixes them. Do we (a) state
   this limitation plainly, or (b) build the two-program simulator? A committee member who reads the code
   will ask.
5. **[Panel A]** Group-difference / context panel — Fig 1 or Fig 2? It overlaps Fig 1's.
6. **[§5]** Is "why Short undershoots for real" a figure beat, or discussion prose?
