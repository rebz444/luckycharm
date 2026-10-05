# Behavior summary v2 — Figures 1 & 2 (consolidated)

**Written 2026-08-01.** A single current record of the behavioral findings, replacing the scattered
set. Nothing here was newly computed — this reconciles the existing documents and resolves the places
where they contradict each other.

### Source precedence

When documents disagree, the later one wins. Precedence, highest first:

| rank | source | date | scope |
|---|---|---|---|
| 1 | `analysis/fig2_v4/NOTES.md` | 07-13 02:53 | Fig 2 panel-level verdicts (GLM-HMM, Argument 2) |
| 2 | `figure2_v4_spine.md` | 07-13 00:42 | Fig 2 argument spine (all arguments) |
| 3 | `glm-hmm_summary.md` | 07-10 | GLM-HMM methods |
| 4 | `behavior_summary.md` | 06-26 | **Figure 1 (still current)** + Figure 2 (superseded) |

**Superseded in full:** `behavior_summary.md` Figure-2 half (from `# Behavior summary — Figure 2`
onward), `behavior_strategy.md`, `figure2_v2_build_brief.md`, `figure2_v3.md` (its *tests* remain
valid and are cited; its framing does not).

**Status tags:** CONFIRMED / PROVISIONAL / NEGATIVE / OPEN. **[NOTES]** marks a claim where
`analysis/fig2_v4/NOTES.md` overrides the spine.

---

## Data and conventions

Data: `/Users/rebekahzhang/data/behavior_data/exp2/trials_cleaned.csv` (one row per trial) +
`sessions_cleaned.csv`. **31 mice**, cleaned in `6_data_cleaning` (mice with <10 sessions removed;
outliers RZ038, RZ049 removed): **Short BG `s` = 14 mice, Long BG `l` = 17 mice; 593,721 trials.**

**Non-negotiable conventions:**

- **The mouse is the unit of evidence.** Per-mouse statistic → aggregate/test across mice. Never
  pooled-trial for a statistic (pooling inflates n and fakes significance).
- **No expert/novice criterion exists in this project.** Where "trained behavior" is needed we use each
  mouse's **last 1/3 of sessions** (`C.late_sessions`) as the proxy. Neural data is collected late, so
  this is also the neural-relevant window.
- **Miss trials:** kept and counted at the **60 s cap** in Figure 1; **excluded** from the Figure-2
  wait decomposition (≈0.95% of trials; the cap spike would fake a second mode).
- **Cross-validation holds out whole sessions** (`GroupKFold` on `dir`), never random rows — the trial
  sequence is serially autocorrelated.
- Wait-time work is done in **natural-log** space.

**Task mechanics that the analyses depend on:**

- Reward probability `p(t) = 0.9·(1 − e^(−t/3))` — **identical for both groups**. Only the background
  differs. Reward `R = 5`, consumption window `t_c = 3 s`.
- `bg_drawn`, the required un-licked interval, is drawn fresh each trial from Uniform(±20% of group
  mean): Short {0.8…1.2 s}, Long {4.0…6.0 s}, and is **uncued**.
- **Every background lick restarts the timer**, re-running the *same* `bg_drawn` from that lick
  (verified: `nunique(time_bg) == 1` on every restart trial). So
  **`scheduled_cue_off = last_bg_lick + bg_drawn`**, exact to 0.3 ms.
- Consumption is hard-coded **3.000 s** (SD 12 ms) and the ITI is ~35 µs, so
  **`cue_on(n) = decision_lick(n−1) + 3.000 s`, always.**

---
---

# FIGURE 1 — a novel task, and mice learn it

Code: `analysis/fig1/`. Figures: `figures/fig1/`. **All CONFIRMED.**

Figure 1's job is to set up a puzzle: mice acquire competent, context-adapted behavior, **yet both
groups settle below the reward-rate optimum.** Figure 2 answers what strategy produces that.

## 1.1 Task characterization — CONFIRMED

Numerical argmax of `rate(t) = p(t)·R / (t_bg + t + t_c)` on a 200,001-point grid:
**Short 3.859 s, Long 5.027 s** (|err| < 0.004 s vs expected).

Empirical, last 1/3 of sessions, per-mouse means then averaged, misses at the 60 s cap:

| | empirical | optimum | undershoot |
|---|---|---|---|
| Short (n=14) | **2.13 ± 0.20 s** | 3.86 s | **−1.72 s** |
| Long (n=17) | **4.44 ± 0.44 s** | 5.03 s | **−0.58 s** |

## 1.2 Learning curves — CONFIRMED

Primary statistic: **per-group log(session) LMM** — `metric ~ log1p(session)`, mouse random intercept +
slope, each group fit separately so each uses its own variance (`task2_stats.py`).

| metric | Short | Long |
|---|---|---|
| **Reward rate** | ↑ p = 1e-3 | ↑ p = 3e-7 |
| **Miss-trial rate** | ↓ p = 0.03 | ↓ p = 7e-3 |
| CV of wait | ↓ p = 3e-3 | n.s. |
| BG-violation rate | n.s. (p = 0.09) | ↓ p = 2e-6 |
| Median wait | n.s. | n.s. |
| Fraction rewarded | n.s. | n.s. |

**Both groups increase reward rate and reduce misses. Short additionally sharpens timing precision
(CV ↓); Long additionally suppresses background licking.** Different variants, different learning
signatures — but both learn.

Honest notes: Short's BG-violation effect is real but modest and front-loaded (2.0 → 1.6, 11/14 mice
↓) — significant by early/late contrast and under random-intercept-only, but only trend-level under
the maximal model. Median wait and fraction rewarded are genuinely flat.

## 1.3 Group difference — CONFIRMED

With an **identical reward function**, the two groups wait significantly different amounts. Per-mouse
means, Mann-Whitney on the per-mouse values:

| window | Short (n=14) | Long (n=17) | Mann-Whitney |
|---|---|---|---|
| **Late (last 1/3)** | 2.13 ± 0.20 s | 4.44 ± 0.44 s | U = 12, **p = 2.4e-5** |
| All sessions | 2.18 ± 0.21 s | 4.48 ± 0.38 s | U = 9, **p = 1.4e-5** |

The gap is present from the first sessions and stable throughout — a group property, not a
learning artifact. The groups separate at the animal level (only ~1–2 mice overlap). Corroborated by
the trial-level LMEM in `7_LMEM.ipynb` controlling for the learning trajectory.

## 1.4 The hinge into Figure 2

Mice learn, adapt to context, and still undershoot. **The undershoot is not a failure to learn.**
That is the puzzle Figure 2 exists to solve.

---
---

# FIGURE 2 — what strategy are they actually running?

Code: `analysis/fig2/`, `analysis/fig2_v4/`. The framing is **Reading B: two programs.**

## The spine in one paragraph

Mice do not solve this as a reward-maximization problem — both groups settle below their reward-rate
optimum, and a rate-optimal agent is decisively rejected by model comparison. Instead the task supports
**two interleaved programs**. **Program 1 (anticipation):** predict when the background will end and
lick there, re-timing an interval from each of the mouse's own licks; because any lick before cue_off
restarts the background, this program is largely *invisible* in the wait distribution and shows up as
restarts. **Program 2 (timing):** once the background has ended, time a further interval from cue_off
before committing, and that interval is causally tuned by the previous trial's reward outcome. A
GLM-HMM recovers trial modes corresponding to them plus a satiety mode. The observed mean wait is a
mixture of both, which is why it undershoots.

> ⚠️ **[NOTES] The one open framing decision.** After building every Argument-2 panel, the verdict is
> **"LONG anticipates cue_off; SHORT does not."** Program 1 as described is a Long phenomenon. Short's
> background licks stall mid-interval and its commitment lick looks like a **reaction** to cue_off
> (+0.10 s), not a timed interval past it. This is unanimous across three independent measures and is
> **awaiting Rebekah's call** before the spine is rewritten. Everything below is written with the
> dissociation in place.

---

## Argument 1 — mice do not follow a reward-maximization strategy

### 1.1 Both groups settle below the optimum — CONFIRMED
See Fig 1 §1.1. On its own this is weak (a reviewer says "noisy mice", or attacks the assumed R and
t_c). 1.2 and 1.3 carry the argument.

### 1.2 A rate-optimal agent is rejected — CONFIRMED

`analysis/fig2/generative_model.py`: a per-mouse behavioral simulator, fit by ABC on training sessions,
evaluated on held-out sessions. The core of `M_full` is the **re-timing mechanic**:

```
repeat:
    g ~ μ · exp(N(0, w²))
    if g > bg:  break         # lands after cue_off -> THIS is the wait
    else:       restart       # lands inside the background -> background restarts
time_waited = g* − bg
```

Free parameters: μ (base interval), w (log-SD, Weber-like), p_react (weight on a reactive exponential
RT), upd (post-omission multiplicative lengthening of μ). `M_optimal` pins μ at the rate optimum.

Held-out per-trial log-likelihood (nats/trial, log-wait scale):

| | Long (n=17) | Short (n=14) |
|---|---|---|
| M_full | −1.619 | −1.479 |
| M_cueoff | −1.605 | −1.478 |
| **M_optimal** | **−2.004** | **−1.945** |

`M_optimal` is beaten by **0.39 / 0.47 nats/trial**, **30/31 mice** favour `M_full`, it structurally
cannot undershoot, and it predicts a restart rate of **0.00** against a real **0.47**.

### ⚠️ 1.2b What the generative model does NOT show — state this before a reviewer does

1. **`M_cueoff` is not beaten on likelihood — it slightly wins** (−1.605 vs −1.619 Long), and only
   **16/31 mice** favour `M_full`. What kills it is *entirely* the unfitted structural predictions:
   restart rate 0.00 vs a real 0.47, and a wait-vs-`bg_drawn` slope of −0.03 vs a real −0.25. That is
   a **structural** argument, not a likelihood argument. Present it that way.
2. **Two "predictions" are actually fits.** The reactive fraction is one of the 7 ABC summary
   statistics, so it cannot be evidence. And `upd` is grid-searched to match each mouse's real
   AR-omission coefficient, so "+1325 ms vs a real +1322 ms" is a fit by construction. The inferential
   content is only that a one-parameter multiplicative update *can* reach the empirical value
   (upd ≈ 0.29 Long / 0.37 Short).
3. **`M_noreact` is a no-op ablation** — identical likelihood to `M_full`, and it does not even lose
   the reactive fraction, because the re-timing mechanic already generates arbitrarily short waits.
   **It does not support a separate reactive program.** Only `M_noupd` works.

Also own: `M_full` reproduces **Long**'s restart rate (0.397 vs 0.469) but badly misses **Short**
(0.123 vs 0.467); the ABC uses one seed for every mouse, so it is a fixed 600-point grid search with no
uncertainty; and the structural statistics are computed on the **full** dataset, not test-only.

### 1.3 Only a *rate* objective can explain the group difference — CONFIRMED (structural)

`inverse_optimal.py` inverts three one-parameter objectives on each mouse's **deliberate** mean wait
(≥0.5 s: Short 2.50 s, Long 4.01 s, Mann-Whitney p = 9.2e-5):

| objective | rule | fitted (S / L) |
|---|---|---|
| reward-probability target | stop when `p(t) = θ` | 0.50 / 0.65 |
| linear time cost | max `p(t)·R − κ·(t_bg + t + t_c)` | 0.67 / 0.42 |
| **rate w/ subjective overhead** | max `p(t) / (α·(t_bg + t_c) + t)` | **0.39 / 0.67** |

**The rejection is a structural identification argument, and that is its strength.** `p(t)` and `p′(t)`
**contain no `t_bg`**, so under objectives 1 and 2 a shared parameter implies the *same* wait for both
groups — both predict **3.05 s for Short and Long**. Empirically the groups wait **2.50 vs 4.01 s**.
**The group difference alone falsifies both, by construction.** Only the ratio objective puts `t_bg` in
the denominator where it cannot cancel. A single global **α = 0.473** reproduces both groups
(predicted 2.84 / 3.78 s). **α = 1 is exactly rate-optimal**, so α < 1 is quantified impatience.

⚠️ No formal test of model 3 against 1/2 with matched df — the argument is structural. Per-mouse α is
noisy in Long (SD 0.57; two mice come out supra-optimal), so the **global** α is the headline.

### 1.4 The undershoot is cheap — CONFIRMED

The realized policy attains only ~67% of maximum reward rate, but almost all of that loss is
trial-to-trial *variability*, not the mean. The rate function is **flat near its peak**: at the mean
wait, Short is at **85%** of max and Long at **93%** (95%-of-max band = [3.35, 7.47] s). This defuses
"why would a well-trained animal be so suboptimal?"

---

## Argument 2 — anticipation of cue_off — ⚠️ REFRAMED

> **[NOTES] Headline after building every panel: LONG anticipates cue_off. SHORT does not.**
> The dissociation is unanimous and appears in three independent measures. Argument 2 as originally
> written is true of Long and false of Short, and two of its five supports do not survive at all.

### 2.1 First lick lands at the background duration — ❌ NEGATIVE, CUT IT

**It is a tautology.** `good_trial` is *defined* as "no background licks" = no lick before cue_off, so
the good/bad split cuts the first-lick distribution exactly at cue_off. With ~50% good trials the
pooled median **must** land at the background:

| | frac good | median GOOD | median BAD | pooled median | background |
|---|---|---|---|---|---|
| Short | 52% | 2.31 s | 0.29 s | **1.11 s** | 1.0 s |
| Long | 55% | 7.05 s | 1.45 s | **5.38 s** | 5.0 s |

Neither sub-population is anywhere near the background. "Median first lick ≈ bg" is a restatement of
"the restart rate is ≈50%". Keep only as a control panel showing the artifact, or cut.

### 2.2 The phase density rises toward cue_off — in Long — ✅ CONFIRMED (money panel)

Per-cycle **phase = (time since previous lick) / `bg_drawn`**; **phase 1 IS cue_off** by construction,
so this is the only axis on which Short and Long are comparable. (Censoring note: a lick surviving a
full `bg_drawn` *becomes* cue_off and is never recorded as a restart.)

**Long:** spillover spike below phase 0.2, a dip, then a clean **rise toward cue_off**, with the
after-omission curve visibly above the after-reward curve across the late region.
**Short:** spillover spike, a broad bump at phase ≈0.3, then a slow **decline** toward cue_off; the two
outcome curves nearly overlap.

**The non-circular test — does the density RISE toward cue_off?** (per-mouse slope on non-spillover
restarts, so it cannot be an artifact of the late filter):
**Long 15/17 mice rising (p = 2.1e-4). Short 0/14 (all declining, p = 1.2e-4). Between p = 4.5e-6.**

Outcome modulation of the late fraction (phase > 0.6, per-mouse median):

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
| Short | 26.7% | 28.8% (**no modulation**) |

Long's modulation replicates Test 1a exactly (24% → 48%, p = 1.5e-5).

### 2.3 Within-trial homing — ✅ CONFIRMED

Rank successive restart attempts (bout onsets, `BOUT_GAP = 0.25 s`) and regress each mouse's mean phase
on rank. **Short homes: phase 0.37 → 0.66. Long does not.**

| | Short | Long | between |
|---|---|---|---|
| native windows (S 1–6, L 1–12) | **14/14 +ve, p = 1.2e-4** | 4/17 +ve, p = 0.013 | **p = 2.6e-6** |
| **matched window (both 1–6)** | **14/14 +ve, p = 1.2e-4** | 10/17 +ve, **p = 0.82** | **p = 9.6e-6** |

**Say: "Short homes (p ≈ 1e-4); Long is flat (p = 0.82); the groups differ (p ≈ 1e-5)."** That is
immune to a "you compared different rank ranges" objection. **Do not say "Long declines."**

⚠️ Neither group's *mean* phase reaches cue_off within these attempts (Short tops out at ~0.66). Long's
*final* approach does reach it (phase 0.94) but that lick is often at rank > 6, so the mean over all
attempts is dragged down by short burst-restarts. Different statistics, different pictures; both true.

### 2.4 The aim distribution — ⚠️ peak is window-confounded; use 2.2's slope test

Three populations on one cue_off-relative axis (**not pooled** — under Reading B restarts and the
decision lick are different programs):

| | spillover peak | restart licks | decision lick |
|---|---|---|---|
| **Long** | −4.5 s | **−0.10 s** (phase **0.94**) | **+0.80 s** |
| **Short** | −0.9 s | **−0.60 s** (phase **0.40**) | **+0.10 s** |

**Long anticipates cue_off** — restarts climb to the boundary and peak on it, then the decision lick
times a genuine interval past it. **Short does not** — restarts stall mid-background, and +0.10 s is a
reaction-time latency, not a timed interval.

**Why the spine's "both groups peak at cue_off" was wrong.** Two choices pushed the same way: (1) the
`phase > 0.6` filter **defines the window the peak must live in** — (−0.4, 0) s for Short but (−2.0, 0) s
for Long, a five-fold difference; (2) pooling restart licks with decision licks let Short's *reactive*
mass dominate — which is also a Reading-**A** move. **The `phase > 0.6` filter is still right for
COUNTING** (late fraction Short 28.3% vs Long 37.4%, p = 0.0074, and the outcome modulation above) —
just not for locating peaks.

This **resolves a contradiction already in the spine**: Test 1a and Test 1d disagreed. **1a was right.**
It also makes 2.3 fit — Short homes 0.37 → 0.66 but never reaches 1, consistent with an aggregate peak
at phase 0.40; Long doesn't home because it is already at 0.94.

### 2.5 Re-timing vs elapsed-time integration — ⚠️ HALF SURVIVES

Median inter-bout interval by restart rank (`BOUT_GAP = 0.25 s`):

- **What holds:** the interval does **not shrink** across successive attempts (Short 0.48 → 0.77 s;
  Long 0.73 → 1.48 → 1.09 s). An animal *integrating elapsed trial time* would tolerate less and less
  as the trial dragged on. **The integration account is refuted.**
- **What does not:** the intervals are **nowhere near the background duration**, especially Long
  (~1–1.5 s against a 5 s background). So the mouse is **not** "re-timing an interval ≈ bg from each
  lick." The spine's larger numbers (Short ~1.0, Long ~2.6→3.3 s) came from `cueoff_prediction.py`
  using **BOUT_GAP = 0.5 s** — a bigger gap merges more licks per bout and inflates the interval.
  **The claim is bout-gap-dependent; don't lean on it.** (The *last* restart in Long does hold ~4.7 s.)

### 2.6 What the near-zero phase mode is — CONFIRMED

`reward_spillover.py` / `consumption_spillover.py`: **consummatory carry-over** from the previous
trial. After a reward the first background lick lands at phase **0.045** vs **0.365** after an omission
(p < 1e-5), and **32–49%** of post-reward background licks are literally the *same continuous lick
bout* as the previous trial's consumption (the fixed 3 s window truncates the bout). This is also why
`P(bad trial | previous reward)` is so much higher (0.61 vs 0.39 Short; 0.67 vs 0.33 Long). Its job is
to stop anyone claiming the late rise is an artifact of a lumpy lick distribution — the two modes have
different origins and different outcome signatures.

---

## Argument 3 — past cue_off, mice time an interval, and reward outcome tunes it

### 3.1 The confound every reward-history analysis must beat

`p(reward | T) = 0.9(1 − e^(−T/3))` is **monotonically increasing in the wait**. Therefore:

> **Omission trials are systematically preceded by SHORT waits; rewarded trials by LONG ones.**

Any mean-reverting process then manufactures "omission → longer next wait" **with zero learning**.
Under a null AR(1) with no update, raw `ΔT` after an omission equals `δ(1 − b) > 0` — purely spurious.

### 3.2 The AR-controlled omission coefficient — CONFIRMED (the causal estimate)

Fit **per mouse**: `w(n+1) = a + b·w(n) + c·1[omission on trial n] + ε`.

**Why `c` is causal:** conditional on `T(n)`, the reward outcome is an **exact Bernoulli coin flip with
a known probability that depends on `T(n)` and nothing else** — a designed, experimenter-controlled
randomization. Conditioning on `T(n)` restores exact conditional randomization **by construction of the
task**, not by assumption. Under the null, `c = 0` exactly.

**Trial filter — "clean good→good pairs":** (i) immediately consecutive by `session_trial_num`,
(ii) same session *and* block, (iii) neither a miss, (iv) **zero background licks on either trial** —
precisely the set where the restart mechanic did not fire, so surviving modulation belongs to
Program 2. Yield **66k of 203k pairs (32.5%)**.

| | all pairs | **clean good→good** |
|---|---|---|
| **Short** | +665 ms (p = 0.001, 12/14) | **+740 ms** (p = 0.002, 11/14 mice) |
| **Long** | +1287 ms (p = 0.0002, 16/17) | **+1426 ms** (p = 0.008, 14/17 mice) |

**The effect gets bigger on the clean filter, not smaller.**

*Own it:* the control for `T(n)` is **linear**, whereas `p(reward | T)` is exponentially saturating. A
spline or matched design would tighten it.

### 3.3 Why this beats the R2M correction

R2M "method A" computes `excess_ΔT = T(n+1) − m_local`; the `T(n)` terms **cancel exactly**, which
hard-codes the shrinkage at complete reversion, i.e. implicitly pins `b = 0`. The real shrinkage is
partial.

| | bias under the null (AR(1), no learning) |
|---|---|
| raw ΔT | `+δ(1 − b) > 0` → biased **toward** the effect |
| R2M-corrected ΔT | `≈ −bδ < 0` → biased **against** it (conservative) |
| **AR-controlled `c`** | **= 0 exactly** → unbiased, and causal |

R2M is also computed **per trial** (Wilcoxon over ~10⁵ non-independent trials); the AR coefficient is
**per mouse** — the correct unit. **Keep the R2M result** (Short +319 ms, 12/14, p = 8.5e-4; Long
+818 ms, 16/17, p = 3.1e-5) as a model-free convergent readout, but **lead with the AR coefficient.**

### 3.4 It is a genuine interval update, not a displaced starting point — CONFIRMED

`anchor_distance_control.py` kills the alternative that the mouse times a fixed interval `T` from its
**last consumption lick**: after an omission it stops licking earlier, so its anchor sits ~1.2 s
further back, and `time_waited = T − (cue_off − last_consumption_lick)` would produce "omission →
longer wait" as a change of reference frame.

**The test is decisive because the artifact predicts the WRONG SIGN.** With a fixed `T`, a *larger*
anchor-to-cue_off distance implies a **shorter** cue_off-referenced wait. We observe a **longer** one.
Anchor displacement is *suppressing* the effect, not creating it.

| | cue_off frame | anchor-controlled | **anchor frame (T itself)** |
|---|---|---|---|
| **Short** | +676 ms (11/14) | +518 ms (12/14) | **+1954 ms (14/14, p = 1.2e-4)** |
| **Long** | +1681 ms (15/17) | +1654 ms (15/17) | **+3010 ms (15/17, p = 7.6e-5)** |

⚠️ Lead with the **sign-reversal** argument, not mediation — the mediation test here is the informal
does-the-coefficient-move version with no bootstrap on the indirect path.

### 3.5 The reward update is necessary — CONFIRMED

`M_noupd` (upd = 0, not refit) gives a simulated omission coefficient of **−2.3 ms (Long) / −15.1 ms
(Short)** against a real +1322 / +683 ms. Removing the update doesn't degrade the effect — it
**abolishes** it. ⚠️ Since `upd` was fitted to the real coefficient, this shows **necessity, not
predictive accuracy**.

### 3.6 Additive in Short, multiplicative in Long — PROVISIONAL

Out-of-sample (session-blocked 5-fold GroupKFold), additive vs multiplicative, both scored in seconds
with the lognormal bias correction. On clean good→good pairs: **Short additive** (ΔRMSE −0.040 s,
n.s. p = 0.10); **Long multiplicative / clock-speed-like** (ΔRMSE **+0.095 s, p = 0.007, 12/17 mice**).
The multiplicative signature survives in the anchor frame (γ = +0.322, **17/17 mice**, p = 1.5e-5), so
it is not a frame artifact. *(The v2 brief cut this as "fragile"; the good→good version is stronger
than what the brief reacted to. Reinstatement is OPEN.)*

---

## Argument 3b — the predictive model (RF)

**Canonical code:** `analysis/fig2/rf_bridge.py` + `rf_importance.py` (+ `rf_bridge_sensitivity.py`,
`rf_model_adequacy.py`). **Never** `train_models_by_group.py` / `train_models_simple.py` — those use a
**random row-wise 80/20 split** on a serially-autocorrelated trial sequence, so
`previous_trial_time_waited` on trial n+1 *is* trial n's held-out target, verbatim. They also report
impurity importance, which the build brief forbids.

**Setup:** per mouse, last 1/3 of sessions, misses dropped, ≥400 trials. Target = **log(time_waited)**
floored at 0.05 s. CV = `GroupKFold` on `dir`. Metric = R² on pooled out-of-fold predictions.

**RF-1 — the ladder (the ceiling argument):**

| | AR baseline | strategy-linear | **strategy-RF (8 feats)** | kitchen-sink RF (31 feats) |
|---|---|---|---|---|
| Long (17) | 0.092 | 0.241 | **0.294** | 0.326 |
| Short (14) | 0.014 | 0.111 | **0.149** | 0.191 |
| ratio of ceiling | 21% | 69% | **86%** | 100% |

**8 named strategy features recover 86% of what an unconstrained 31-feature forest extracts** — the
RF's accuracy *is* the strategy, not hidden complexity we failed to name. A *relative* claim; absolute
R² is modest because continuous wait is genuinely noisy.

**RF-2 — not underfitting:** kitchen-RF 0.258 vs a bigger RF 0.255 vs gradient boosting 0.229
(medians). More capacity and a different algorithm both fail to beat it.

**RF-3 — reward history is necessary in 31/31 mice.** Adding previous reward (1–3 back) to an AR(1)
baseline improves held-out performance in **every mouse**: direction AUC +0.014 (Short, 14/14) /
+0.025 (Long, 17/17); log-wait R² +0.043 / +0.057. **The unanimity is the result, not the p-value.**
Be honest about size — most predictable structure in "direction" is regression-to-the-median; reward
history is a **small but perfectly reliable** increment.

**RF-4 — where predictability lives** (two held-out permutation measures bracketing the truth):

| block | grouped permutation (l / s) | marginal ΔR² (l / s) |
|---|---|---|
| recent wait | 0.285 / 0.147 | 0.162 / 0.114 |
| **background** | 0.098 / 0.119 | **0.165 / 0.120** |
| **reward history** | 0.013 / 0.029 | **0.098 / 0.070** |
| reward rate | 0.015 / 0.013 | 0.064 / 0.030 |
| session position | 0.026 / 0.025 | 0.043 / 0.013 |

**RF-5 — the policy is shared across mice.** Leave-one-mouse-out, trained on the *other* mice in the
group: held-out R² **0.322 (Long) / 0.176 (Short)** vs within-mouse 0.336 / 0.181. Predicting a mouse
the model has **never seen** costs almost nothing.

**RF-6 — direction of effects:** `previous_trial_reward` is **negative** (−0.140 Long / −0.202 Short) —
a reward *shortens* the next wait, the same asymmetry Argument 3 reports, recovered independently.

### 🔧 Two bugs to fix before this block is built

1. **`trial_fraction_in_session` is an oracle feature** — `(session_trial_num + 1) / len(trials)`, and
   the denominator is not knowable until the session ends. Not a cross-fold leak (whole sessions are
   held out) but **not knowable before the mouse licks**, and the mouse's own waits partly determine how
   many trials fit. It carries real weight (permutation ΔR² 0.029 / 0.022; 3rd-largest Ridge
   coefficient). **Replace with `session_trial_num` or raw elapsed time and re-run.**
2. **`KITCHEN` contains duplicate entries** (`time_waited_rolling_mean_5`, `unrewarded_streak` each
   appear twice; 33 entries, 31 unique). In `rf_importance.py:145`,
   `col_idx = {f: i for i, f in enumerate(feats)}` maps each name to **only its last** column, so
   permuting a block leaves the duplicate column intact. **Both `recent_wait` and `reward_history`
   importances are UNDER-estimated** — and reward_history is the block the argument cares about most,
   so **fixing this should help.** R² is unaffected, so `rf_bridge.csv` is fine.

Minor: `rf_bridge` computes lags on the **miss-inclusive** sequence and only then drops misses, so the
60 s cap can enter the AR term. `task5_history_dependence.py` drops misses first. Worth harmonizing.

---

## Argument 4 — mice occupy distinct timing modes

### 4.1 The wait distribution is genuinely multimodal — CONFIRMED

**Hartigan dip test** per mouse on log(wait): non-unimodal in **Short 14/14** and **Long 16/17**.

- **Filter dependence, stated honestly:** restricting to `good_trial` leaves Short robustly multimodal
  (14/14) but **collapses Long toward unimodal** (3/17 on last-1/3) — a chunk of Long's second mode
  *is* the restart trials. **Under Reading B this is expected**: restart trials are exactly where
  Program 1 is visible.
- **Power control:** the early→late drop in multimodality is a **sample-size artifact**, not a training
  effect (matched-n tertiles: Short 12/14 → 11/14; Long 9/17 → 8/17; reactive fraction flat 0.217 →
  0.218, p = 0.81).
- A **reactive component** sits at **0.3–0.6 s carrying ~21% of trials in both groups**.

⚠️ Component *counts* are not claimed — BIC over-splits at n ≈ 6–19k trials/mouse. **The dip test is the
load-bearing modality result**; the mixture is descriptive.

### 4.2 The modes and the undershoot

| | slow/timed mode | optimum | reaches it? |
|---|---|---|---|
| **Long** | **5.13 s** | 5.03 s | **yes** (+0.10 s, p = 0.75; 8/17 mice) → the mean's undershoot is a **mixture artifact** |
| **Short** | **2.1 s** | 3.86 s | **no** (3/14 mice) → Short's undershoot is **real** |

### 4.3 How many states — [NOTES] REVISED

| | held-out CV log-lik | 
|---|---|
| null (marginal) | −1.419 |
| 1-state GLM | −1.312 |
| K = 2 | −1.261 |
| **K = 3** | **−1.225**, positive in **30/31 mice** |

**[NOTES] The reproducibility (ARI) story is group-split, not pooled.** The *pooled* ARI **flips
between fits** (capped 0.72 → 0.62 favours K=2; uncapped 0.61 → 0.67 favours K=3), so it should not be
shown. The **group split is identical in both fits: Short → K=2, Long → K=3.** Short's three states are
packed into 0.48/1.71/3.95 s and overlap, so its third-state boundary wobbles across initialisations;
Long's spread over 0.62/1.99/6.53 s.

**Say: "Prediction picks K=3 (30/31 mice). Reproducibility splits by group — Short prefers 2, Long
prefers 3 — in both fits."**

⚠️ **[NOTES] `glm-hmm_summary.md` §8's "correction" is itself wrong and should be reverted.** It claims
the 0.72 ARI was a misattribution; it was not — **there are two different 0.72s** (capped K=2 pooled,
and uncapped K=3-Long). The spine §4.3 repeats the bad correction; this version supersedes it.

### 4.4 What the three states are — CONFIRMED

| | wait | reward | session pos | next-miss | bg-licks |
|---|---|---|---|---|---|
| **Short state 0** | **0.48 s** | .11 | .45 | .001 | 1.77 |
| state 1 | 1.71 s | .35 | .48 | .000 | 1.94 |
| state 2 | 3.95 s | **.48** | **.59** | **.006** | 1.23 |
| **Long state 0** | **0.62 s** | .11 | .41 | .003 | **4.90** |
| state 1 | 1.99 s | .38 | .44 | .001 | 4.31 |
| state 2 | 6.53 s | **.58** | **.62** | **.025** | 2.64 |

- **State 0 = cue-aiming (Program 1)** — shortest wait, lowest reward, **most background licks**.
- **State 1 = engaged / reward-aiming (Program 2)** — mid wait, mid reward.
- **State 2 = satiated** — latest in session, **~25× next-miss rate**, fewest background licks.

⚠️ **[NOTES] Don't lean on `reward_rate`** — it rises with wait partly by construction (`p(t)`
increasing). **The identity evidence is the background licks and the session position.** State 2's high
reward rate reads like the *best* timer rather than disengagement; the honest label is
"best-timer / satiety mix."

### 4.5 What the states COMPUTE — CONFIRMED (the headline)

From `k3_alltrials_weights.csv` (Gaussian log-wait, uncapped — *the labels Figure 2 uses*). Nothing
refit. Per-mouse statistic → paired test across mice, n = 31.

| weight | cue-aiming (s0) | engaged (s1) | satiated (s2) | Friedman |
|---|---|---|---|---|
| **`log_prev_wait`** | **−0.09** (no carry-over) | +0.12 | **+0.25** (strong) | **p = 2.5e-11**, 30/31 mice |
| `bg_length` | **−0.17** (most negative) | ≈ −0.05 | ≈ −0.05 | p = 6.4e-4 |
| `prev_rew1` | **−0.23** (~2× the others) | −0.15 | — | p = 1.2e-3 |
| `roll_rr` | — | — | **+0.11** (most) | p = 1.9e-5 |

**Message: the cue-aiming state's wait tracks the background and carries nothing over from the previous
trial — it is not running an internal interval, it is aiming at an external landmark. The timed states
are strongly autocorrelated. This is Program 1 vs Program 2, read off the model's own parameters.**

**All 12 inputs, ranked by Friedman p** — top separators: `log_prev_wait` (2.5e-11),
**`log1p_num_bg_licks` (1.8e-7)**, `trial_idx` (6.0e-6), `roll_rr` (1.9e-5), `prev_rew2` (2.6e-5);
bottom `prev_rew3` (n.s.). Background licks being the **#2 separator** is free extra support for the
cue-aiming story.

**Reward history is modulated in every state; the amounts differ; the cue-aiming state is modulated
MOST** (`hist_norm`: cue-aiming 0.258 / engaged 0.157 / satiated 0.208, **Friedman p = 2.9e-4**;
engaged is the minimum in 21/31 mice; replicates within each group: Short p = 8.4e-3, Long p = 3.3e-3).
This is a **U, not an inverted U**, and it **confirms the prediction-error reasoning**: the cue-aiming
state has the lowest reward rate (0.11), so a reward there is the most *surprising* and drives the
largest update. `prev_rew1` is **negative in every state** (reward → shorter next wait) and largest in
magnitude in state 0.

⚠️ **This CONTRADICTS the old `behavior_summary.md`**, which reported an inverted-U (0.53 → 0.86 →
0.46). That came from a **different model** — the Bernoulli `short_long` target on the *capped* fit.
**The inverted-U claim is retired.**

### The falsifier — report as declared, then show it was the wrong weight

Task 6 pre-declared: *if the states do not differ in reward-history GLM weights, the state distinction
is unsupported* — tripped if the across-state range < 0.2. Observed range = **0.16 → it trips
(25/31 mice).**

**Say why the statistic was poorly chosen, rather than moving the goalpost.** The 0.2 threshold has no
null behind it, and a **max-minus-min range is positively biased by noise** — three states with
identical true weights would still yield a positive range. Then show the properly-tested result: the
states *do* differ in reward weighting (p = 2.9e-4) **and differ far more on the AR (p = 2.5e-11) and
background (p = 6.4e-4) weights the falsifier never examined. The falsifier was looking at the wrong
weight.** **Do not move the threshold.**

### ⚠️ [NOTES] Three caveats to state, not bury

1. **`bg_length` is the REALIZED background (includes restarts) — it is endogenous.** It is long
   *because the mouse licked*. So its negative weight has a mundane reading (restart-heavy trials have
   short waits) and does **not** cleanly confirm the re-timing mechanic, which is about the *exogenous*
   `bg_drawn` — a variable that is not in this GLM at all.
2. **`roll_rr` is a 5-trial rolling mean, within block, strictly past** — **not** a session-level
   satiety signal. It also **contains `prev_rew1`** (r = 0.52), so the coefficients partial against each
   other and the opposing signs may be a suppression artifact. **Do not claim "different timescales."**
   The genuine session-position signal is `trial_idx` (p = 6.0e-6).
3. **Floor effect:** cue-aiming waits sit near ~0.5 s, so its near-zero AR weight could be partly range
   restriction rather than a true absence of carry-over.

### 4.6 Transition structure — [NOTES] CONFIRMED, and it corrects the spine

| state | P(stay) | dwell |
|---|---|---|
| **cue-aiming** | **0.45** (chance 1.5 trials) | **1.8 trials** |
| engaged | 0.86 | 7.4 trials |
| **satiated** | **0.98** | **52 trials** |

**The two programs interleave FAST; satiety is the only slow regime.** ⚠️ **Do NOT say "sticky regimes"
of all three** — cue-aiming is barely above chance. This **supersedes the spine's** "these are slow
regimes, not fast trial-type interleaving (stickiness ~0.87, dwell ~21 trials)", which averaged over
states and got the wrong picture. Program 1 / Program 2 alternation **is** trial-by-trial.

Satiety is entered mostly *from* cue-aiming (0.05 vs 0.01 from engaged) and **only ever exited back
through cue-aiming** — P(satiated → engaged) = **0.00**. ⚠️ The "hub" reading is an observation, not a
conclusion: cue-aiming is the short-wait state, so a satiated mouse that licks fast once gets labelled
cue-aiming almost by construction.

**Example sessions** (`glmhmm_E1/E2/E3`): cue-aiming and engaged interleave trial-by-trial; satiety
forms long sticky blocks. Most mice show a single late satiety block; a minority cycle in and out
(RZ047 is the honest counterexample). Plot on a **log axis** — the emission is z-scored log-wait and
the states separate multiplicatively, so a linear axis crushes cue-aiming and engaged into one line.

**State-conditional wait distributions carve the total but overlap heavily** — the same fact as the
moderate ARI, seen another way. Show it; don't hide it.

---

## Argument 5 — the interval is a scalar (Weber) clock, and its precision is state-gated

**This is what licenses the word *timing*.** Without it, a reviewer can read the whole figure as "mice
emit licks at a characteristic latency."

**Method** (`test5_scalar_weber.py`, `test5b_scalar_robust.py`, `test5c_scalar_by_state.py`). To test
scale invariance the mean interval must vary for **external** reasons (binning by wait quantile would
be circular). Mean-varying conditions: **GLM-HMM state × previous outcome × reward-context tertile**.
For each (mouse × cell) with ≥50 trials compute mean, SD, CV; per mouse fit SD = b·mean (**scalar**) vs
c·√mean (**Poisson counter**) vs a (**fixed threshold**) by AIC. **No wait floor** — a floor
left-truncates and biases the very SD being measured. **Frame: cue_off** (`time_waited`).

- **Scalar form wins.** SD ∝ mean is best for most mice, and CV is **flat vs mean** (slopes ~0, n.s.)
  → genuine scale invariance, i.e. **Weber's law**.
- **The clock is real but loose.** Raw CV ≈ 1.0–1.3 — close to memoryless (exponential, CV = 1), so
  scalar *form* alone can't distinguish a clock from a random threshold. Test 5b shows this is inflated
  by a heavy right tail (lapses): trimmed / MAD / log estimators put the **core CV at 0.5–0.9**, well
  below 1. **A genuine but imprecise clock.** We may say "internal clock"; we may **not** say "tight
  metronome."
- **Precision is engagement-gated, in an inverted U:** Weber fraction **b ≈ 0.7 engaged**, **~1.7–2.2
  reactive**, **~1.1 satiated**. Even the engaged peak never reaches the tight band (0.2–0.5) of
  dedicated timing tasks.

**This ties Argument 5 back to Argument 4:** the GLM-HMM states are not just different wait lengths —
they are **different clock qualities**. Together with §4.5 (different AR, background, and reward
weights) the state labels are earned from two independent directions. **This analysis needs K=3 to
expose the 3-level precision gradient** — an additional argument for K=3.

---

## The anchor question — where it stands

**The anchor battery is DEMOTED. Decision made.** Affected: `fig2_pD_anchorID`,
`fig2_pD_cv_backbone`, `fig2_pE_switch`, and §1/§3/§7 of the old `behavior_summary.md`.

The retracted claim: of 7 candidate anchors, CV-argmin selects a **self-generated** anchor whose
identity **flips with outcome** (reward → `last_reward`, 31/31 mice; omission → `last_consumption`,
30/31) and **never cue_off** (CV 0.73–1.29 vs winners at 0.22–0.44).

**Two independent problems kill the method:**

1. **A collinearity that makes the headline arithmetic.** Consumption is hard-coded **3.000 s**
   (SD 12 ms), the ITI is ~35 µs, and reward is delivered at the decision lick. So
   **`cue_on(n) = decision_lick(n−1) + 3.000 s` always**, and on the 37% of trials following a reward
   **`last_reward` = `cue_on` − 3.000 s exactly (r = 0.99999)**. Same event, shifted by a constant:
   identical SD, mean 3 s larger. Since CV = SD/mean, CV **must** select `last_reward`.
   **"After a reward → last_reward, 31/31" would come out 31/31 on shuffled data.**
2. **cue_off's high CV is *predicted* by Reading B, not evidence against it.** The interval timed from
   cue_off is genuinely variable because it is reward-modulated (±1.4 s, §3.2) and state-dependent
   (0.48 → 3.95 s in Short alone). **A single pooled CV is forced to be high, because you are averaging
   across the very things that modulate it.** Test 5b already gives the number that proves the point:
   **within a state × outcome cell the core CV is 0.5–0.9.** cue_off is a perfectly good clock once you
   stop pooling.

**What replaces it:** Argument 5 (scalar clock conditioned on state and outcome) does the job Panel D
was doing, on a confound-free footing. The surviving anchor claim moves to Program 1, where the task
itself enforces the answer: `scheduled_cue_off = last_bg_lick + bg_drawn`. **Nothing load-bearing is
lost, and two liabilities go away.**

⚠️ If any panel is ever rebuilt from these tables: `anchors.filter_trials()`
(`analysis/fig2/anchors.py:105-129`) drops anchor times below **`MIN_TIME_SINCE_LICK = 0.5 s`**, which
deletes exactly the fast aims sitting at cue_off — the mass this story is about. It also drops
`bg_length` above the group 97th percentile and `bg_repeats` above **7 (Short) / 15 (Long)**.

---

## Open question — why does Short undershoot for real?

Long's undershoot is a mixture artifact; Short's is genuine. What bears on it (present as
**interpretation**, flagged as such, not as a result):

- **[NOTES] Short does not anticipate cue_off at all** — its restarts stall at phase 0.40 and *decline*
  toward the boundary, and its decision lick at +0.10 s is a reaction latency. Plausible mechanism: a
  1 s background sits at the floor of the mouse's own lick dynamics (6 Hz bouts, a 3 s consumption
  window spilling over), so **Short cannot build the interval**. This also predicts Short's genuinely
  short target and its looser clock (Test 5).
- **Short's clock rides a weaker Weber structure** — a 1 s background offers little temporal structure
  from which to build a long, precise interval.
- **Short's strategy drifts over training** (`anchor_validation.py`): 10/14 Short mice shift their
  timing organization across training; Long is stable from early on (1/17).

---
---

# Register of retracted / superseded claims

Do not re-import these from older documents.

| claim | where it lived | status |
|---|---|---|
| Anchor identity flips with outcome (reward → `last_reward` 31/31; omission → `last_consumption` 30/31) | `behavior_summary.md` §1/§3/§7, `behavior_strategy.md` D/E | ❌ **arithmetic** — `last_reward` = `cue_on` − 3.000 s, r = 0.99999 |
| cue_off is the mice's worst clock (CV 0.73–1.29) | same | ❌ **pooling artifact** — core CV 0.5–0.9 within state × outcome |
| Median first lick lands at the background (1.02 / 5.23 s) | spine §2.1 | ❌ **tautology** — `good_trial` is defined by the same cut |
| Both groups' aim peaks at cue_off (Short ≈ 0.00 s, Long +0.85 s) | spine §2.4 | ❌ **window-confounded** — see §2.4 |
| Short's aim peak is +0.15 s | `figure2_v3.md` Test 1d | ❌ smoothing artifact, then superseded entirely |
| Mice re-time an interval ≈ bg from each lick (Short ~1.0, Long ~2.6–3.3 s) | spine §2.5 | ⚠️ **bout-gap-dependent** — 0.25 s gives 0.48–0.77 / 0.73–1.48 s |
| "Long declines" across restart ranks | spine §2.3 (native windows) | ⚠️ use **matched** ranks: Long is **flat** (p = 0.82) |
| Inverted-U reward-history weight (0.53 → 0.86 → 0.46) | `behavior_summary.md` Task 6 | ❌ **wrong model** (Bernoulli `short_long`, capped). It is a **U** |
| The K=2 ARI of 0.72 was a misattribution | `glm-hmm_summary.md` §8, spine §4.3 | ❌ **the correction was wrong** — two different 0.72s exist; revert |
| Slow sticky regimes throughout (stickiness 0.87, dwell ~21 trials) | spine §4.6 | ❌ **state-averaged** — cue-aiming P(stay) = 0.45, dwell 1.8 |
| `M_noreact` supports a separate reactive program | earlier spine drafts | ❌ **no-op ablation** — identical likelihood |
| The generative model's reactive fraction / omission coefficient are predictions | earlier drafts | ❌ **both are fits** (ABC summary stat; grid-searched `upd`) |
| RF results from `train_models_*.py` | old scripts, `visualize_rf_results.py` | ❌ **leaky** random row-wise split + forbidden impurity importance |
| K decision is OPEN | `glm-hmm_summary.md` §9 | ✅ **resolved: K = 3** (with the group-split ARI caveat) |

---

# Open decisions

1. **[Argument 2 framing]** Adopt **"Long anticipates cue_off; Short reacts to it"**? NOTES.md is
   explicitly awaiting this call before the spine is rewritten. Everything downstream (the §5 account
   of Short's undershoot, the neural predictions) depends on it. **Highest priority.**
2. **[RF bugs]** Fix `trial_fraction_in_session` and the `KITCHEN` duplicates and re-run? ~1 day, and
   it makes the RF block unattackable. The duplicate fix should *help* the reward-history block.
3. **[3.6]** Reinstate the additive-vs-multiplicative (clock-speed) panel? The v2 brief cut it as
   fragile; the good→good version is stronger.
4. **[Argument 1]** The generative model does **not** implement Reading B — `M_full` is
   anticipation-only, `M_cueoff` is Program-2-only, neither mixes them. State the limitation plainly,
   or build the two-program simulator? A committee member who reads the code will ask.
5. **[glm-hmm_summary.md §8]** Revert the bad "correction" about the 0.72 ARI.
6. **[Panel A]** Group-difference / context panel — Figure 1 or Figure 2? It overlaps Fig 1's.
7. **[§5]** Is "why Short undershoots for real" a figure beat, or discussion prose?

---

# Reproduce

```bash
conda activate LUCKYCHARM

cd analysis/fig1
python run_all.py          # Task 2 -> Task 2 stats -> Task 1 -> group difference
python task2_stats.py      # all Task 2 LMMs

cd ../fig2_v4
python plot_glmhmm_k3.py   # Argument 4 panels (from saved fits — nothing refit)
python plot_glmhmm_extra.py
python plot_arg2_D_aim.py  # Argument 2 aim distribution
```

Figures land in `figures/fig1/` and `behavior_data/analysis/figures/fig2_v4/`. Random seed fixed
(`common.RANDOM_SEED = 0`); used only for jitter and KDE subsampling.

**Figure-notes discipline (from `analysis/fig2_v4/NOTES.md`):** the figures carry **data + axis labels
only**. Every interpretation lives in the notes, so when a conclusion changes we edit a file, not a PNG.
