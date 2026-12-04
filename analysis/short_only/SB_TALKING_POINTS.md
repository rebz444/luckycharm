# Short BG behavior — committee talk: figure guide, methods and talking points

**Written 2026-09-29 for the 2026-09-30 committee meeting**, from `SHORT_BEHAVIOR_TALK.md`. One section
per figure in talk order, in the `SMC_TALKING_POINTS.md` format (On the slide / Method / Say /
Pushback). Every number here was printed by a script in `analysis/short_only/`; the logs are in
`<behavior_data>/analysis/results/short_only/*.log`. Nothing was hand-computed.

**Scope.** Short BG only. Two data sources, never mixed within one estimate:
- **behavior cohort**: `trials_cleaned.csv`, 14 mice, 682 sessions. Trained window = each mouse's last
  third of sessions (232 sessions). Early = the first 5 sessions for sb4 / sb5 (70 sessions, as
  fig1) and the first third (232 sessions) for sb8's early-training check.
- **recording sessions**: the 26 motor-cortex mouse-days / 9 mice of the neural slides (16 / 8 for the
  decoders), read from the neural session pickles. Only 11 of the 26 are in `trials_cleaned`, and RZ049
  is not in the behavior cohort (step-0 inventory, `sb0_inventory.log`).

**Statistics.** Per-mouse statistics use an exact paired Wilcoxon across mice (two-sided floor
p = 1.2e-4 at 14 mice). Session-level quantities use the neural slides' machinery (cheerios
`bn_inference.headline`): per-session value, mouse random intercept (REML) for the estimate,
mouse-clustered wild bootstrap (one Rademacher sign per mouse, 5,000 draws) for the CI and p, and ICC
and n_eff beside n. The p floor is 2^-M: p < 6.1e-5 at 14 mice, p < 0.002 at 9, p < 0.004 at 8.

Regenerate: `cd analysis/short_only; python sb<k>_<name>.py [run|plot]`. Figures land in
`<behavior_data>/analysis/figures/short_only/`. PNG only; set `so_common.VECTOR = True` for PDF/SVG.

---

### sb1 — Task and trial structure
`sb1_task.py` → `sb1_task` (PNG + an editable SVG for polishing, D5)

**On the slide.** One panel, two trials on a shared time axis. Top, a trial with no background lick:
cue on → background (0.8–1.2 s) → cue off → wait → decision lick → 3 s consumption → next cue on.
Bottom, a trial with one background lick, which restarts the background with the same bg_drawn.
The analysis window (last 0.7 s before cue off) is shaded on both. Say, don't draw: the decision
lick is rewarded with probability p(wait) (next slide), and the previous outcome is the outcome of
the trial before.

**Method (checked against the events files).** cue off = last background lick (or cue on) +
bg_drawn: median lag 14 ms, the state-machine latency. There is no ITI: cue on(n) − decision
lick(n−1) = 3.025 s median (the consumption state itself lasts 3.000 s; the extra 25 ms is
trial-transition overhead). 49 % of late trials have ≥ 1 background lick.

**Say.** These words (cue on, background, cue off, wait, decision lick, consumption, previous outcome)
are the ones on every neural slide. Cue off only arrives after bg_drawn ≥ 0.8 s with no lick, so the
0.7 s analysis window cannot contain one. In the data: 1 of 10,989 recording trials (0.009 %, SMC's
"0.01 %") and 0 of 98,712 late cohort trials. The shortest last-lick → cue off gap in the cohort is
0.806 s.

**Pushback.** *"bg_drawn ~ U[0.8, 1.2]?"* It is discrete: 0.8, 0.9, 1.0, 1.1, 1.2 s. The two end values
occur about half as often as the middle three (12.6 % / 12.5 % vs ~25 %), and the mean is 1.00 s. Say
"0.8–1.2 s", not "uniform". *"The one window lick?"* RZ036 07-14 trial 142: 2.2 ms before cue off,
too late to restart the background (hardware latency).

### sb2 — Reward function and the optimum
`sb2_reward_function.py` → `sb2_reward_function`

**On the slide.** Fig 1's reward-model figure with Long removed. a: p(t) = 0.9(1 − e^(−t/3)).
b: reward rate in µl/s (R = 5 µl, t_bg = 1 s, t_c = 3 s) with the optimum marked. The 95 % band and
the mice's mean waits are not drawn; say them (below).

**Method.** rate(t) = p(t)·R / (t_bg + t + t_c); argmax on a 200,001-point grid.

**Say.** The rate-maximizing wait is **3.86 s**, and the curve is flat near its peak: anything in
**2.56–5.75 s** earns ≥ 95 % of the maximum. The mice wait **2.13 ± 0.20 s** on average (mean ± SEM of
14 mice, late third). 13/14 mice are below the optimum and 2/14 are inside the band. At the group mean
wait they earn **90 %** of the maximal rate.

**⚠ Two behavior_summary_v2 numbers do not transfer.**
- *Band:* [3.35, 7.47] s is Long's (t_bg = 5); the same code gives it back for Long. Short's is
  [2.56, 5.75] s.
- *85 %:* that is fig2 `reward_rate_efficiency.py`'s `eff_at_meanwait`: per-mouse ratios averaged,
  misses excluded (85.4 %). Most of the gap to 90 % comes from averaging ratios. RZ083 alone is at
  49.8 % (without it the average is 89.4 %); misses barely matter (90.1 % at cap vs 88.8 % excluded).
  The slide uses rate(group mean)/max = 90 %. If "85 %" is quoted anywhere, it is the mean of
  per-mouse ratios.

**Pushback.** *"Restarts make the real background longer."* Yes: the realized background (mean
bg_length, late) is 1.49 ± 0.05 s (1.25–1.98 s). The optimum at each mouse's realized background is
4.04 ± 0.02 s (3.95–4.21 s), so the undershoot grows slightly (13/14 below their own optimum).

### sb3 — One session, every lick
`sb3_example_session.py` → `sb3_example_session`

**On the slide.** RZ070 2025-01-29 (late training). Every lick aligned to cue off (−5 to +10 s),
rows sorted by wait (shortest on top). Marks: cue on (black triangles), background licks (gray),
decision lick (black dots), reward (blue dots on rewarded decision licks; pump onset, 15 ms after
the lick; larger mid-blue dots), consumption licks colored by the outcome of the trial they follow
(light blue after reward, light red after omission). The previous-outcome strip is on
the left, and each trial's background period (cue on to cue off) is shaded light green; the analysis
window is no longer drawn. The previous trial's decision lick, reward and consumption are drawn
too. Each row ends at the next trial's cue on; the next trial's licks are not drawn.

**Method.** The D4 fallback rule (RZ050 11-20 is not in trials_cleaned): the mouse with the median
late median wait, then its late session closest to that median. Misses excluded (2 of 443), and 6
rows whose trial or neighbouring handoff had a task-program stall > 100 ms (`sb1_task.timing_lags`;
otherwise the next cue on lands up to 1.5 s late), so 435 rows. Session numbers below use all
completed trials. Previous
outcome = the previous non-missed trial, the cheerios convention.

**Say.** 441 trials, 30 % rewarded, median wait 1.32 s, 49 % with a background lick. Point at three
things before they are named. Restarts are the background licks left of cue on. Reactive waits are the
top rows, decisions right after cue off. Post-reward spillover: blue-strip rows carry the previous
trial's consumption licking into the background. No row has a lick in the window (closest 0.82 s).

<!-- SB4-SB6 -->

### sb4 — Mice learn the task
`sb4_learning.py` → **`sb4_learning_sessions`** (for the talk). `sb4_learning` is the same figure
without the session dots.

**On the slide.** Four columns, titled: BG restarts, CV of wait, reward rate, miss rate.
- a–d: early (each mouse's first 5 sessions) vs late (its last third). Faint dots = sessions (70
  early, 232 late); colored lines = mouse means (14); black = median across mice; stars = the test.
- e–h: the same metric over training. Dots = all 682 sessions, colored by mouse; black = mean ±
  SEM across mice; gray = first 5 sessions.

**Method.** Metrics and windows as `analysis/fig1` (reproduces its cache). Misses at the 60 s cap.
Reward rate = reward volume / session time (µl/s; fig1's "rew/s" label is wrong). Stars = exact
paired Wilcoxon on per-mouse means, n = 14.

**Say.** Scale first: 14 mice, 682 sessions, 290,400 trials; each dot is a session. Then the result,
on mice:
- reward rate goes up, 0.233 → 0.278 µl/s (2.8 → 3.3 rewards/min; 12/14 mice, p = 0.004);
- timing tightens, CV of wait 1.38 → 1.03 (13/14, p = 0.005);
- background restarts drop, 1.76 → 1.56 per trial (11/14, p = 0.017);
- misses are rare throughout (0.13 % → 0.15 %, n.s.).

Median wait (1.35 → 1.56 s) and fraction rewarded (0.33 → 0.36) don't change: the mice become more
consistent, not longer.

**Pushback.**
- *"The sessions overlap a lot."* Yes: sessions vary more than the learning effect, most visibly for
  BG restarts. The test is on mice, and the change holds in 11–13 of 14.
- *"You chose the windows."* Two checks without that choice. fig1's phase mixed model gives
  p = 3.9e-4 (reward rate), 2.3e-3 (CV), 4.7e-3 (BG). A log(session) trend over every session gives
  p = 1.2e-3, 3.2e-3, 0.088: BG only trends, because its drop is front-loaded (1.94 → 1.70 by
  session 10 → 1.51).
- *"Why the first 5 sessions?"* Most learning happens in the first handful (e–h). A first-third
  window (up to 24 sessions) is mostly trained behavior; with it only reward rate is significant
  (p = 0.03).

### sb5 — The recording sessions are trained behavior
`sb5_recording_sessions.py` → `sb5_recording_sessions`

**On the slide.** Reward rate (hero), miss rate, CV, median wait and BG restarts. Columns are the
cohort's first 5 sessions (14 mice), its last third (14 mice) and the recording sessions
(26 sessions / 9 mice), one point per mouse, with lines joining the 8 mice that are in both. RZ049 is
recording-only (open diamond).

**Method.** Recording metrics come from the neural pickles, with the same definitions (misses at
60 s; reward rate = 5 µl × rewards / first trial start → last trial end). On the 11 days that are in
both sources, duration, reward rate, miss rate, BG rate and trial counts are identical, and median
wait / CV agree to 0.01. Test = exact paired Wilcoxon, late vs recording, the 8 shared mice
(p floor 0.0078).

**Say.** On recording days the mice perform like trained animals. Reward rate is at or above late
training (median of mice 0.307 vs 0.278 µl/s; 3.59 rewards/min in the median session). Misses are
essentially zero (0.000 vs 0.0015). CV is 1.11 vs 1.03. Nothing differs from the late third (all
p ≥ 0.25, 8 mice). Against the first 5 sessions, recording-day reward rate is higher in the shared
mice (p = 0.016, 8 mice; the test cannot go below 0.0078).

**Pushback.** *"Waits look longer on recording days."* Yes: median wait 2.42 s vs 1.56 s (median of
mice), 5/8 mice longer, p = 0.64, and twice the share of > 5 s trials (12.8 % vs 6.4 % per mouse). Five
mice (RZ034/036/047/050/051) were recorded 39–54 days after their last cohort session. RZ036's
recording days have median waits of 4.5–5.3 s. RZ061/062/063 were recorded inside their cohort data.

### sb6 — The wait distribution, and how waits vary trial to trial
`sb6_wait_distribution.py` → `sb6_wait_distribution`

**On the slide.** a: the late-session wait distribution on a log axis, per-mouse densities (thin)
and their average (black). b: three example late sessions, every trial's wait (s) against trial
number, with the running median (black; the same centered 100-trial moving median that defines the
excess wait, sb8). Waits over 6 s (30 of 1,260 trials) sit on the top edge as triangles. Color =
previous outcome (blue after reward, red after omission); open ring = the trial
had a background restart, filled = none. c: autocorrelation of log wait at lags 1–20 trials, mean ± SEM
across 14 mice, against a shuffled-trial-order band.

**Method.** Misses excluded. a: Gaussian KDE on log10 wait, one fixed bandwidth for every mouse; the
black curve weighs each mouse equally. b: the mice at the 25th / 50th / 75th percentile of late
median wait (RZ034, RZ070 = the D4 example mouse, RZ072), each in its late session closest to its
late median.
- RZ034 04-09: 460 trials, median 1.10 s, 58 % with a restart.
- RZ070 01-29: 441 trials, median 1.32 s, 49 %.
- RZ072 01-16: 359 trials, median 1.73 s, 14 %.

c: per session, log wait centered on the session mean, correlations pooled within sessions (pairs
never cross sessions), per mouse → mean across mice. Null = trial order shuffled within each
session, 200 shuffles; band = 2.5–97.5 % of the across-mouse mean.

**Say.** The wait is broad: from reactive licks at a few hundred ms to waits of 10 s and more, within
every mouse (a). Within a session the mice do not repeat the same wait (b). Consecutive trials jump
by an order of magnitude, and the previous outcome and background restarts are mixed through all
of it. Quantified (c): one trial's log wait barely predicts the next (r ≈ 0.04–0.09 at every lag),
but the correlation stays above chance out to 20 trials. The waits are not a fixed habit and not
independent draws: their distribution drifts slowly within a session. The GLM-HMM describes that
as switching between states with different wait distributions (next slide).

**⚠ What panel c does and does not show (printed by the script).**
- *Raw:* lag-1 r = 0.042 (10/14 mice above shuffle, p = 0.025); lag 2 = 0.088, lag 10 = 0.050,
  lag 20 = 0.042. The mean is above the shuffle band at all 20 lags.
- *The dip at lag 1 is the reward effect:* rewarded trials are long and are followed by shorter
  waits (sb8). With the previous outcome removed (per session, log wait regressed on whether the
  previous trial was rewarded; the autocorrelation run on the residuals), lag 1 is 0.105 (14/14
  mice above shuffle) and the curve decays smoothly: 0.105, 0.092, 0.090, 0.084, 0.077.
- *The persistence is slow drift, not trial-to-trial memory:* detrending log wait with a 100-trial
  moving median removes it (lag 1 −0.014, 7/14 mice, p = 0.58; ~0 at every lag).
- So say "the distribution drifts slowly within a session". Don't say "the wait on one trial
  carries over to the next".
- *If asked "then why a hidden Markov model?":* its value is the slow component (the satiated state
  lasts ~22 trials and grows late in the session, sb7) and the state-dependent effects of reward and
  restarts. Wait-to-wait memory is not the reason.

**Pushback (numbers printed by the script).**
- *"How much of the distribution is where?"* Per mouse (median of 14): 18.8 % of waits < 0.5 s,
  34.0 % 0.5–1.5 s, 40.2 % 1.5–5 s, 6.4 % > 5 s.
- *"Is it bimodal?"* The Hartigan dip test rejects unimodality in 11/14 mice on late sessions and
  14/14 on all sessions. Component counts are not claimed.
- *"Why do the long waits matter for the decoders?"* In the median decoder session, trials over
  5 s are 11.8 % of trials but carry 68.5 % of the excess-wait variance (pt4b's "12 % / 69 %",
  reproduced on its trial set).
- *"Recording sessions?"* More long waits: per mouse 12.8 % > 5 s vs 6.4 % in the cohort's late
  third.

### sb7a — The GLM-HMM (text slide, before sb7)
No figure script. The model is `analysis/fig2/glmhmm.py` (`GaussianGLMHMM`), fit by
`analysis/fig2/run_alltrials_labels.py` → `trial_modes_k3_alltrials.csv`, the labels sb7 and pt2c /
pt4c use. `<behavior_data>/analysis/figures/fig2/methods_graphical_model.png` is a ready graphical-
model diagram, but it says "reactive / timed" (the old K = 2 names). Relabel it before using it.

**On the slide.**

> **A model of trial-by-trial waiting: the GLM-HMM**
> - On every trial the mouse is in one of a few **hidden states**. States persist and switch from
>   trial to trial (a Markov chain).
> - In each state, the wait is predicted from 12 inputs the mouse has **before it decides**:
>   1. last trial's wait
>   2–4. outcome of trials n−1, n−2, n−3 (rewarded or not)
>   5. fraction of the last 5 trials rewarded
>   6. this trial's background length
>   7. this trial's number of background licks
>   8. timing (phase) of this trial's background licks
>   9. previous trial's consumption licks
>   10. previous trial's background licks
>   11. previous trial missed
>   12. trial number in the session
> - Each state has its **own weights** (its own strategy) and its **own noise**.
> - Fit separately for each mouse, with **three states**. Three predicts **held-out sessions**
>   better than two in 13/14 mice.
> - States are named afterwards by their waits: **reactive · engaged · satiated**.
>
> $y_n \mid z_n = k \;\sim\; \mathcal N(\mathbf w_k^\top \mathbf x_n + b_k,\ \sigma_k^2)
> \qquad P(z_n = j \mid z_{n-1} = i) = A_{ij}$
> ($y_n$ = log wait, z-scored per mouse; $\mathbf x_n$ = pre-decision inputs; $z_n$ = hidden state)

**Say.** sb6 showed that the wait varies a lot and its distribution drifts within a session. One
regression for all trials assumes a single strategy. The GLM-HMM lets the strategy switch: each
hidden state is its own regression from pre-decision information to the wait, and the states follow
each other as a Markov chain, so a state can persist. For every trial the model returns the
probability of each state; we label the trial with the most likely one. The states are not defined
in advance. After fitting we order them by their typical wait and name them reactive, engaged and
satiated. The next slide is what those three states look like.

**How it is built (backup; from `glmhmm.py` + `run_alltrials_labels.py`).**
1. *Data, per mouse.*
   - All sessions (0–98, from `trials_training_analyzed.csv`).
   - Misses are dropped first, so "previous trial" = previous non-missed trial.
   - Each block's first 3 trials are dropped (no 3-trial history), which is why they have no label.
   - y = log(wait), z-scored within the mouse. x = the 12 inputs, standardized within the mouse.
   - One Markov chain per block (blocks are separate recordings).
2. *Model.*
   - Each state k is a linear regression with its own noise: y ~ N(w_k·x + b_k, σ_k²).
   - The state follows a Markov chain with a 3 × 3 transition matrix A.
   - One set of (w, b, σ) per state, one A and one start distribution, shared across all of the
     mouse's sessions.
3. *Fit: EM.*
   - Start: every state = the overall regression + small jitter; baselines spread randomly across
     the 10th–90th percentile of y; P(stay) = 0.9.
   - E-step: for every trial, the probability of each state (forward–backward). It combines how
     well each state's regression predicts that wait with the transition matrix, using the whole
     block, past and future, including the trial's own wait.
   - M-step: refit each state's regression by weighted least squares (weights = those
     probabilities; ridge 1.0). σ_k = weighted residual SD, floored at 0.05. A = expected
     transition counts.
   - Repeat until the likelihood stops improving (≤ 100 iterations). Best of 3 random starts.
4. *Output.*
   - Per trial: the probability of each state, and the Viterbi path (the file's `mode`).
   - States are sorted by mean wait, then named reactive / engaged / satiated.
   - The talk labels each trial with its most probable state (as pt2c). It agrees with Viterbi on
     86 % of trials.
5. *Why three.*
   - K = 3 for every mouse in the label fit.
   - Justified separately (`task6_glmhmm_modes.py`, sessions 0–70): 3-fold cross-validation
     holding out whole sessions. K = 3 beats K = 2 in 13/14 Short mice (median +0.03 nats/trial,
     p = 2.4e-4).
   - A sweep to K = 5 keeps improving, so three is "better than two", not "the optimum".
6. *Quirk.* On trials with no background licks, "lick phase" is set to 0.

**Pushback.**
- *"Why not just a mixture of wait distributions?"* A mixture ignores time and context. The HMM uses
  persistence (states last, sb7 b) and what the mouse knew on that trial (the inputs). The states
  differ in both.
- *"Why only the last trial's wait?"* Longer wait history is left to the hidden state: a state that
  persists for 5–20 trials already encodes "recent waits were long". A running average of past
  waits would compete with the states for the same slow structure. The last wait is there as a
  trial-to-trial carryover control. Adding longer wait history would likely improve prediction;
  its effect on the states is untested.
- *"This trial's background licks are an input. Isn't that circular?"* No: the background ends
  before the wait begins, so they are pre-decision information, like the previous outcome.
- *"Trial number is an input, so isn't the drift built in?"* Trial number lets the GLM mean drift
  within a state. The states still separate by session position (sb7 c), so the drift is not
  only a slow trend in the mean.
- *"Are the states real?"* They are a description: a trial's state is inferred partly from its own
  wait, and K = 3 is the best of the options tested, not a discovered number (see sb7 pushback).
  Their value is that they reorganize behavior the neural data can be compared against (pt2c, pt4c).

### sb7 — Behavioral states
`sb7_states.py` → `sb7_states`

**On the slide.**
- a: wait distribution split by state; the curves sum to the gray.
- b: transition matrix.
- c: share of trials in each state across the session.
- d–f: per mouse: dwell, BG licks per trial, fraction rewarded.
- g: example session (RZ050 09-10) colored by state.

**Method.** GLM-HMM k = 3 labels as saved (the file pt2c / pt4c use), argmax posterior. No refit.
14 mice, late third, misses excluded (97,849 trials). Per mouse, then averaged across mice. RZ064's
reactive state (8 trials) is left out of b and d–f.

**Say.** Three states, told apart by their waits (a), how long they last (b, d) and when they occur (c).

| | reactive | engaged | satiated |
|---|---|---|---|
| share of trials | 20 % | 51 % | 28 % |
| median wait | 0.26 s | 1.37 s | 2.73 s |
| stays in state (b) | 0.43 | 0.81 | 0.94 |
| dwell (trials) | 1.6 | 5.4 | 22 |
| BG licks / trial | 1.68 | 1.89 | 1.24 |
| fraction rewarded | 0.10 | 0.35 | 0.49 |

Reactive is fleeting and usually hands over to engaged. Engaged runs ~5 trials. Satiated lasts
tens of trials. Across the session satiated grows from 17 % to 44 % and reactive falls from 28 % to
13 % (both 14/14 mice). That drift is why every neural model includes trial number and every null
is a circular shift.

Stats on d–f: per mouse, exact paired Wilcoxon for each pair of states, Holm-corrected over the
three pairs (stars on the figure). Friedman across the three states p ≤ 2.3e-4 in each panel
(13 mice; RZ064 has no reactive estimate).
- dwell: engaged > reactive 12/13 mice (Holm p = 0.0015), satiated > engaged 13/14 (0.0067),
  satiated > reactive 13/13 (7e-4);
- BG licks: satiated < engaged 12/14 (0.0012), satiated < reactive 13/13 (7e-4); engaged vs reactive
  n.s. (8/13, p = 0.41);
- fraction rewarded: every pair differs, 13/13–14/14 mice, Holm p ≤ 5e-4.

**Pushback.**
- *"Why three states?"* Held-out likelihood beats two states in 13/14 mice (p = 2.4e-4). But it
  keeps improving up to five, and reproducibility favors two (ARI, 11/14 mice). Say "a useful
  description that fits better than two", not "exactly three".
- *"Aren't the states just wait bins?"* They overlap in wait (a) and differ in persistence and
  timing (b–d). A trial's state is inferred partly from its own wait, so don't argue from a alone.
- *"How was g chosen?"* From sessions close to the cohort's state mix with all three states, picked
  by eye from the top five. RZ050 is pt2's example mouse.
- *"Emission noise?"* The spread of waits around the model's prediction in each state: engaged 0.50
  (most precise), satiated 0.76, reactive 0.94. Sets up pt4c.

### sb8 — Reward shortens the next wait
`sb8_excess_wait.py` → `sb8_excess_wait` (the kernel in d is computed by `sbS1_history_kernel.py`)

**On the slide.**
- a: waits of trial n−1 by its own outcome, with p(t). Rewarded trials are the long ones.
- b: next wait after omission vs after reward, within quartiles of the previous trial's wait.
- c: after omission vs after reward, per mouse: raw wait, Δ wait (w(n) − w(n−1)), excess wait.
- d: reward on each of the last 5 trials and its effect on this trial's excess wait. Thin lines =
  mice; black = median; stars per lag.

**Method.** 14 mice, late third, misses excluded. b: each mouse's own quartiles of wait(n−1),
pooled over its late sessions; raw seconds. Excess wait = wait(n) − centered 100-trial moving median
at n−1 (ported from cheerios; reproduces its −0.50 s on the 26 recording sessions, asserted).
c: session means → mouse means. d: per session, excess ~ reward(n−1 … n−5) + trial number; mouse
means. Stats: per mouse, exact Wilcoxon (paired in b, c), Holm within a panel.

**Say.** Pick up from the autocorrelation slide: the lag-1 dip looks like reward shortening the
next wait.
- *The confound (a).* Rewarded trials are long by construction: 3.18 s vs 1.44 s (14/14 mice). A
  shorter wait after reward could be just regression to the mean.
- *The direct test (b).* Compare trials with similar previous waits. The next wait is ~0.6 s
  shorter after reward at every level: Q1 1.81 → 1.23 s, Q2 1.92 → 1.33, Q3 2.12 → 1.53, Q4 3.27 →
  2.49. That's 14/14, 14/14, 13/14 and 11/14 mice, all Holm p ≤ 0.009. So it's not a long-trial
  effect.
- *The measure we use (c).*
  - Raw wait: 2.28 s after omission vs 1.73 s after reward (11/14, p = 0.005).
  - The trial-to-trial change, Δ wait, looks huge (+0.86 vs −1.39 s), but it is mostly regression
    to the mean.
  - So we measure each wait against the local baseline, the 100-trial moving median: the excess
    wait, +0.71 vs +0.13 s (11/14, p = 0.002). It's the quantity the neural slides use.
- *Only the last outcome (d).* On the excess wait, reward on trial n−1 shortens the wait by 0.83 s
  (median of mice, Holm p = 0.006); rewards further back n.s. That is the lag-1 dip.
- *Close:* the previous outcome has to be carried through the background, which is the question
  of the neural slides.

**Pushback.**
- *"Within a quartile, rewarded trials are still longer."* Q2 and Q3 are matched: previous waits
  0.98 vs 1.03 s and 1.88 vs 1.96 s. The effect is just as large there (0.59 s). Q4 is not matched
  (4.1 vs 5.4 s), so don't lead with it.
- *"How much of Δ wait is regression to the mean?"* With no reward effect, Δ wait would be +0.67 s
  after omission and −1.09 s after reward (the mouse's mean wait minus its mean wait on omitted /
  rewarded trials). The remaining ~0.5 s is reward's real effect, the same size as the
  excess-wait effect.
- *"The moving median could absorb the effect."* cheerios' baseline sweep gives −0.47 to −0.66 s
  under every baseline, and b uses no baseline at all.
- *"Convergent check?"* A per-mouse fit on consecutive pairs, w(n) = a + b·w(n−1) + c·R(n−1),
  gives reward → 666 ms shorter (12/14 mice, p = 8.5e-4).
- *"−0.50 here, −0.75 on pt5?"* Same effect, different statistic and session set: −0.50 s is the
  mean contrast on the 26 per-unit sessions; −0.75 s is the regression c (with trial number) on
  the 16 decoder sessions; reproduced: −0.753.
- *"Early in training?"* Absent in the early third (−0.07 s, p = 0.62); it appears with training.

### sb9 — After a reward, licking spills into the background
`sb9_spillover.py` → `sb9_spillover`

**On the slide.** a (hero): lick rate aligned to cue on (= end of the previous consumption), after
reward vs after omission, mean ± SEM across 14 mice. Before cue on every lick is drawn; after cue on
only trial n's background licks. b: time from the last lick to cue off by previous outcome, one line
per mouse (behavior cohort) and one per session (recording sessions). c: P(≥ 1 background lick) by
previous outcome, one line per mouse.

**Method.** Raw events, late third. Trials n and n−1 are not missed and adjacent in the same block.
Gap = cue off − last lick of any type, including the previous trial's consumption licks (cheerios
smc_q1 / p13 definition). P(≥ 1 background lick) = mean(~good_trial) (reward_spillover.py). Per mouse
→ exact paired Wilcoxon.

**Say.** After a reward the mouse is still licking when the next trial starts. In the last second
before cue on it licks at 2.77 Hz vs 0.59 Hz after an omission (median of mice, 14/14). The
first 0.8 s of the background carries 1.70 vs 0.90 Hz of background licks. So P(≥ 1 background lick)
is **0.61 vs 0.39** (means; 14/14 mice, p = 1.2e-4). No included trial has a lick in the analysis
window (minimum gap 0.806 s). How long ago the last lick was depends on the previous outcome:
- recording sessions: **1.18 s after reward vs 3.14 s after omission** (26/26 sessions; 9/9 mice,
  p = 0.004);
- behavior cohort: 1.12 vs 1.55 s (14/14 mice, p = 1.2e-4).

That is the behavioral fact the neural lick-recency controls have to face.

**⚠ Differs from the brief.** "1.28 / 3.30 s" is p13's number on the **16 decoder sessions** (median of
session medians; reproduced exactly). On the 26 per-unit sessions it is 1.18 / 3.14 s (smc_q1's cache,
reproduced exactly). Quote whichever set the slide says. The cohort's after-omission gap is shorter
(1.55 s, IQR 1.28–2.94 across mice) because the cohort licks in the background more (0.61 / 0.39 vs
0.47 / 0.21 on recording sessions). Background licks bring the last lick to ~1 s before cue off. So
"~3.3 s after omission" is a recording-session number.

**Pushback.** *"The notch and spike right at cue on in a?"* A trial-transition logging artifact: licks
go missing in the last ~30 ms before cue on and reappear in the first ~20 ms after, in about equal
numbers. No behavioral meaning. *"Realized background differs by outcome?"* Yes: cue on → cue off is
1.29 s after reward vs 1.10 s after omission (per-mouse medians, 14/14), because post-reward licks
restart the background.


---

## Backup slides

### sbS1 — Reward-history kernel
Now sb8 d. `sbS1_history_kernel.png` is the stand-alone version (session-level estimate ± CI
instead of per-mouse stars). Recording sessions: lag 1 −0.76 s [−1.10, −0.41], 8/9 mice; lags 2–5
n.s. Lag 4 is +0.09 s at the session level but n.s. per mouse after Holm (p = 0.098); don't
interpret it.

### sbS2 — Scalar timing, Short only
Not built for tonight. It needs `analysis/fig2_v3/test5*_scalar*.py` rerun Short-only; the
behavior_summary_v2 numbers are pooled over 31 mice and must not go on a Short slide.

### sbS3 — Long-BG context
Reuse `<behavior_data>/analysis/figures/fig1/group_wait_difference.png` (Fig 1 group difference, no
recompute). This is the only slide with the Short amber and Long periwinkle. Use it for "why do they
undershoot?": the rate-objective account is identified only by the group difference.

### sbS4 — A rate-optimal agent is rejected
Reuse `<behavior_data>/analysis/figures/fig2/generative_model_comparison.png`; the Short numbers are
from `results/generative_model.csv` (mean over the 14 Short mice). Held-out log likelihood:
M_optimal **−1.945** vs M_full **−1.479** nats/trial. Predicted restart rate: M_optimal 0.00 vs 0.47
in the data (M_full 0.12). **Own it:** M_cueoff is not beaten on likelihood (−1.478, marginally
better than M_full).

---

## Consistency checklist
- [x] "reactive / engaged / satiated" everywhere; "cue-aiming" and "timed" appear only in code
  comments that document the name mapping, never on a figure.
- [x] Reward's effect is negative throughout (reward → shorter: sb8 c, sbS1 c1, c_AR).
- [x] sb8's port reproduces cheerios on the 26 recording sessions: −0.20 / −2.87 / −0.50 s (asserted).
- [x] sb7 uses pt2c's label file and mapping (argmax, 0/1/2 = reactive/engaged/satiated). Counts
  differ from pt2c because sb7 runs on the 14-mouse cohort's late sessions, not the 15 labeled
  decoder sessions.
- [x] No 31-mouse pooled number on a Short slide: σ, K-selection, dwell and the AR coefficient are
  Short-only; behavior_summary_v2's pooled dwell times and Friedman tests are not used.
- [x] Every data panel says "14 mice" or "26 sessions / 9 mice" (or 13 where RZ064's reactive state
  is excluded).
- [x] sb2 prints Short's own band [2.56, 5.75] s and resolves the 85 % (per-mouse ratios, misses
  excluded) vs 90 % (at the group mean).
- [x] This file: one section per figure, numbers from printed output only.

## Where the brief's expectations did not hold (read before the talk)
1. **sb4:** the brief's D3 early window (first third) dilutes learning: only reward rate is
   significant. sb4 now uses fig1's first 5 sessions vs the late third (reward rate p = 0.004, CV
   0.005, BG 0.017), and the thirds contrast is only printed.
2. **sb6:** redesigned as the lead-in to the GLM-HMM (distribution + three example sessions). The
   dip test (11/14 late, 14/14 all sessions) is printed, not drawn.
3. **sb8:** the raw contrast is −0.40 s and significant in the cohort's late third (−0.20 n.s. on
   recording sessions). The excess effect is absent in the early third (−0.07 s, p = 0.62).
4. **sb9:** 1.28 / 3.30 s is the 16-decoder-session number; 1.18 / 3.14 s on the 26; 1.12 / 1.55 s in
   the cohort.
5. **sb2:** the 85 % is a mean of per-mouse ratios; the slide shows 90 %. The band is [2.56, 5.75] s.
6. **sb1:** bg_drawn is discrete (0.8–1.2 s in 0.1 s steps), not continuous uniform.
7. **sb3 / sb7 / sb8 example session:** RZ070 01-29 (fallback rule), because RZ050 11-20 is not in
  trials_cleaned. That session exists in the pickles if you want pt2's session instead; it is a
  one-line change in `so_common.example_session`.
8. **Reward-rate unit:** fig1's "rew/s" is µl/s (5 µl per reward); sb4/sb5 label µl/s.
