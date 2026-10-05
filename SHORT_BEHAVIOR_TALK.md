# SHORT_BEHAVIOR_TALK.md — behavior figures for the Short-BG committee talk

**Written 2026-09-29 for the 2026-09-30 committee meeting.** Handoff to Claude Code, repo `luckycharm`.
Short BG only, no group comparisons. These slides come before the neural `smc_pt1`–`smc_pt5` figures
(cheerios, `behavior_neural/short_mc/`). Their job: introduce, as behavior, every quantity and
confound the neural slides rely on, so nothing there lands cold.

Sources: `behavior_summary_v2.md` (behavior results, retraction register) and `SMC_TALKING_POINTS.md`
(neural slides, shared statistics, numbers these figures must agree with).

---

## Decisions (defaults below; Rebekah to confirm)

| # | decision | default |
|---|---|---|
| D1 | pt2c / pt4c in the deck? | yes → sb7 (states) is Tier 1 |
| D2 | excess-wait definition | cheerios `smc_fig1_behavior.py`'s, ported verbatim; AR-controlled coefficient as a one-line convergent check only |
| D3 | trained window, behavior cohort | last 1/3 of sessions (`C.late_sessions`); early = first 1/3 |
| D4 | example session (sb3, sb7 a, sb8 a) | RZ050 11-20 (pt2's example session) if present in `trials_cleaned.csv`; otherwise the rule in sb3 |
| D5 | schematics | matplotlib drafts as editable SVG, for Rebekah to polish |
| D6 | BG-violation metric | the existing `analysis/fig1` definition, unchanged |

## Priority

- **Tier 1 (tonight):** sb1, sb2, sb4, sb8 — plus sb7 if D1 = yes.
- **Tier 2:** sb6, sb9, sb3.
- **Tier 3:** sb5.
- **Backup:** sbS1–sbS4.

**Talk order:** sb1 → sb2 → sb3 → sb4 → sb5 → sb6 → sb7 → sb8 → sb9 → `smc_pt1`.
Ends on "reward shortens the next wait; the previous outcome must be carried through the
background", which is pt1's question.

---

## 0. Inventory before plotting — print a short report; stop and report if a check fails

1. **Short cohort.** From `trials_cleaned.csv` / `sessions_cleaned.csv`, group `s`: expect 14 mice.
   Print mice, sessions per mouse, early- and late-third session counts.
2. **Recording sessions.** The Short-MC sets in cheerios: 26 sessions / 9 mice (per-unit) and
   16 sessions / 8 mice (decoders). Are these sessions in `trials_cleaned.csv`? Are the 9 mice among
   the 14? Print the overlap. sb5 and every "reproduce on the recording sessions" check depend on it.
3. **Lick times.** Locate per-trial lick timestamps (background, decision, consumption) for sb3, sb9.
4. **State labels.** Find the GLM-HMM labels read by `smc_pt2c_reward_by_state.py` and
   `smc_pt4c_wait_by_state.py`. Which sessions do they cover (recording sessions only, or all Short
   sessions)? Print the index → name map: **reactive** (behavior_summary_v2's "cue-aiming", state 0),
   **engaged**, **satiated**. Use these labels as they are. Do not refit.

## Global conventions

- **Data:** `/Users/rebekahzhang/data/behavior_data/exp2/trials_cleaned.csv` + `sessions_cleaned.csv`.
- **The mouse is the unit of evidence.** Per-mouse statistic → test across the 14 mice (exact paired
  Wilcoxon; two-sided floor p ≈ 1.2e-4 at n = 14). Never pooled trials.
- **Session-level quantities** (sb8's c): per-session value; mouse random intercept (REML) for the
  estimate; mouse-clustered wild bootstrap (one Rademacher sign per mouse, 5,000 draws) for CI and p;
  ICC and n_eff beside n. This is the neural slides' machinery (SMC_TALKING_POINTS §0), so the
  statistics read the same across the talk.
- **Misses:** at the 60 s cap for sb2 and sb4 (Figure-1 convention); excluded from sb6–sb9 and the
  backups. Say which in each legend.
- **n on every panel:** "14 mice" (behavior cohort) or "26 sessions / 9 mice" (recording sessions).
- **Sign:** reward → shorter wait is negative (c < 0), as in pt2c and pt5.
- **Names:** reactive / engaged / satiated. Never "cue-aiming".
- **Style:** import `smc_style` from cheerios, or copy its palette and sizes. After reward = blue,
  after omission = red (pt1/pt2). State colors as in pt2c/pt4c. Short amber `#ffb400` only on sbS3.
  Talk PNG by default; `VECTOR = True` for PDF/SVG.
- **Figures carry data and axis labels only.** Interpretation goes in the notes.
- **Every number is printed.** Each script prints every number the talking points use. Write
  `SB_TALKING_POINTS.md` in the SMC_TALKING_POINTS format (On the slide / Method / Say / Pushback),
  with numbers taken only from printed output.
- **Layout:** `analysis/short_talk/sb<k>_<name>.py [run|plot]`, results cached; figures to
  `figures/short_talk/`. Seed = `common.RANDOM_SEED`.
- **Do not use** (retracted or needs both groups; see the behavior_summary_v2 register):
  - the anchor-identity battery, and any "Short times from the last lick" claim;
  - Argument 2 phase-density and aim analyses;
  - the α rate-objective inversion;
  - the RF ladder (`trial_fraction_in_session` oracle and `KITCHEN` duplicates unfixed);
  - additive vs multiplicative;
  - median first lick;
  - GMM trial classification.

---

## sb1 — Task and trial structure (schematic, no data)

**Bridge.** Defines cue on, background, cue off, wait, decision lick, restart, consumption and previous
outcome. Introduces the 0.7 s analysis window used by every neural slide.

**Panels.**
- **a.** One clean trial on a time axis: cue on → background (bg_drawn ~ U[0.8, 1.2] s, uncued) →
  cue off → wait → decision lick → reward with probability p(wait) → 3 s consumption → next cue on.
  No ITI: `cue_on(n) = decision_lick(n−1) + 3.000 s`.
- **b.** A trial with one background lick. The lick restarts the background, which re-runs the same
  bg_drawn from that lick: `scheduled_cue_off = last_bg_lick + bg_drawn`.
- **c.** On both, shade the last 0.7 s before cue off and label it "analysis window". Annotate why it
  is lick-free: cue off only arrives after bg_drawn (≥ 0.8 s) with no lick.

**Notes.** Words must match the neural slides exactly (cue on, cue off, background, wait, decision
lick, consumption). Print, from the data, the fraction of trials with a lick inside the window
(SMC quotes 0.01 %).

## sb2 — Reward function and the optimum

**Bridge.** Why rewarded trials are the long ones (sb8, pt2b), and where the mice sit.

**Panels.**
- **a.** p(t) = 0.9·(1 − e^(−t/3)), t = wait from cue off, 0–15 s.
- **b.** Reward rate normalized to its max: rate(t) = p(t)·R / (t_bg + t + t_c), with t_bg = 1.0 s
  and t_c = 3 s (R cancels). Mark the optimum and the 95 %-of-max band. Add each mouse's late mean
  wait as a rug, with the group mean.

**Method and prints.**
- Numerical argmax on a 200,001-point grid; assert optimum = 3.859 ± 0.004 s.
- Late per-mouse mean waits, misses at cap: expect 2.13 ± 0.20 s.
- Print rate(mean wait) / max and the band.

**⚠ Two behavior_summary_v2 numbers do not transfer.**
- **The band.** The 95 % band [3.35, 7.47] s is Long's (t_bg = 5). Short's is roughly
  [2.55, 5.75] s by hand; compute it.
- **The 85 %.** "85 % of max at the mean wait" does not reproduce from rate(2.13)/max with
  t_bg = 1.0, which gives ~90 %. Find which definition gave 85 % (per-mouse ratios averaged? realized
  background?), print both, and flag for Rebekah.

**Pushback to prepare.** t_bg here is the drawn background; restarts make the realized one longer,
which moves the optimum. Also print the optimum computed from each mouse's realized mean background.

## sb3 — One session, every lick (the real-data version of sb1)

**Bridge.** Makes restarts, reactive licks and post-reward spillover concrete before they are named.

**Panels.**
- Example session (D4), licks aligned to cue off, −5 to +10 s. Rows are trials sorted by wait.
- Distinct marks for background licks, cue on, decision lick and consumption licks.
- A color strip for the previous outcome (blue/red), and the analysis window shaded.

**Fallback rule if RZ050 11-20 is absent.** Take the mouse with the median late median wait, then
that mouse's late session whose median wait is closest to its late median.

## sb4 — Mice learn the task (early vs late)

**Bridge.** The recordings come from competent behavior.

**Panels.**
- **a–f.** Early third vs late third, one paired line per mouse (14), group median on top:
  reward rate, miss rate, CV of wait, BG-violation rate, median wait, fraction rewarded.
- **g.** Learning curves over sessions for the first four metrics: thin per-mouse lines plus the
  LMM fit.

**Method.** Metrics exactly as in `analysis/fig1` (misses at cap). Stars = exact paired Wilcoxon,
early vs late, n = 14. Also print the Short log(session) LMM from `task2_stats.py`. Expected:
- reward rate p = 1e-3;
- misses p = 0.03;
- CV p = 3e-3;
- BG violations p = 0.09;
- median wait and fraction rewarded n.s.

**Say.** Reward rate goes up, misses go down, and timing tightens (CV down). Median wait and fraction
rewarded stay the same: the mice become more consistent, not longer.

**Pushback.** BG violations are significant early vs late, a trend under the maximal LMM (p = 0.09),
and front-loaded. Print both tests and show both; do not pick the favorable one silently.

## sb5 — The recording sessions are trained behavior (Tier 3)

**Bridge.** The neural sessions look like late training.

**Panels.** For reward rate, miss rate, CV, median wait and BG-violation rate: early (behavior cohort),
late (behavior cohort) and recording sessions (26 / 9), one point per mouse.

**Depends on** step 0.2. If the recording mice are not among the 14, compare the recording sessions
with the 14-mouse late distribution and say so in the legend.

## sb6 — The wait distribution

**Bridge.** The variable the decoders predict. Plants pt4b's 1.5 s and 5 s cuts and the long tail.

**Panels.**
- **a.** Late-session wait distribution on a log axis: per-mouse densities (thin) and the cohort
  density, with vertical lines at 1.5 s and 5 s.
- **b.** Per-mouse Hartigan dip test on log wait; expect 14/14 non-unimodal.
- **c.** The same distribution on the recording sessions.

**Prints.**
- Fraction of trials under 0.5 s, 1.5–5 s and over 5 s.
- The over-5 s trials' share of excess-wait variance. pt4b quotes 12 % of trials carrying 69 % of
  the variance in the median recording session; reproduce it on the recording sessions.

**Do not** fit or draw mixture components, or classify trials as reactive.

## sb7 — Behavioral states (Tier 1 if pt2c / pt4c are in)

**Bridge.** Introduces reactive / engaged / satiated before pt2c and pt4c. Shows within-session
drift, which is why every neural model includes trial number and every null is a circular shift.

**Panels.**
- **a.** Example session: every trial's wait (log axis), colored by state.
- **b.** Wait distribution per state (log axis).
- **c.** Per state: P(stay), mean dwell in trials, and fraction of trials.
- **d.** Per state: position in the session (fraction of the session elapsed).
- **e.** Per state: precision. Use the GLM-HMM emission noise pt4c quotes (0.50 engaged,
  0.94 reactive, 0.76 satiated) and reproduce it.
- **f.** (optional) Per state: BG licks per trial and fraction rewarded.

**Method.**
- Labels from step 0.4; do not refit.
- Compute c–f Short-only, per mouse → across mice. behavior_summary_v2's dwell times
  (1.8 / 7.4 / 52 trials) and Friedman tests are pooled over 31 mice; do not quote them.
- If the labels cover only recording sessions, run on those and state n.

**⚠ Pushback to prepare: "Why three states in Short?"**
- Held-out prediction picks K = 3 (30/31 mice, pooled).
- Reproducibility (ARI) prefers K = 2 in Short, whose states overlap (0.48 / 1.71 / 3.95 s).
- If saved per-mouse CV log-likelihoods exist, print the Short-only count of K3 > K2. Do not refit.

**Do not** duplicate pt2c a (reward's effect per state); it is on the neural slide.

## sb8 — Reward shortens the next wait, once regression to the mean is removed

**Bridge (the most important one).** This is the behavioral effect the neural chain explains. It
plants pt2b's objection (the previous wait predicts the previous outcome) and defines excess wait,
the target of pt3–pt5.

**Panels.** Port `cheerios/behavior_neural/short_mc/smc_fig1_behavior.py` (MC-only version) and run it
on the behavior cohort:
- **a.** Example session: waits in trial order, with the moving median that defines excess wait.
- **b.** The confound: wait on trial n−1 split by its outcome (rewarded trials are the long ones),
  with sb2's p(t) overlaid.
- **c.** Three contrasts on one scale, each beside its null:
  - raw, after reward − after omission;
  - Δw (trial to trial), beside the analytic regression-to-the-mean expectation;
  - excess wait, beside the circular-shift null.
- **d.** Per-session c grouped by mouse, with the mouse-clustered estimate and CI. Behavior cohort
  (late sessions) and recording sessions side by side.

**Method.** Excess wait and c exactly as the cheerios script computes them (canonical: SMC LOG §3c):
- w̃_n = w_n − median{w_k : |k − (n−1)| ≤ 50}, a centered 100-trial moving median at the previous
  trial;
- per session, w̃_n = c0 + c·R_{n−1} + c_t·n.

Port verbatim, including how misses and session/block boundaries are handled. Do not re-derive.

**Checks (assert).** On the 26 recording sessions the port must reproduce the cheerios numbers:
- raw −0.20 s (p = 0.59);
- naive Δw −2.87 s;
- excess −0.50 s (p < 0.002).

If the recording sessions are not in the behavior data, run the cheerios script and compare against
its cached output.

**Prints.**
- c on the behavior cohort, late third and all sessions.
- c on the 26 per-unit sessions and on the 16 decoder sessions. pt5 quotes −0.75 s on its set;
  print both so the talk can reconcile −0.50 and −0.75.
- k of n mice and sessions with c < 0.

**Convergent check (one line, not a panel).** Per-mouse AR-controlled coefficient on all consecutive
pairs: w(n) = a + b·w(n−1) + c_AR·R_{n−1} + ε. Flip the sign to match; behavior_summary_v2 reports
omission → longer, +665 ms, 12/14. Use all pairs, not clean good→good (that filter is a collider).

**Say.** Raw waits after reward and after omission barely differ. The naive trial-to-trial
difference is mostly regression to the mean, because rewarded trials are the long ones. Once that
is removed, reward shortens the next wait.

## sb9 — After a reward, licking spills into the background

**Bridge.** The lick-recency confound raised in the pt1/pt2 pushback, introduced as behavior.

**Panels.**
- **a.** Lick PETH aligned to cue on (= end of the previous consumption window), split by previous
  outcome; per-mouse mean ± SEM.
- **b.** Time from the last lick to cue off, by previous outcome, one paired line per mouse. Expect
  ~1.3 s vs ~3.3 s; p13 quotes 1.28 / 3.30 s on the recording sessions, so reproduce it there.
- **c.** P(≥ 1 background lick | previous outcome), paired per mouse; expect 0.61 vs 0.39.

**Method.** Late sessions; per mouse → paired Wilcoxon across 14. Reuse the definitions in
`reward_spillover.py` / `consumption_spillover.py`.

**Say.** The analysis window never contains a lick, but how long ago the last lick was depends on the
previous outcome. That is a behavioral fact the neural controls have to face.

---

## Backup slides

**sbS1 — Reward-history kernel.**
- Per session: w̃_n = c0 + Σ_{k=1..5} c_k·R_{n−k} + c_t·n; per mouse → across mice; all lags on one
  axis.
- Bridge: behavior depends mainly on the last outcome, which is what pt1–pt2 decode. Pairs with p11.

**sbS2 — Scalar timing, Short only.**
- Rerun `test5_scalar_weber.py`, `test5b_scalar_robust.py` and `test5c_scalar_by_state.py` on Short
  only: SD vs mean across state × outcome × reward-context cells, the CV-vs-mean slope, and core CV
  (trimmed / MAD).
- Answers "timing, or just a latency?". The behavior_summary_v2 numbers are pooled; recompute.

**sbS3 — Long-BG context.**
- Reuse the existing Fig 1 group-difference figure; no recompute.
- Keep it for "why do they undershoot?": the rate-objective account is identified only by the group
  difference.

**sbS4 — A rate-optimal agent is rejected.**
- Reuse the existing generative-model figure or table, Short column: held-out M_optimal −1.945 vs
  M_full −1.479 nats/trial; predicted restart rate 0.00 vs 0.47 in the data.
- Own that M_cueoff is not beaten on likelihood.

---

## Consistency checklist (before handing figures back)

- [ ] Every "reactive" says reactive; no "cue-aiming" anywhere.
- [ ] Reward's effect is negative throughout.
- [ ] sb8's port reproduces cheerios' −0.50 s on the 26 recording sessions.
- [ ] sb7 uses pt2c's labels (same file, same counts).
- [ ] No number pooled over 31 mice appears on a Short slide.
- [ ] Every panel says "14 mice" or "26 sessions / 9 mice".
- [ ] sb2 prints Short's own 95 % band and flags the 85 % discrepancy.
- [ ] `SB_TALKING_POINTS.md` has one section per figure, numbers from printed output only.
