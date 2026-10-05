# Behavior analysis brief — Figures 1 & 2

**Audience:** Claude Code working inside the `luckycharm` behavior repo.
**Purpose:** Build everything needed for **Figure 1 (novel task + learnability)** and **Figure 2 (behavioral strategy)** of a paper (target: *Current Biology*).
**How to use this doc:** Read it fully before writing code. It defines the task, the data, the analyses, and — most importantly — the non-negotiable methodological constraints. If an instruction here conflicts with something you find in the repo, stop and ask rather than guessing.

---

## 0. Operating principles (non-negotiable)

These are the rules that keep the science honest. Violating one silently is worse than not doing the analysis.

1. **Per-mouse, never pooled-trial, for any statistic or claim.** Fit/compute per mouse, then aggregate across mice (mean ± SEM, or a mixed-effects model with mouse as a random effect). Pooling all trials inflates n and fakes significance.
2. **No leakage when predicting wait time.** Every predictor must be available *before* the decision lick. Allowed: previous trial(s) outcome, previous wait, this-trial background length, background-period licks/restarts, rolling recent reward rate, within-session trial index. Forbidden: anything from the current wait period, the current decision, or the current reward.
3. **History must beat a trivial baseline to count.** Predicting the current wait partly from the previous wait is mostly autocorrelation + regression-to-the-mean (R2M). The meaningful result is that **outcome history adds predictive power over an AR(1) + R2M baseline** (cross-validated). Report the delta, not the absolute fit.
4. **Target ladder.** Primary target = **direction (longer/shorter than last trial)** or **per-mouse wait quartile** — both robust and transformation-free. Continuous **log(wait)** is the stretch target, not the default. Continuous wait being hard to predict is expected; predicting direction/quartile is still a complete result.
5. **Trial-typing tool is a GLM-HMM, not a GMM.** A plain GMM was already tried and is not a reliable classifier here. Use an input-driven HMM with GLM emissions (Ashwood/Pillow style), which defines states by *how features map to behavior* and respects temporal contiguity.
6. **Pre-registration before code.** The analysis definitions and falsifiers in §6–§8 are committed in advance. Do not redefine a target, threshold, or state count mid-analysis to chase a result. If something needs to change, flag it explicitly and explain why.
7. **Conservative claims.** When you write up a result, label it confirmed / provisional / negative. State limitations. Do not over-read. A null or unimodal result is a real, reportable finding here, not a failure.
8. **Trained behavior only for the main analyses.** The behavior cohort contains many training sessions from mice awaiting (or never receiving) recording. Figure 2 and all strategy claims use **trained behavior = each mouse's last 1/3 of sessions** (the proxy that replaced the dropped expert criterion — see §5 amendment), reported alongside an all-sessions version.

---

## 1. Task paradigm (context you need to read the columns)

A novel **probabilistic time-investment** task in mice. Each trial has three periods:

```
cue_on ───── BACKGROUND ─────► cue_off ───── WAIT ─────► decision ──── CONSUMPTION (3 s) ──► next trial
        (light ON, licks       (light OFF,        (first lick =
         restart the BG)        no licks)           decision)
```

- **Background (BG):** visual cue on. Licks during BG restart the BG timer (same drawn duration; mouse not informed). Experienced BG can exceed the drawn duration.
- **Wait:** cue off. The longer the mouse waits, the higher the reward probability. **First lick = decision.** No licks occur between cue_off and decision by definition.
- **Reward probability:** `p(t) = 0.9 * (1 - exp(-t/3))`, where `t` is wait time since cue_off. Max wait 60 s; miss trial if no lick within 60 s.
- **Consumption:** fixed 3 s after the decision lick; reward delivered probabilistically per `p(t)`.

**Two between-subjects groups** (same reward function, different background):
- **Short BG:** mean BG ≈ 1 s (±20% uniform).
- **Long BG:** mean BG ≈ 5 s (±20% uniform).

**Optimal wait** (maximize reward rate `rate(t_w) = p(t_w)*R / (t_bg + t_w + t_c)`, with `R = 5`, `t_c = 3 s`, `t_bg` = 1 (Short) or 5 (Long)):
- Short BG optimal ≈ **3.86 s**; Long BG optimal ≈ **5.03 s**.
- Empirical group means ≈ **2.08 s (Short)**, **4.29 s (Long)** — both undershoot. Reproducing/explaining this undershoot is a Figure 2 goal (working hypothesis: the undershoot is a *mixture artifact* — see §7).

---

## 2. Data

**Unit of analysis:** the trial-level dataframe produced by `luckycharm` preprocessing (one row per trial).

**[CONFIRM IN REPO — ask Rebekah if unclear]** Locate the existing data loader / trial-dataframe path. Do **not** reimplement parsing from raw events; reuse the repo's loader. Record the path and format you used at the top of each script.

Key columns (names from the project's column reference — confirm against the actual dataframe):

| Column | Meaning |
|---|---|
| `time_waited` | cue_off → decision (the **wait**; primary timing variable) |
| `time_waited_since_cue_on` | cue_on → decision (includes background) |
| `time_waited_since_last_lick` | last_lick → decision (can span trials) |
| `reward` | current-trial reward (0.0 or 5.0) |
| `previous_trial_reward` | previous-trial reward (0.0 or 5.0) |
| `miss_trial` | True if no decision within 60 s |
| `bg_length` | background duration cue_on → cue_off (includes restarts) |
| `trial_time` / `decision_time` | within-trial times relative to cue_on |

You will likely also need: mouse ID, group (Short/Long BG), session ID, within-session trial index, and a count of background-period licks/restarts (derive if not present). **[CONFIRM]** which of these exist vs. need deriving.

Scale (sanity check your loads against this): 31 mice, 1,566 sessions, ~593,721 trials total (Short: 14 mice / 290,400 trials; Long: 17 mice / 303,321 trials).

---

## 3. Environment & repo conventions

- Inspect the repo structure first. Follow existing conventions for where scripts, outputs, and figures live. If none exist, create `analysis/fig1/`, `analysis/fig2/`, `results/`, and `figures/`.
- Python. Expected stack: `numpy`, `pandas`, `scipy`, `statsmodels`, `scikit-learn`, `matplotlib`. For the GLM-HMM, use `ssm` (Linderman lab) or an equivalent input-output HMM library — **[CONFIRM]** which is acceptable / installable before depending on it.
- Reproducibility: set and record random seeds; save model parameters and the exact data path/filter used; write intermediate outputs (e.g., per-session metric tables, fitted models) to `results/` so figures can be regenerated without refitting.
- Do not modify or break the existing preprocessing pipeline. New analysis code is additive.
- One self-contained script per analysis task, plus a short markdown note in `results/` summarizing what it found (confirmed/provisional/negative + key numbers).
- Commit incrementally with clear messages.

---

## 4. How to work (protocol)

For each task below: (1) confirm the data fields you need exist; (2) propose your approach briefly and note any deviation from this doc; (3) implement; (4) produce the figure/output **and** a 3–5 line results note labeling the finding's status; (5) flag anything surprising or any result that would change the plan. Do not proceed to interpretation beyond what the test supports.

---

## 5. Figure 1 — Novel task + learnability

> **AMENDMENT (post-analysis, agreed with Rebekah — logged per §0.6).** Figure 1 is
> now organized around **three points**: (1) task mechanics + reward function (Task 1),
> (2) mice learn the novel task (Task 2 learning curves), (3) **Short vs Long groups
> wait significantly different amounts** under the same reward function (new
> *Group difference* analysis — see below; the result that motivates Figure 2).
>
> **Task 3 (expert/plateau criterion) is dropped.** No clean novice/expert metric
> emerged, and it is unnecessary: neural data is late-session only and learnability is
> shown by the curves themselves. Wherever "trained behavior" is needed (Task 1
> empirical waits, group difference, all of Fig 2) we use each mouse's **last 1/3 of
> sessions** as the trained-behavior proxy (`fig1/common.py:late_sessions`). The
> §0.8 / §6 "expert_sessions.csv gates Figure 2" requirement is **superseded** by this
> last-1/3 proxy. Sections 5/6/8 below are kept for the original record.

Goal: establish that the task is novel and that mice learn it.

**Task 1 — Task characterization.**
- Verify the optimal-wait values numerically from `p(t)` and the rate function (should recover ≈3.86 s Short, ≈5.03 s Long). Plot `p(t)` and `rate(t_w)` per group with the optimum marked.
- Verify empirical group-mean waits on the trained-behavior proxy (**last 1/3** of each mouse's sessions). **Result:** Short **2.13 ± 0.20 s**, Long **4.44 ± 0.44 s** (≈ brief's 2.08 / 4.29); both undershoot the optimum (Short −1.72 s, Long −0.58 s). Figure `task1_empirical_waits.png`.
- Acceptance: optimum derivation matches within rounding; a clean task-schematic-supporting panel set. **CONFIRMED.**

**Task 2 — Learning curves.**
- Per mouse, per session (ordered by training day), compute: median `time_waited`, fraction rewarded, miss-trial rate, BG-violation rate (BG licks/restarts per trial), and CV of `time_waited`.
- Plot each metric across training days, per group (mean ± SEM across mice). This is the "mice acquire the novel task" result.
- **Figure-1 panel:** compact 1×4 early-vs-late box (`task2_early_vs_late_box_4panel.png`) of **BG-violation rate, reward rate, miss rate, CV of wait** (per-group phase LMM stars). Reward rate ↑ and miss rate ↓ in both groups; Short additionally sharpens timing (CV ↓), Long suppresses BG licking (BG-violation ↓). Full 6-metric grid + over-sessions curves also produced.
- Acceptance: per-group acquisition curves showing change then plateau. **CONFIRMED.**

**~~Task 3 — Expert / plateau criterion~~ — DROPPED (see §5 amendment).**
- Removed: no clean novice/expert metric, and not needed (neural data is late-session only; learnability shown by the curves). Replaced by the **last-1/3 trained-behavior proxy** (`fig1/common.py:late_sessions`) wherever trained behavior is required. `task3_expert_criterion.py` and `expert_sessions.csv` no longer exist.

**Group difference — Short vs Long wait time (the third Figure-1 point).**
- Claim: under the **identical reward function** (only background differs), the two groups wait significantly different amounts → mice adapt wait to background context. Motivates Figure 2.
- Between-subjects (14 vs 17 mice) → the **mouse** is the unit; per-mouse Mann-Whitney U / Welch t on per-mouse mean waits.
- **Result (CONFIRMED):** late sessions Short **2.13** vs Long **4.44 s**, MWU **p=2.4e-5** (all-session p=1.4e-5; identical effect → robust). 3-panel figure `group_wait_difference.png`: (A) per-mouse box (late) + bracket, (B) full-progression session time-course (gap stable across training), (C) pooled-trial wait KDE per group. Corroborated by the trial-level LMEM in `7_LMEM.ipynb` (group effect controlling for session). Code `group_difference.py`.

---

## 6. Figure 2 — Behavioral strategy

Goal: show behavior is lawful, reward-history-driven, and decomposes into interpretable modes. **Trained behavior** = the last-1/3 proxy (no expert criterion; see §5 amendment); analyses report both all-sessions and last-1/3 session-sets.

**Task 4 — Wait-time distribution decomposition.**
- Per mouse, per group: KDE/histogram of `time_waited`. Overlay the reward-rate optimum (3.86 / 5.03 s).
- Test multimodality (e.g., Hartigan dip test). **Falsifier:** if distributions are unimodal, there is no separable reactive mode — report that and treat the mode story as unsupported.
- If multimodal, fit a 2–3 component mixture (Gaussian on log-wait, or ex-Gaussian). Report per-mouse reactive fraction and timed-mode location.
- Test (descriptively, do not over-claim) whether the timed-mode mean ≈ optimum while the overall mean undershoots — the "undershoot is a mixture artifact" hypothesis.
- Acceptance: per-mouse distribution panels + dip-test results + (if applicable) mixture fits with reactive fraction and timed-mode location.

**Task 5 — Reward-history dependence (Stage-1 predictive model).**
- First, locate and reuse the existing **ΔT asymmetry / R2M-corrected** result in the repo (omission updates > reward updates). Do not reimplement R2M; reuse the existing implementation. Surface it as a Figure 2 panel.
- Then build the Stage-1 predictive model, per mouse:
  - **Targets (ladder):** primary = direction (longer/shorter than last) via logistic regression, and/or per-mouse wait quartile; stretch = `log(time_waited)` via linear regression.
  - **Predictors (pre-decision only, per §0.2):** `previous_trial_reward` (and 2–3 trials back), previous `time_waited` (AR term), this-trial `bg_length`, BG violations, rolling recent reward rate, within-session trial index.
  - **Baseline vs test (per §0.3):** baseline = AR(1) (+R2M handling) only; test = baseline + outcome history. Compare **cross-validated** performance (log-loss/AUC for binary; R² for continuous). The result is whether history adds.
- Acceptance: per-mouse cross-validated Δ(performance) for adding history, aggregated across mice with uncertainty. Clearly state whether history beats baseline.

**Task 6 — Trial-type modes (Stage-2 GLM-HMM).**
- Proceed only if Task 4 shows separable modes. (If not, document and stop here — modes are a sharpener, not a requirement.)
- Fit an input-driven HMM with GLM emissions, per mouse:
  - **Emissions:** binary (direction) first — standard Bernoulli GLM-HMM. Continuous (log-wait, Gaussian/AR emission) as a follow-up only if the binary version recovers clean states.
  - **Inputs:** the same pre-decision predictors as Task 5.
  - **State count:** compare K = 2 and K = 3 via cross-validated log-likelihood; do not assume 3.
  - Expect states to correspond to reactive (intercept-dominated), engaged (outcome-weighted), and possibly satiated (late-session). Verify states form temporally contiguous blocks.
- **Falsifier (committed):** if the recovered states do **not** differ in their outcome-history weights, the reactive-vs-engaged distinction is not supported — report this and do not force a 3-state interpretation.
- Output: per-trial state labels saved to `results/trial_modes.{csv,parquet}` (these feed the neural decoder later), plus per-state weight vectors.
- Acceptance: fitted per-mouse models, model-selection result for K, per-trial labels, and an explicit statement of whether the falsifier was triggered.

---

## 7. Pre-registered falsifiers (summary)

- **Mode separability (Task 4):** unimodal wait distributions ⇒ no reactive mode; abandon the mixture/mode framing for that mouse/group.
- **History dependence (Task 5):** if adding outcome history does not beat the AR(1)+R2M baseline out-of-sample, the "reward-history-driven" claim is not supported.
- **State structure (Task 6):** if GLM-HMM states do not differ in outcome-history weights, the trial-type story is dead — report the negative result.

---

## 8. Outputs to hand back

- ~~`results/expert_sessions.csv`~~ — removed; "trained behavior" = last-1/3 proxy (§5 amendment), computed on the fly via `fig1/common.py:late_sessions`.
- `results/trial_modes.csv` (+ `_k2_alltrials` / `_k3_alltrials`) — per-trial mode labels, keyed by mouse/session/trial so the neural pipeline can join on them.
- Figure-ready panels for Fig 1 (task, learning curves, **group difference**) and Fig 2 (distributions, history-dependence, modes).
- `results/behavior_summary.md` collecting each task's finding with confirmed/provisional/negative labels and the key numbers (kept current).

---

## 9. Items to confirm with Rebekah before/while coding

- Exact trial-dataframe path/format and the canonical loader function in `luckycharm`.
- Which columns already exist vs. need deriving (BG-violation count, within-session trial index, session/training-day ordering).
- Acceptable GLM-HMM package (`ssm` vs. alternative) and environment constraints.
- Whether a `CLAUDE.md` already exists in the repo (if so, fold §0 and §3 into it; otherwise this file can sit at repo root and be referenced).
