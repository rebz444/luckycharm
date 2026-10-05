# GLM-HMM — Summary & K-decision dossier

Reference for the engagement-state model behind Figure 2. Captures **what the model is**, the
**pipeline/variants** (which label file is which), the **model-selection data**, the **state
profiles**, the **committed falsifier**, how the labels **wire into the behavior tests (3/4/5)**,
and the full **K = 2 vs K = 3** evidence for the (still-open) decision.

Numbers are from the shipped result files (`.../behavior_data/analysis/results/`); the strategy
figure uses the **`_alltrials` (Gaussian log-wait, uncapped)** labels unless noted.

---

## 1. What the model is

- **Engine:** self-implemented, `analysis/fig2/glmhmm.py`. Two emission families:
  - **`GaussianGLMHMM`** — continuous emission on **z-scored log(wait)** (the magnitude model). Each
    latent state has its own linear **GLM** mapping inputs → mean wait, its own σ, plus Markov
    transitions. Fit by EM (best of restarts). **This is what the strategy labels use.**
  - **`BernoulliGLMHMM`** — binary emission (direction / short-vs-long). task6's *primary*.
- **Inputs (per-state GLM, pre-decision):** `log_prev_wait`, `prev_rew1`, `prev_rew2`, `prev_rew3`,
  `roll_rr` (rolling recent reward rate), `bg_length`, within-session index.
- **Sequence unit:** one **block** (`mouse × dir × block_num`) = one Markov chain.
- **K selected per mouse by SESSION-held-out cross-validated log-likelihood** (not assumed).

---

## 2. Pipeline & variants — which file is which

Two fit scopes and three emission targets exist; **be explicit about which labels are in play.**

| Script | Emission | Data scope | Output labels |
|---|---|---|---|
| `task6_glmhmm_modes.py` (TARGET=`direction`) | Bernoulli direction | capped (`trials_cleaned`, sess 0–70) | `trial_modes.csv` |
| `task6_glmhmm_modes.py` (TARGET=`short_long`, current default) | Bernoulli short/long | capped | `trial_modes_shortlong.csv` |
| `task6_glmhmm_modes.py` (TARGET=`logwait`) | **Gaussian log-wait** | capped | `trial_modes_logwait.csv` |
| **`run_alltrials_labels.py`** | **Gaussian log-wait** | **uncapped (all sessions 0–98)** | **`trial_modes_k2_alltrials.csv`, `trial_modes_k3_alltrials.csv`** |

- **Figure 2 / fig2_v3 uses the `_alltrials` files** (Gaussian log-wait, uncapped), filtered to
  last-1/3, joined on `mouse/dir/block_num/session_trial_num` (98% coverage). States are **ordered by
  mean wait** (0 = shortest) in these files, so "state 0/1/2" is a wait ordering, not a validated
  identity (see §5).
- CV model-selection numbers below are from the **capped `_logwait`** run (`task6`); qualitative K
  story is the same across scopes and emissions.
- Companion files per fit: `k{2,3}_alltrials_stability.csv` (ARI), `k{2,3}_alltrials_behavior.csv`
  (state profiles), `k{2,3}_alltrials_weights.csv` (GLM weights).

---

## 3. Model selection — which K?

**Held-out CV log-likelihood (does K=3 predict better?)** — `task6_model_selection_logwait.csv`, n=31:

| | mean CV log-lik |
|---|---|
| null (marginal) | −1.419 |
| 1-state GLM | −1.312 |
| **K = 2** | −1.261 |
| **K = 3** | **−1.225** |

- **K = 3 wins in 30/31 mice** (logwait; 31/31 for direction) — Long 17/17, Short 13/14. Mean lift
  K3 over K2 = **+0.036** nat/trial (median +0.037).
- **States help over a single GLM:** K2 **+0.051**, K3 **+0.087** over the 1-state GLM → *both* add
  real structure; **K=3 adds more** (not "no help").
- States are **sticky/contiguous:** Viterbi stickiness **0.87** vs chance 0.43 (not flickering).
- Predictability is **modest**: pseudo-R² ≈ **0.137**.

**Stability (reproducibility ARI across random inits)** — `k{2,3}_alltrials_stability.csv`:

| | pooled (31 mice) | Short | Long |
|---|---|---|---|
| **K = 2** | 0.612 | **0.659** | 0.574 |
| **K = 3** | **0.665** | 0.594 | **0.723** |

- **Pooled, K=3 is slightly more stable** (0.665 vs 0.612). Per group it **splits**: Short more
  reproducible at K=2, Long at K=3. Both are only *moderate* (0.5–0.7).
- ⚠️ **CORRECTION to the record:** the memo / earlier Test-3/4/5 notes cite *"stability favors K=2,
  0.72 vs 0.62."* This is **mis-attributed** — **0.72 is the K=3-*Long* ARI**, and pooled K=3 wins.
  Fix wherever it appears.

**Net:** the *statistical* criteria (CV log-lik + pooled ARI) lean **K=3**, not K=2.

---

## 4. State profiles (all trials, `_alltrials`)

Columns: occupancy, mean wait (s), reward rate, mean session position (0–1), next-trial miss rate
(disengagement), bg-licks (impulsivity).

**K = 2** — a clean 2-population split:

| grp | state | occ | wait | rew | pos | next-miss | bg-licks |
|---|---|---|---|---|---|---|---|
| Short | 0 reactive | .43 | 1.22 | .23 | .47 | .001 | 1.83 |
| Short | 1 timed | .57 | 2.67 | .42 | .52 | .002 | 1.71 |
| Long | 0 reactive | .40 | 1.91 | .30 | .44 | .005 | 4.46 |
| Long | 1 timed | .60 | 4.82 | .50 | .55 | .015 | 3.20 |

**K = 3**:

| grp | state | occ | wait | rew | pos | next-miss | bg-licks |
|---|---|---|---|---|---|---|---|
| Short | 0 reactive | .21 | 0.48 | .11 | .45 | .001 | 1.77 |
| Short | 1 engaged | .50 | 1.71 | .35 | .48 | .000 | 1.94 |
| Short | 2 satiated? | .30 | 3.95 | **.48** | **.59** | **.006** | 1.23 |
| Long | 0 reactive | .11 | 0.62 | .11 | .41 | .003 | 4.90 |
| Long | 1 engaged | .51 | 1.99 | .38 | .44 | .001 | 4.31 |
| Long | 2 satiated? | .38 | 6.53 | **.58** | **.62** | **.025** | 2.64 |

- **Reactive** (state 0): shortest wait, lowest reward, most bg-licks (Long) = impulsive.
- **K=3 state 2 is ambiguous:** it has the **highest reward rate** (reads like the *best* timer) yet
  the **latest session position + highest next-miss** (reads satiety/disengagement). "satiated" is a
  label of convenience — the profile is a best-timer/satiety mix.

---

## 5. The committed falsifier (state *identity* is weakly supported)

task6 carries a pre-declared falsifier (docstring §7): **if the recovered states do not differ in
their reward-history GLM weights, the reactive-vs-engaged distinction is unsupported.**

- Each state → `hist_norm` = ‖GLM weights on `prev_rew1–3`, `roll_rr`‖. Falsifier **trips if the
  across-state range < 0.2**.
- **Result:** mean across-state range = **0.149 (< 0.2) → triggers for 25/31 mice**; the
  lowest-history-weight state is the shortest-wait state in only **3/31**.
- **Interpretation:** for most mice the states differ by **wait *level*, not by distinct
  history-dependent *computation*.** So "reactive / engaged / satiated" (which implies different
  history sensitivity) is **not well supported per-mouse** — read them as short/medium/long-wait
  modes with correlated reward-rate/position differences. Caveat applies to **both K**.

---

## 6. How the labels feed the behavior tests (fig2_v3)

- **Test 3 — clean-timed target** (last-1/3, good trials; per-mouse median / mean of `time_waited`):
  no Short state's median reaches its optimum (3.86). All states:

  | | state 0 | state 1 | state 2 | opt |
  |---|---|---|---|---|
  | K=2 Short | 0.49 / 1.40 | 1.73 / 2.72 | — | 3.86 |
  | K=2 Long | 0.97 / 2.17 | 3.01 / 5.82 | — | 5.03 |
  | K=3 Short | 0.23 / 0.45 | 1.10 / 1.69 | 2.47 / 3.57 | 3.86 |
  | K=3 Long | 0.22 / 0.63 | 1.68 / 2.12 | 3.80 / 7.39 | 5.03 |

  The A-vs-B call for Short is **K-sensitive**: K=2 → clearly short (A); K=3 + *mean* → Short state 2
  nears optimum (weakens A). By robust *median*, Short undershoots at both K.
- **Test 4 — anchors by state:** every state is organized by a **self-generated** anchor that
  **flips with outcome** (reward→`last_reward`, omission→`last_consumption`); never cue_off. K=3's 3rd
  state flips the same way → **not a distinct anchor-strategy**. (Caveat: the cross-anchor CV
  "cue_off worst" claim is confounded by anchor mean — the load-bearing evidence is the outcome flip /
  within-anchor SD-by-outcome, not cross-anchor CV.)
- **Test 5c — precision by state:** scalar form in every state; **precision is engagement-gated in an
  inverted-U** — tightest in the **engaged** state (Weber b ≈ 0.7), looser in reactive (impulsive,
  b ~1.7–2.2) and satiated (b ~1.1). Needs K=3 to expose the 3-level gradient.

---

## 7. K = 2 vs K = 3 — the dossier

**Case for K = 2**
- Cleaner **2-population strategy** (impulsive/reactive vs reward-timing) → matches the Fig 2 thesis.
- **Memo criterion 2:** the K=3 3rd state differs mainly by reward-rate/position/next-miss and flips
  its anchor like the others → a **satiety/engagement sub-axis, not a distinct strategy**.
- **Short** is more reproducible at K=2 (ARI 0.66 vs 0.59).
- Avoids the ambiguous "satiated" state and the falsifier that trips for 25/31 mice.
- Unambiguous A/B call: Short's clean-timed target undershoots on both median *and* mean (14/14) → **A**.

**Case for K = 3**
- **Better held-out fit, ~unanimously** (30/31 mice; the CV-protected criterion) and **more stable
  pooled** (0.665 vs 0.612).
- Three **behaviorally distinguishable, sticky** states; Long more reproducible at K=3 (0.72).
- Only K=3 exposes the **engagement-gated inverted-U in timing precision** (Test 5c).
- Pulls satiety/late-session trials out of the timed state (Test 3: Short mean rises toward optimum).

**Cross-cutting caveats**
- ARIs only moderate (0.5–0.7) at both K; predictability modest (pseudo-R² 0.14).
- The **falsifier trips for 25/31** → the reactive/engaged *identity* (history-distinct programs) is
  weakly supported at either K; states are more wait-level than computation-distinct.
- Labels are the **uncapped** fit; CV-selection numbers are from the **capped** run (same story).

---

## 8. Corrections to fold into the notes

1. Replace **"stability favors K=2 (0.72 vs 0.62)"** everywhere → pooled ARI **K=2 0.612 / K=3 0.665**
   (per-group split; 0.72 was K=3-Long). It does **not** favor K=2.
2. **K=3 does help over a single GLM** (+0.087 > K=2's +0.051) — earlier table showed a blank.
3. Add the **falsifier caveat** (states differ by wait level, not history weights; 25/31 trip) to any
   place that leans on "distinct reactive/engaged/satiated programs."

---

## 9. Decision status — OPEN

- **Statistical fit → K=3** (CV log-lik 30/31; pooled ARI 0.665 > 0.612).
- **Strategy parsimony / interpretability → K=2** (clean 2-population; 3rd state = satiety sub-axis;
  falsifier weak).
- **Stability → K=3 pooled, but group-split** (Short→K2, Long→K3).

A **hybrid** is viable: K=2 as the primary strategy figure, K=3 where the engagement gradient is the
point (Test 5c), stating in-text that K=3 fits better by CV and K=2 is a parsimony choice. **To be
decided by Rebekah.** If the K=3 3rd state's *strategy* distinctness needs settling, run it through the
confound-free anchor tools (within-anchor SD-by-outcome + alignment peakedness), not cross-anchor CV.
