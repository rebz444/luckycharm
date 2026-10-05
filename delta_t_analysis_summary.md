# Trial-to-Trial ΔT Analysis

**Script:** `delta_t_analysis.py`
**Framework:** Hamilos 2025
**Data source:** `trials_training_filtered2.csv` (produced by the `session_processing_helper.py` pipeline)

---

## What it measures

Trial-to-trial **timing updates**. The core quantity is:

> **ΔT(n) = T(n+1) − T(n)** — how much later (+) or earlier (−) the mouse licks on the *next* trial compared to the current one.

ΔT is stratified by the **outcome of trial n** to ask: *does a rewarded vs. unrewarded trial systematically shift the next wait time?*

---

## Key design choices

### 1. Configurable timing anchor
T(n) can be referenced to five different events. The default is `cue_off` (= start of the wait period). The `__main__` block loops over **all five** anchors and regenerates every figure for each.

| Anchor            | Column                              |
|-------------------|-------------------------------------|
| `cue_on`          | `time_waited_since_cue_on`          |
| `cue_off` (default)| `time_waited`                      |
| `last_reward`     | `time_waited_since_last_reward`     |
| `last_lick`       | `time_waited_since_last_lick`       |
| `last_lick_bout`  | `time_waited_since_last_lick_bout`  |

### 2. Outcome stratification (`derive_outcome`)
- **`rewarded`** — reward > 0
- **`not_rewarded`** — reward == 0 and not a miss
- **`miss`** — `miss_trial == True`; **excluded** from the stratified analysis

### 3. Regression-to-the-median (R2M) correction — the crux

A naive ΔT is biased: extreme waits are followed by more typical ones just by statistical regression, independent of any learning. So an expected R2M baseline is computed and subtracted:

> **excess_ΔT = ΔT − R2M**

Three R2M estimators are implemented and compared:

| Method | Estimator | Description |
|--------|-----------|-------------|
| **A** | Decile medians | R2M = median(wait in that decile) − T(n) |
| **B** | Bootstrap decile | Same as A, but the decile median is bootstrapped (1000 draws) |
| **C** | Moving median | Local 100-trial centered rolling median |

### 4. Scoping (`process_all_sessions`)
- **ΔT** is computed *within each session* in trial order (`session_trial_num`), including across block boundaries.
- **R2M** is computed within a chosen scope: **per (session, block)** by default (`r2m_scope='block'`), or per session (`r2m_scope='session'`).

### 5. Statistics (`bootstrap_mean_ci`)
- Mean ± 95% CI via **bootstrap** for small n (< 1000); a **CLT/SEM** shortcut for large n (exact and avoids memory blowup at 10k resamples).
- Significance tested with a **Wilcoxon signed-rank test** against zero.

---

## Outputs (5 figures per anchor)

1. **Summary bars** — raw vs. excess ΔT per outcome, split by short/long group.
2. **ΔT vs. T(n)** — binned into 8 quantiles to see whether the update depends on where you started.
3. **Per-mouse** — each mouse's mean excess ΔT with the population mean ± 95% CI overlaid.
4. **ΔT vs. T(n) + p(reward | T)** — overlays empirical reward probability on the not-rewarded panel, asking whether update magnitude tracks the *missed* reward probability.
5. **R2M method comparison** — methods A / B / C side by side as a robustness check.

All saved as PNGs to `…/data/behavior_data/delta_t_analysis/`, named per anchor.

---

## The logic in one line

> Compute how far the next lick time shifts after each outcome, subtract off the regression-to-the-median you'd expect by chance, and test whether what's left (the "excess" update) is reliably nonzero — robust across timing references and R2M estimators.
