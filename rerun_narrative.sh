#!/usr/bin/env bash
# Re-run every analysis behind the thesis narrative's behavior claims (Result 1), starting from
# trials_cleaned.csv. Run AFTER `python 5_trials_analysis.py && python 6_data_cleaning.py`.
#
# Two lanes run in parallel (10 cores): lane A is light luckycharm scripts + the single-core
# generative model; lane B is the GLM-HMM K selection (8 workers), then the cheerios
# decision_rule chain (dr3 uses 8 processes), then the thesis-talk figures.
# GLM-HMM labels (run_alltrials_labels.py) are NOT refit here: their inputs don't depend on the
# stall flags or the previous_trial_* fix, and RZ038/RZ049 were appended on 2026-11-16.
#
# Each step's output goes to $LOG_DIR/<step>.log; a failed step is reported, the lane continues.
set -u
LC=/Users/rebekahzhang/Documents/code/luckycharm
CH=/Users/rebekahzhang/Documents/code/cheerios
PY_LC=/Users/rebekahzhang/miniconda3/envs/LUCKYCHARM/bin/python
PY_CH=/Users/rebekahzhang/miniconda3/envs/cheerios/bin/python
LOG_DIR=${LOG_DIR:-/Users/rebekahzhang/data/behavior_data/analysis/rerun_logs/$(date +%Y-%m-%d_%H%M)}
mkdir -p "$LOG_DIR"
export DR_MICE=all          # cheerios decision_rule: every cohort mouse, not just the recorded ones
export DR_NPERM=${DR_NPERM:-200}   # dr1 permutations; the narrative's kernel nulls used 200

run() {   # run <step> <dir> <cmd...>
  local name=$1 dir=$2; shift 2
  local t0; t0=$(date +%s)
  echo "[$(date +%H:%M:%S)] start $name"
  (cd "$dir" && "$@") > "$LOG_DIR/$name.log" 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] done  $name (exit $rc, $(( $(date +%s) - t0 )) s)"
  [ $rc -eq 0 ] || echo "$name" >> "$LOG_DIR/FAILED"
}

lane_a() {
  run fig1_run_all          $LC/analysis/fig1    $PY_LC run_all.py              # claims 1, 2 (+undershoot)
  run reward_rate_eff       $LC/analysis/fig2    $PY_LC reward_rate_efficiency.py   # 85 / 93 %
  run inverse_optimal       $LC/analysis/fig2    $PY_LC inverse_optimal.py      # alpha, 3.05 s
  run reward_good_trials    $LC/analysis/fig2    $PY_LC reward_good_trials.py   # AR omission effect
  run task4_dip             $LC/analysis/fig2    $PY_LC task4_wait_distribution.py  # dip test
  run test5_weber           $LC/analysis/fig2_v3 $PY_LC test5_scalar_weber.py
  run test5b_weber          $LC/analysis/fig2_v3 $PY_LC test5b_scalar_robust.py
  run test5c_weber          $LC/analysis/fig2_v3 $PY_LC test5c_scalar_by_state.py
  run generative_model      $LC/analysis/fig2    $PY_LC generative_model.py     # 10-25 min
}

lane_b() {
  run task6_logwait         $LC/analysis/fig2    env GLMHMM_TARGET=logwait $PY_LC task6_glmhmm_modes.py
  # the K=3 plots read task6's model-selection output, so they run after it, in this lane
  run plot_glmhmm_k3        $LC/analysis/fig2_v4 $PY_LC plot_glmhmm_k3.py
  run plot_glmhmm_extra     $LC/analysis/fig2_v4 $PY_LC plot_glmhmm_extra.py
  run dr1_history_kernel    $CH/decision_rule    $PY_CH dr1_history_kernel.py run
  run dr3_stratified_check  $CH/decision_rule    $PY_CH dr3_stratified_check.py
  run dr4_hazard_run        $CH/decision_rule    $PY_CH dr4_hazard.py run
  run dr4_hazard_squeeze    $CH/decision_rule    $PY_CH dr4_hazard.py squeeze
  run dr3_wald              $CH/decision_rule    $PY_CH dr3_wald.py run
  run dr5_anchor            $CH/decision_rule    $PY_CH dr5_anchor.py run
  run dr6_anchor_frames     $CH/decision_rule    $PY_CH dr6_anchor_frames.py run
  run dr6b_clean_gap        $CH/decision_rule    $PY_CH dr6b_clean_gap.py
  run dr7_lick_type         $CH/decision_rule    $PY_CH dr7_lick_type.py run
  run dr8_fig_behavior      $CH/decision_rule    $PY_CH dr8_fig_behavior.py
  run tt1_context           $CH/thesis_talk      $PY_CH tt1_context.py
  run tt2_reward_clock      $CH/thesis_talk      $PY_CH tt2_reward_clock.py
  rm -f /Users/rebekahzhang/data/neural_data/thesis_talk/tt3_k3_cells.csv   # tt3 won't recompute otherwise
  run tt3_weber             $CH/thesis_talk      $PY_CH tt3_weber.py
}

echo "logs: $LOG_DIR"
lane_a > "$LOG_DIR/lane_a.txt" 2>&1 &
lane_b > "$LOG_DIR/lane_b.txt" 2>&1 &
wait
cat "$LOG_DIR/lane_a.txt" "$LOG_DIR/lane_b.txt"
if [ -f "$LOG_DIR/FAILED" ]; then echo "FAILED:"; cat "$LOG_DIR/FAILED"; exit 1; fi
echo "all steps OK"
