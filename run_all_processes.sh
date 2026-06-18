#!/usr/bin/env bash
# Full pure-RL comparison (baseline PPO / compute-matched PPO / IRPO+SimBa) for
# EVERY process, restricted to a single robot (Doosan_H2017, exact match so the EE
# dual-arm cell is excluded). Mirrors run.sh's hyperparameters exactly, but sweeps
# all processes and trains on ALL demos of each process.
#
#   outputs/<PROC>/ppo_baseline/  ppo_matched/  irpo_rl/   (+ policy.pt per method)
#
# Scored by the same evaluator into each <method>/ppo_results.json, summarized
# per process at the end.
ROBOT=Doosan_H2017
ALL_DEMOS=999          # take every matching demo of the process
NUM_HELDOUT=3          # generalization demos (CC/EE have none -> skipped)
PROCS="AA BB CC DD EE"
LOGDIR=outputs/logs
mkdir -p "$LOGDIR"

run_method() { # $1 proc  $2 method-label  $3... extra train args
  local proc="$1" method="$2"; shift 2
  local outdir="outputs/$proc/$method"
  local log="$LOGDIR/${proc}_${method}.log"
  echo "[$(date +%H:%M:%S)] >>> $proc / $method -> $outdir"
  python scripts/train_ppo.py \
    --data-root Dataset --output-dir "$outdir" \
    --split Training --heldout-split Validation --num-heldout "$NUM_HELDOUT" \
    --process "$proc" --robot-substr "$ROBOT" --robot-exact \
    --num-demos "$ALL_DEMOS" --experience-rollouts 0 \
    "$@" > "$log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then echo "[$(date +%H:%M:%S)] !!! $proc/$method FAILED rc=$rc (see $log)"; fi
}

for proc in $PROCS; do
  # Baseline: simple PPO (online-only, 80 updates, tanh-MLP)
  run_method "$proc" ppo_baseline --method-name ppo --arch mlp --ppo-updates 80
  # Control: compute-matched PPO (128 updates, same as IRPO budget)
  run_method "$proc" ppo_matched  --method-name ppo_matched --arch mlp --ppo-updates 128
  # Improved: IRPO + SimBa (80 + 2*24 updates + demonstration boosting)
  run_method "$proc" irpo_rl --method-name irpo --arch simba --simba-blocks 2 \
    --ppo-updates 80 --boost-iters 2 --boost-updates 24 --boost-rollouts 8 \
    --boost-keep 3 --boost-epochs 8
done

echo "==================== PER-PROCESS SUMMARIES ===================="
for proc in $PROCS; do
  echo "######## process $proc ########"
  python scripts/summarize_results.py --root "outputs/$proc" \
    --json "outputs/$proc/similarity_summary.json" 2>&1 || echo "(summary failed for $proc)"
  echo
done
echo "ALL TRAINING DONE"
