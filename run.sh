#!/usr/bin/env bash
# Pure-RL comparison: simple PPO (baseline) vs improved IRPO + SimBa.
# PID control is intentionally excluded (pure RL on both sides).
#
# Both methods share ONE training engine and ONE evaluator (closed-loop track MAE
# vs the original demo, via eval_closed_loop_env), so the comparison has no harness
# mismatch. They train on the SAME 3 Training demos (process=AA, robot=Doosan_H2017)
# and are scored two ways:
#   * open-book : reproduce those same 3 Training demos (train == test).
#   * held-out  : reproduce 3 UNSEEN Validation demos (generalization).
#
# IRPO is a STRICT superset of the PPO baseline:
#   baseline PPO = tanh-MLP actor, single online run, per-demo BC warm-start.
#   IRPO         = SimBa actor + iterative demonstration boosting (admit best
#                  self-rollouts, re-center the KL anchor, keep optimizing with a
#                  sharper reward).
set -e

PROC=AA
ROBOT=Doosan_H2017
DEMOS=3

##### Baseline: simple PPO (online-only, single run) #####
# Online PPO fine-tunes a closed-loop tracking policy per demo and self-evaluates
# (closed-loop track MAE vs the original) into outputs/ppo_baseline/ppo_results.json.
python scripts/train_ppo.py \
  --data-root Dataset \
  --output-dir outputs/ppo_baseline \
  --method-name ppo \
  --arch mlp \
  --split Training \
  --heldout-split Validation \
  --num-heldout "$DEMOS" \
  --process "$PROC" \
  --robot-substr "$ROBOT" \
  --num-demos "$DEMOS" \
  --ppo-updates 80 \
  --experience-rollouts 0

##### Control: compute-matched PPO #####
# IRPO consumes 80 + 2*24 = 128 PPO updates; this control gives plain PPO the same
# update budget so "IRPO ingredients vs simply more compute" is answerable.
python scripts/train_ppo.py \
  --data-root Dataset \
  --output-dir outputs/ppo_matched \
  --method-name ppo_matched \
  --arch mlp \
  --split Training \
  --heldout-split Validation \
  --num-heldout "$DEMOS" \
  --process "$PROC" \
  --robot-substr "$ROBOT" \
  --num-demos "$DEMOS" \
  --ppo-updates 128 \
  --experience-rollouts 0

##### Improved: IRPO + SimBa (same RL engine + IRPO ingredients) #####
# SimBa actor (N=2 residual blocks) + iterative demonstration boosting. Scored by the
# identical evaluator into outputs/irpo_rl/ppo_results.json.
# NOTE: seeding the warm-start with baseline PPO experience (--seed-experience) was
# measured to HURT (same budget: 9.9 deg vs 4.6 deg) — experience rollouts carry the
# baseline's tracking error and dilute the exact demo 10:1. IRPO's score-filtered
# admission lives in the boosting rounds instead.
python scripts/train_ppo.py \
  --data-root Dataset \
  --output-dir outputs/irpo_rl \
  --method-name irpo \
  --arch simba \
  --simba-blocks 2 \
  --split Training \
  --heldout-split Validation \
  --num-heldout "$DEMOS" \
  --process "$PROC" \
  --robot-substr "$ROBOT" \
  --num-demos "$DEMOS" \
  --ppo-updates 80 \
  --boost-iters 2 \
  --boost-updates 24 \
  --boost-rollouts 8 \
  --boost-keep 3 \
  --boost-epochs 8 \
  --experience-rollouts 0

##### Summary #####
# Side-by-side closed-loop track MAE vs the original (lower = closer). Both columns
# come from ppo_results.json (same evaluator), so they are directly comparable.
python scripts/summarize_results.py
