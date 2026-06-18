# Pure-RL Robot Demonstration Generation Comparison

English | [한국어](README.md)

This repository contains code for a Deep Learning Systems final project. The goal is to compare how well two pure reinforcement-learning methods generate new robot demonstration trajectories that resemble expert demonstration trajectories:

- **Baseline**: simple PPO, online-only, trained for 80 updates.
- **Control**: compute-matched PPO, identical to the baseline but trained for 128 updates.
- **Improved method**: IRPO + SimBa, using a SimBa actor with two residual blocks plus iterative demonstration boosting.

The central claim is not that the generated motion proves real-world task success. The experiment measures how close each closed-loop generated trajectory is to the original demonstration trajectory, which is used as a proxy for an optimal demonstration.

Previous privileged PID tracking and behavior cloning baselines are kept only as auxiliary experiments. They are excluded from the main comparison because PID receives the original target pose at every step, making it an oracle-style tracker rather than a comparable policy.

## Fair Comparison Design

All three methods train on the full Training demonstrations for each process with `robot=Doosan_H2017`. The five processes are trained and evaluated independently:

| Process | Meaning |
| --- | --- |
| AA | Structured repetitive handling |
| BB | Vision-linked insertion |
| CC | Mobile-robot collaborative transfer |
| DD | Inspection-linked unloading |
| EE | Multi-robot collaboration |

Each method is evaluated in two scenarios:

| Scenario | Meaning | Evaluation data |
| --- | --- | --- |
| **Open-book** | Reproduce demonstrations seen during training | Full Training demonstrations per process |
| **Held-out** | Reproduce unseen demonstrations | Validation demonstrations for AA, BB, and DD |

The main metric is **closed-loop track MAE against the original trajectory** in degrees. Lower is better. Every method is scored with the same evaluator, the same file sets, and the same metric.

## Shared RL Engine

All methods share the same PPO engine in `scripts/train_ppo.py`. It follows a DeepMimic-style reference-motion imitation setup:

| Component | Implementation |
| --- | --- |
| Imitation reward | `exp(-track_err/tau)`, with annealed `tau` |
| Action mode | Absolute next joint targets via `--action-mode next_joint` |
| Phase input | Normalized phase plus Fourier features |
| Feature space | Joint angles, phase, and task one-hot; non-reproducible sensor features are excluded |
| Reference State Initialization | 50% of training episodes start from a random point in the reference trajectory |
| Early termination | Episodes stop when tracking error exceeds 30 degrees |
| Stabilization | Critic warm-up and a nonzero BC anchor floor |
| PPO settings | Conservative learning rate and epochs to reduce policy churn |

IRPO is a strict superset of this engine. It enables:

1. **SimBa actor**: RSNorm plus residual blocks.
2. **Demonstration boosting**: select the best self-rollouts, fine-tune the actor, recenter the KL anchor, and continue PPO with sharper rewards.

## Installation

```bash
conda create -n robot python=3.11 -y
conda activate robot
pip install -r requirements.txt
```

The required packages are listed in `requirements.txt`:

```text
numpy>=1.26
torch>=2.2
pybullet>=3.2.6
```

PyBullet is used for simulation, collision proxies, and video rendering.

## Run Everything

Run the full sweep across all five processes:

```bash
sh run_all_processes.sh
```

For each process, the script trains:

1. `outputs/<PROCESS>/ppo_baseline`: baseline PPO with 80 updates.
2. `outputs/<PROCESS>/ppo_matched`: compute-matched PPO with 128 updates.
3. `outputs/<PROCESS>/irpo_rl`: IRPO + SimBa with 80 PPO updates plus two 24-update boosting rounds.

After training, the script writes per-process summaries to:

```text
outputs/<PROCESS>/similarity_summary.json
```

To summarize one process again:

```bash
python scripts/summarize_results.py --root outputs/AA
python scripts/summarize_results.py --root outputs/AA --detail
```

`run.sh` remains as a legacy quick pipeline for a small AA-only run.

## Individual Training Commands

Baseline PPO:

```bash
python scripts/train_ppo.py \
  --data-root Dataset \
  --output-dir outputs/AA/ppo_baseline \
  --split Training \
  --heldout-split Validation \
  --num-heldout 3 \
  --process AA \
  --robot-substr Doosan_H2017 --robot-exact \
  --num-demos 999 \
  --ppo-updates 80 \
  --experience-rollouts 0
```

IRPO + SimBa:

```bash
python scripts/train_ppo.py \
  --data-root Dataset \
  --output-dir outputs/AA/irpo_rl \
  --method-name irpo \
  --arch simba \
  --simba-blocks 2 \
  --split Training \
  --heldout-split Validation \
  --num-heldout 3 \
  --process AA \
  --robot-substr Doosan_H2017 --robot-exact \
  --num-demos 999 \
  --ppo-updates 80 \
  --boost-iters 2 \
  --boost-updates 24 \
  --boost-rollouts 8 \
  --boost-keep 3 \
  --boost-epochs 8 \
  --experience-rollouts 0
```

Change `--process` to `BB`, `CC`, `DD`, or `EE` to run another process.

## Results

The full sweep was run on 2026-06-13 with no failed training jobs. Results are stored in:

```text
outputs/<PROCESS>/{ppo_baseline,ppo_matched,irpo_rl}/ppo_results.json
```

### Open-Book Track MAE

Mean / median closed-loop tracking error in degrees. Lower is better.

| Process | Baseline PPO | Compute-matched PPO | IRPO + SimBa |
| --- | ---: | ---: | ---: |
| AA | 4.68 / 3.63 | 4.35 / 3.05 | **2.20 / 1.33** |
| BB | 6.90 / 2.70 | 7.98 / 2.67 | **0.96 / 1.04** |
| CC | 14.58 / 8.22 | 15.29 / 7.91 | **5.58 / 2.86** |
| DD | 5.95 / 6.47 | 4.15 / 4.40 | **1.38 / 1.45** |
| EE | 6.28 / 5.11 | 6.31 / 4.94 | 6.50 / 4.99 |

### Subtask Reach at 5 Degrees

Higher is better.

| Process | Baseline PPO | Compute-matched PPO | IRPO + SimBa |
| --- | ---: | ---: | ---: |
| AA | 0.812 | 0.843 | **0.948** |
| BB | 0.848 | 0.902 | **0.985** |
| CC | 0.691 | 0.669 | **0.894** |
| DD | 0.895 | 0.842 | **0.947** |
| EE | 0.663 | 0.685 | **0.722** |

### Held-Out Median Track MAE

The held-out scores are nearly tied across methods, which suggests the setting measures differences between Training and Validation trajectories rather than the benefit of the method.

| Process | Baseline PPO | Compute-matched PPO | IRPO + SimBa |
| --- | ---: | ---: | ---: |
| AA | 54.3 | 54.6 | 54.9 |
| BB | 73.0 | 73.1 | 72.5 |
| DD | 127.3 | 126.5 | 125.8 |

CC and EE do not have matching Doosan_H2017 Validation demonstrations.

## Simulation Videos

Render a policy rollout for one trained demonstration:

```bash
python scripts/simulate.py \
  --policy outputs/AA/irpo_rl/policy.pt \
  --csv "Training/01.원천데이터/TS_로봇_상태_데이터_실제환경(RB).zip/M_RB_R_AA_0011_001.csv" \
  --backend pybullet \
  --out outputs/videos/AA_irpo.csv \
  --video outputs/videos/AA_irpo.mp4 \
  --video-width 560 --video-height 440 --video-fps 20 --video-every 2 \
  --camera-distance-scale 4.2 --camera-fov 60
```

Use `--replay` instead of `--policy` to render the original demonstration. Use `--gui --sleep 0.02` for live playback.

Create a three-panel comparison video:

```bash
python scripts/make_comparison_grid.py \
  --videos outputs/videos/AA_original.mp4 outputs/videos/AA_baseline.mp4 outputs/videos/AA_irpo.mp4 \
  --labels "Original (AA)" "Baseline PPO" "IRPO+SimBa" \
  --out outputs/videos/AA_compare.mp4
```

Generated videos follow this pattern:

| File | Meaning |
| --- | --- |
| `outputs/videos/<PROCESS>_original.mp4` | Original demonstration replay |
| `outputs/videos/<PROCESS>_baseline.mp4` | Baseline PPO closed-loop rollout |
| `outputs/videos/<PROCESS>_irpo.mp4` | IRPO + SimBa closed-loop rollout |
| `outputs/videos/<PROCESS>_compare.mp4` | Three-panel comparison |

## Data Layout

```text
Training/ , Validation/
├── 01.원천데이터/
│   ├── *_로봇_상태_데이터_*(RB)*/   # Robot-state CSV time series
│   └── *_3D_CAD_데이터_*(3D)*/      # Scene STL meshes
└── 02.라벨링데이터/
    ├── *_로봇_상태_데이터_*/        # Per-CSV label JSON
    └── *_3D_CAD_데이터_*_URDF*/     # Scene URDF files
```

Robot-state CSV files follow:

```text
M_RB_<env>_<process>_<item>_<sequence>.csv
```

Each file is one process episode.

## Project Structure

```text
bc_robot/
├── data.py         # CSV loading and feature construction
├── grouping.py     # Process and robot grouping
├── augment.py      # PID augmentation for auxiliary experiments
├── model.py        # MLP, SimBa, and PyTorch helpers
├── safety.py       # URDF-based collision and joint-limit checks
├── pybullet_env.py # PyBullet environment for PPO and IRPO
└── urdf.py         # URDF discovery and PyBullet preparation

scripts/train_ppo.py             # Shared PPO engine and IRPO options
scripts/evaluate.py              # Trajectory reproduction evaluation
scripts/summarize_results.py     # Open-book and held-out summaries
scripts/simulate.py              # Rollout, replay, GUI, and video rendering
scripts/make_comparison_grid.py  # Multi-panel comparison videos
scripts/inspect_bc_dataset.py    # Dataset inspection

run_all_processes.sh             # Full five-process sweep
run.sh                           # Legacy AA-only quick run
```

## Limitations

- The original demonstration is used as an optimal-demonstration proxy, so the results do not prove real-world task optimality.
- Open-book metrics measure reproduction quality for training trajectories; they should not be interpreted as unseen-trajectory generalization.
- Held-out results show that this phase-conditioned policy design does not generalize to new demonstration trajectories.
- The PyBullet environment is not a full rigid-body dynamics validation because the provided URDF dynamics are limited.
- Results are restricted to Doosan_H2017 and the five listed process groups.
