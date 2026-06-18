#!/usr/bin/env python3
"""Iterative Regularized Policy Optimization (IRPO) for scarce robot demos,
with a real PyBullet physics environment for the online stage.

IRPO (Gong et al., ICML 2024, Algorithm 1) iterates:
  1. offline BC on the current dataset      -> pi_k^0
  2. online policy optimization in the env  -> pi_k^*   (here: real PyBullet physics)
  3. roll out pi_k^* to get new demos D'_k
  4. demonstration boosting: D_k <- D_{k-1} up_f D'_k  (admit threshold-passing
     rollouts, optionally plus top-ranked generated candidates for data volume)

Online stage realized in physics: the BC policy is rolled out in the PyBullet
scene (robot + obstacles from the dataset URDF/STL assets) with Gaussian action
exploration centered on the policy. Centering exploration on pi_k^0 plays the role
of the KL/demonstrator regularization in Eq.7. Trajectories are rewarded by goal
tracking and penalized for collisions; the best, goal-reaching rollouts are
admitted to the dataset (boosting, indicator f = goal-reach score).

Baseline = iteration 0 (BC on a few real demos; no boosting). Everything is
evaluated by closed-loop rollouts in the same physics simulator.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path

from path_utils import data_path, project_path

from bc_robot.augment import JointPID, PIDGains, pid_augment_rows
from bc_robot.data import (
    FeatureSpec,
    build_state,
    collect_task_vocab,
    find_robot_csv_files,
    q_from_row,
    read_robot_csv,
    transitions_from_rows,
)
from bc_robot.grouping import filter_six_axis_files, group_info_for_csv
from bc_robot.model import make_mlp, make_simba, require_torch
from bc_robot.pybullet_env import RobotSceneEnv

NUM_JOINTS = 6


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="IRPO with a PyBullet physics online stage.")
    p.add_argument("--data-root", default="Dataset")
    p.add_argument("--output-dir", default="outputs/irpo")
    p.add_argument("--process", default="AA")
    p.add_argument("--robot-substr", default="Doosan_H2017")
    p.add_argument("--num-train-files", type=int, default=3, help="Very few demos for the baseline.")
    p.add_argument("--max-val-files", type=int, default=6)
    p.add_argument("--iterations", type=int, default=4)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--hidden-sizes", default="256,256,128", help="MLP layer widths (only used when --arch mlp).")
    p.add_argument("--arch", default="simba", choices=["simba", "mlp"],
                   help="Policy network architecture. SimBa = RSNorm + residual blocks (diagram).")
    p.add_argument("--simba-hidden", type=int, default=256, help="SimBa embedding/residual width.")
    p.add_argument("--simba-blocks", type=int, default=2, help="Number of SimBa residual blocks (N).")
    p.add_argument("--simba-expansion", type=int, default=4, help="Inner expansion factor of each SimBa block.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--reach-threshold-deg", type=float, default=5.0)
    p.add_argument("--max-step-deg", type=float, default=20.0)
    p.add_argument("--rollouts-per-file", type=int, default=8, help="Physics rollouts per demo each iteration.")
    p.add_argument("--accept-reach", type=float, default=0.6, help="Min reach score to admit a rollout (boosting bar).")
    p.add_argument(
        "--target-trajectories",
        type=int,
        default=0,
        help="Stop admitting generated rollouts once the training dataset reaches this many trajectories (0 disables).",
    )
    p.add_argument(
        "--admit-top-k-per-file",
        type=int,
        default=0,
        help="Also admit the best K generated rollouts per demo file, ranked by reach score then tracking MAE.",
    )
    p.add_argument(
        "--min-admit-reach",
        type=float,
        default=0.0,
        help="Minimum reach score for top-k admission. Keep 0.0 to always admit the best generated candidates.",
    )
    p.add_argument("--explore-noise-deg", type=float, default=1.0, help="Gaussian action exploration (centered on policy).")
    p.add_argument("--betas", default="1.0,0.9,0.7,0.5",
                   help="Per-iteration PID-blend weight for the online demonstrator (annealed, KL-reg proxy).")
    p.add_argument(
        "--rl-only",
        action="store_true",
        help="Disable PID correction in online rollouts by forcing all PID-blend betas to 0.",
    )
    p.add_argument(
        "--pid-only",
        action="store_true",
        help="Seed the initial dataset with PID-generated trajectories instead of raw demos.",
    )
    p.add_argument("--augment-pid", type=int, default=1,
                   help="Number of PID trajectories to generate per demo when --pid-only is set.")
    p.add_argument("--seed-experience", default=None,
                   help="Path to a PPO experience.json whose trajectories seed the iteration-0 BC dataset "
                        "(takes precedence over the real-demo / PID seed).")
    p.add_argument("--augment-init-noise-deg", type=float, default=3.0)
    p.add_argument("--augment-kp", type=float, default=0.6)
    p.add_argument("--augment-ki", type=float, default=0.0)
    p.add_argument("--augment-kd", type=float, default=0.05)
    p.add_argument("--augment-max-step-deg", type=float, default=20.0)
    p.add_argument("--init-noise-deg", type=float, default=3.0, help="Start-pose perturbation for online rollouts.")
    p.add_argument("--substeps", type=int, default=12)
    p.add_argument("--motor-force", type=float, default=500.0)
    p.add_argument("--max-rows", type=int, default=None, help="Optional cap on demo length for speed.")
    p.add_argument(
        "--use-train-as-val-if-empty",
        action="store_true",
        help="If a process/robot group has no validation CSVs, evaluate on its training demos.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.rl_only:
        args.betas = "0"
    torch, _ = require_torch()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    args.data_root = str(data_path(args.data_root))
    out = project_path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    prepared_dir = out / "prepared_urdf"

    train, val, val_source = select_files(args)
    print(f"[IRPO] process={args.process} robot~{args.robot_substr} "
          f"train_files={len(train)} (few) val_files={len(val)} val_source={val_source} device={device}")
    if not train or not val:
        raise SystemExit("No matching files; adjust --process/--robot-substr.")

    spec = FeatureSpec(action_mode="delta_joint", angle_unit="degrees",
                       task_vocab=collect_task_vocab(train + val))

    cap = args.max_rows
    demos = [(f, _trim(read_robot_csv(f), cap)) for f in train]
    demos = [(f, r) for f, r in demos if len(r) >= 2]
    vals = [(f, _trim(read_robot_csv(f), cap)) for f in val]
    vals = [(f, r) for f, r in vals if len(r) >= 2]

    rng = random.Random(args.seed)
    history = []
    if args.seed_experience:
        payload = json.loads(Path(args.seed_experience).read_text(encoding="utf-8"))
        dataset = payload["trajectories"] if isinstance(payload, dict) else payload
        dataset = [traj for traj in dataset if len(traj) >= 2]
        if not dataset:
            raise SystemExit(f"--seed-experience {args.seed_experience} contained no usable trajectories.")
        print(f"[IRPO] seeding iteration-0 dataset with {len(dataset)} PPO experience trajectories "
              f"from {args.seed_experience}")
    elif args.pid_only:
        gains = PIDGains(kp=args.augment_kp, ki=args.augment_ki, kd=args.augment_kd)
        dataset = []
        for _f, ref_rows in demos:
            for _ in range(args.augment_pid):
                dataset.append(pid_augment_rows(ref_rows, spec, gains,
                                                args.augment_init_noise_deg, 0.0,
                                                args.augment_max_step_deg, rng, 0.1))
        print(f"[IRPO] --pid-only: seeding dataset with {len(dataset)} PID trajectories "
              f"({args.augment_pid}/demo, {len(demos)} demos)")
    else:
        dataset = [rows for _f, rows in demos]  # iter 0 dataset = real demos

    for it in range(0, args.iterations + 1):
        tag = "baseline (BC, few demos)" if it == 0 else f"IRPO iter {it}"
        states, actions = dataset_transitions(dataset, spec)
        model, normalizer = train_bc(torch, states, actions, args, device)
        save_policy(torch, out / "policy.pt", model, normalizer, spec, args, len(dataset), len(states), it)

        metrics = eval_in_physics(torch, model, normalizer, spec, vals, args, prepared_dir, device)
        metrics.update({"iteration": it, "tag": tag, "val_source": val_source,
                        "num_trajectories": len(dataset), "num_transitions": len(states)})
        history.append(metrics)
        print(f"[{tag}] trajs={len(dataset)} trans={len(states)} | "
              f"track_MAE_median={metrics['track_mae_median_deg']:.1f}deg "
              f"subtask={metrics['subtask_reach_rate']:.3f} waypoint={metrics['waypoint_reach_rate']:.3f} "
              f"collision_ratio={metrics['collision_steps_ratio']:.3f}")
        (out / "irpo_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

        if it == args.iterations:
            break

        betas = [float(b) for b in args.betas.split(",")]
        beta = betas[min(it, len(betas) - 1)]
        boost = online_boost(torch, model, normalizer, spec, demos, dataset, args, prepared_dir, device, rng, beta)
        metrics.update(boost)
        metrics["num_trajectories_after_boost"] = len(dataset)
        history[-1] = metrics
        (out / "irpo_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"    -> physics online (beta={beta}) + boosting: "
              f"attempted {boost['rollouts_attempted']} rollouts, admitted {boost['rollouts_admitted']}; "
              f"dataset now {len(dataset)} trajs")

    print(f"\nSaved IRPO history to {out / 'irpo_history.json'}")
    print_trend(history)


# ------------------------------------------------------------------ data utils

def select_files(args):
    dr = Path(args.data_root)
    def match(f):
        info = group_info_for_csv(dr, f, "process_robot")
        return (args.process in (info.process_code or "")) and (args.robot_substr in (info.robot_key or ""))
    tr = [f for f in filter_six_axis_files(dr, find_robot_csv_files(dr, "Training")) if match(f)]
    va = [f for f in filter_six_axis_files(dr, find_robot_csv_files(dr, "Validation")) if match(f)]
    val_source = "validation"
    if not va and args.use_train_as_val_if_empty:
        va = tr
        val_source = "train_fallback"
    return tr[: args.num_train_files], va[: args.max_val_files], val_source


def _trim(rows, cap):
    return rows[: cap + 1] if cap else rows


def dataset_transitions(dataset, spec):
    states, actions = [], []
    for i, rows in enumerate(dataset):
        s, a, _, _ = transitions_from_rows(rows, spec, f"traj{i}")
        states.extend(s)
        actions.extend(a)
    return states, actions


# ------------------------------------------------------------------ BC (offline)

def train_bc(torch, states, actions, args, device):
    x = torch.tensor(states, dtype=torch.float32)
    y = torch.tensor(actions, dtype=torch.float32)
    norm = {"x_mean": x.mean(0).to(device), "x_std": x.std(0, unbiased=False).clamp_min(1e-6).to(device),
            "y_mean": y.mean(0).to(device), "y_std": y.std(0, unbiased=False).clamp_min(1e-6).to(device)}
    if args.arch == "simba":
        model = make_simba(
            x.shape[1],
            y.shape[1],
            hidden_dim=args.simba_hidden,
            num_blocks=args.simba_blocks,
            expansion=args.simba_expansion,
        ).to(device)
    else:
        hidden = [int(h) for h in args.hidden_sizes.split(",")]
        model = make_mlp(x.shape[1], y.shape[1], hidden, activation="relu").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.MSELoss()
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=1024, shuffle=True)
    model.train()
    for _ in range(args.epochs):
        for xb, yb in loader:
            xb = (xb.to(device) - norm["x_mean"]) / norm["x_std"]
            yb = (yb.to(device) - norm["y_mean"]) / norm["y_std"]
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    return model, norm


def save_policy(torch, path: Path, model, normalizer: dict, spec: FeatureSpec, args, num_trajectories: int, num_transitions: int, iteration: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def to_list(value):
        return value.detach().cpu().tolist() if hasattr(value, "detach") else value

    payload = {
        "policy_type": "bc",
        "source": "irpo",
        "iteration": iteration,
        "num_trajectories": num_trajectories,
        "num_transitions": num_transitions,
        "arch": args.arch,
        "activation": "relu",
        "model_state": model.state_dict(),
        "normalizer": {key: to_list(value) for key, value in normalizer.items()},
        "feature_spec": spec.to_dict(),
    }
    if args.arch == "simba":
        payload.update(
            {
                "input_dim": model.embed.in_features,
                "output_dim": model.head.out_features,
                "simba_hidden": args.simba_hidden,
                "simba_blocks": args.simba_blocks,
                "simba_expansion": args.simba_expansion,
            }
        )
    else:
        payload.update(
            {
                "input_dim": model[0].in_features,
                "output_dim": model[-1].out_features,
                "hidden_sizes": [int(h) for h in args.hidden_sizes.split(",")],
            }
        )
    torch.save(payload, path)


def predict(torch, model, norm, spec, row, device):
    with torch.no_grad():
        x = torch.tensor([build_state(row, spec)], dtype=torch.float32, device=device)
        x = (x - norm["x_mean"]) / norm["x_std"]
        y = model(x) * norm["y_std"] + norm["y_mean"]
    return y.squeeze(0).cpu().tolist()


# ------------------------------------------------------------------ physics online + eval

def physics_rollout(torch, model, norm, spec, env, start_q, noise_rad, device, rng,
                    beta=0.0, ref_q=None, gains=None):
    """Roll out in physics. With beta>0, blend the BC action with a PID correction
    toward the reference schedule (the online demonstrator; KL-reg proxy)."""
    obs = env.reset(start_q)
    rows = [obs]
    infos = []
    pid = JointPID(gains or PIDGains()) if beta > 0 else None
    done = False
    t = 0
    while not done:
        action = predict(torch, model, norm, spec, obs, device)
        if beta > 0 and ref_q is not None:
            q_cur = q_from_row(obs, spec)
            target = ref_q[min(t, len(ref_q) - 1)]
            a_pid = pid.step([target[j] - q_cur[j] for j in range(NUM_JOINTS)], 0.1)
            action = [(1.0 - beta) * action[j] + beta * a_pid[j] for j in range(NUM_JOINTS)]
        if noise_rad > 0:
            action = [a + rng.gauss(0.0, noise_rad) for a in action]
        obs, _r, done, info = env.step(action)
        rows.append(obs)
        infos.append(info)
        t += 1
    return rows, infos


def online_boost(torch, model, norm, spec, demos, dataset, args, prepared_dir, device, rng, beta):
    noise = math.radians(args.explore_noise_deg)
    init_noise = math.radians(args.init_noise_deg)
    target = args.target_trajectories if args.target_trajectories and args.target_trajectories > 0 else None

    def has_room() -> bool:
        return target is None or len(dataset) < target

    admitted = 0
    attempted = 0
    threshold_admitted = 0
    topk_admitted = 0
    candidate_scores = []
    candidate_maes = []
    for csv_path, ref_rows in demos:
        if not has_room():
            break
        try:
            env = RobotSceneEnv(args.data_root, csv_path, ref_rows, spec, prepared_dir,
                                substeps=args.substeps, motor_force=args.motor_force,
                                max_step_deg=args.max_step_deg)
        except FileNotFoundError as exc:
            print(f"    [skip] {Path(csv_path).name}: {exc}")
            continue
        try:
            ref_q = [q_from_row(r, spec) for r in ref_rows]
            candidates = []
            for _ in range(args.rollouts_per_file):
                if not has_room():
                    break
                start = [ref_q[0][j] + rng.gauss(0.0, init_noise) for j in range(NUM_JOINTS)]
                rows, _infos = physics_rollout(torch, model, norm, spec, env, start, noise, device, rng,
                                               beta=beta, ref_q=ref_q)
                attempted += 1
                score = reach_score(rows, ref_rows, spec, args.reach_threshold_deg)
                mae = trajectory_mae(rows, ref_rows, spec)
                candidate_scores.append(score)
                candidate_maes.append(mae)
                candidates.append({"rows": rows, "score": score, "mae": mae})
                # Boosting indicator f = goal-reach score (IRPO). Collision is not used as a
                # hard gate because the scene collision check also flags intended contacts
                # (gripper-workpiece) and adjacent-link self-contacts on these URDFs.
                if score >= args.accept_reach and has_room():
                    dataset.append(rows)
                    admitted += 1
                    threshold_admitted += 1
                    candidates[-1]["accepted"] = True
            if args.admit_top_k_per_file > 0:
                remaining = [c for c in candidates if not c.get("accepted")]
                remaining.sort(key=lambda c: (c["score"], -c["mae"]), reverse=True)
                for c in remaining[: args.admit_top_k_per_file]:
                    if not has_room():
                        break
                    if c["score"] < args.min_admit_reach:
                        continue
                    dataset.append(c["rows"])
                    admitted += 1
                    topk_admitted += 1
        finally:
            env.close()
    mean = lambda xs: statistics.mean(xs) if xs else 0.0
    return {
        "rollouts_attempted": attempted,
        "rollouts_admitted": admitted,
        "rollouts_admitted_by_threshold": threshold_admitted,
        "rollouts_admitted_by_top_k": topk_admitted,
        "candidate_reach_score_mean": mean(candidate_scores),
        "candidate_reach_score_best": max(candidate_scores) if candidate_scores else 0.0,
        "candidate_track_mae_mean_deg": mean(candidate_maes),
        "candidate_track_mae_best_deg": min(candidate_maes) if candidate_maes else 0.0,
        "target_trajectories": args.target_trajectories,
    }


def eval_in_physics(torch, model, norm, spec, vals, args, prepared_dir, device):
    maes, sub, way, cfree, sub15, way15 = [], [], [], [], [], []
    for csv_path, ref_rows in vals:
        try:
            env = RobotSceneEnv(args.data_root, csv_path, ref_rows, spec, prepared_dir,
                                substeps=args.substeps, motor_force=args.motor_force,
                                max_step_deg=args.max_step_deg)
        except FileNotFoundError:
            continue
        try:
            start = q_from_row(ref_rows[0], spec)
            rows, infos = physics_rollout(torch, model, norm, spec, env, start, 0.0, device, random.Random(0))
        finally:
            env.close()
        ref_q = [q_from_row(r, spec) for r in ref_rows]
        roll_q = [q_from_row(r, spec) for r in rows]
        n = min(len(ref_q), len(roll_q))
        step_err = [_mae(roll_q[t], ref_q[t]) for t in range(n)]
        maes.append(statistics.mean(step_err) if step_err else 0.0)
        se, wp = goal_indices(ref_rows)
        thr, loose = args.reach_threshold_deg, 15.0
        if se:
            sub.append(sum(1 for t in se if t < n and step_err[t] <= thr) / len(se))
            sub15.append(sum(1 for t in se if t < n and step_err[t] <= loose) / len(se))
        if wp:
            way.append(sum(1 for t in wp if t < n and step_err[t] <= thr) / len(wp))
            way15.append(sum(1 for t in wp if t < n and step_err[t] <= loose) / len(wp))
        if infos:
            cfree.append(sum(1 for i in infos if i["collision"] > 0) / len(infos))
    mean = lambda xs: statistics.mean(xs) if xs else 0.0
    return {
        "track_mae_median_deg": statistics.median(maes) if maes else 0.0,
        "track_mae_mean_deg": mean(maes),
        "subtask_reach_rate": mean(sub),
        "waypoint_reach_rate": mean(way),
        "subtask_reach_rate_15deg": mean(sub15),
        "waypoint_reach_rate_15deg": mean(way15),
        "collision_steps_ratio": mean(cfree),
        "num_val_files": len(maes),
    }


# ------------------------------------------------------------------ quality

def goal_indices(ref_rows):
    subtask_ends = []
    for t in range(len(ref_rows)):
        cur = (ref_rows[t].get("current_task") or "").strip()
        nxt = (ref_rows[t + 1].get("current_task") or "").strip() if t + 1 < len(ref_rows) else None
        if nxt != cur:
            subtask_ends.append(t)
    waypoints = [t for t, r in enumerate(ref_rows) if (r.get("waypoint") or "").strip()]
    return subtask_ends, waypoints


def reach_score(rows, ref_rows, spec, threshold_deg):
    roll_q = [q_from_row(r, spec) for r in rows]
    ref_q = [q_from_row(r, spec) for r in ref_rows]
    se, wp = goal_indices(ref_rows)
    idxs = se + wp
    if not idxs:
        return 0.0
    n = len(roll_q)
    hit = sum(1 for t in idxs if t < n and _mae(roll_q[t], ref_q[t]) <= threshold_deg)
    return hit / len(idxs)


def trajectory_mae(rows, ref_rows, spec):
    roll_q = [q_from_row(r, spec) for r in rows]
    ref_q = [q_from_row(r, spec) for r in ref_rows]
    n = min(len(roll_q), len(ref_q))
    if n == 0:
        return float("inf")
    return statistics.mean(_mae(roll_q[t], ref_q[t]) for t in range(n))


def _mae(a, b):
    return sum(abs(math.degrees(x - y)) for x, y in zip(a, b)) / len(a)


def print_trend(history):
    print("\n=== IRPO trend (evaluated in PyBullet physics) ===")
    print(
        f"{'iter':<6}{'trajs':>7}{'post':>7}{'attempt':>9}{'admit':>7}"
        f"{'track_MAE_med':>15}{'subtask':>10}{'waypoint':>10}{'coll_ratio':>11}"
    )
    for m in history:
        print(
            f"{m['iteration']:<6}{m['num_trajectories']:>7}"
            f"{m.get('num_trajectories_after_boost', m['num_trajectories']):>7}"
            f"{m.get('rollouts_attempted', 0):>9}{m.get('rollouts_admitted', 0):>7}"
            f"{m['track_mae_median_deg']:>15.1f}"
            f"{m['subtask_reach_rate']:>10.3f}{m['waypoint_reach_rate']:>10.3f}{m['collision_steps_ratio']:>11.3f}"
        )


if __name__ == "__main__":
    main()
