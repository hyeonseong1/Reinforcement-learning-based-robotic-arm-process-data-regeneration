#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

from path_utils import data_path, project_path

from bc_robot.augment import JointPID, PIDGains
from bc_robot.data import (
    FeatureSpec,
    collect_task_vocab,
    find_robot_csv_files,
    q_from_row,
    read_robot_csv,
    timestamp_delta,
)
from bc_robot.grouping import filter_six_axis_files, group_files_by, group_info_for_csv
from evaluate import (
    build_summary,
    evaluate_hold_baselines,
    evaluate_safety,
    evaluate_subtask_success,
    evaluate_waypoint_reach,
    mean_abs_deg,
    print_summary,
    vector_diff,
    write_per_file_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a privileged joint-space PID trajectory tracker.")
    parser.add_argument("--data-root", default="Dataset")
    parser.add_argument("--split", default="Validation", choices=["Training", "Validation", "all"])
    parser.add_argument("--out-dir", default="outputs/pid/eval")
    parser.add_argument("--group-by", default="process_robot", choices=["process_robot", "process", "robot", "none"])
    parser.add_argument("--require-val-groups", action="store_true", help="Evaluate only groups that exist in both train and validation.")
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--fallback-dt", type=float, default=0.1)
    parser.add_argument("--max-step-deg", type=float, default=20.0)
    parser.add_argument("--goal-threshold-deg", type=float, default=5.0)
    parser.add_argument("--rollout-warning-deg", type=float, default=10.0)
    parser.add_argument("--final-warning-deg", type=float, default=30.0)
    parser.add_argument("--pid-kp", type=float, default=0.6)
    parser.add_argument("--pid-ki", type=float, default=0.0)
    parser.add_argument("--pid-kd", type=float, default=0.05)
    parser.add_argument("--init-noise-deg", type=float, default=0.0)
    parser.add_argument(
        "--target-offset",
        type=int,
        default=1,
        help="Reference step used as PID setpoint. 1 means target the next recorded pose.",
    )
    parser.add_argument(
        "--no-six-axis-only",
        dest="six_axis_only",
        action="store_false",
        help="Evaluate all robots. By default only 6-axis robots are used.",
    )
    parser.set_defaults(six_axis_only=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = data_path(args.data_root)
    out_dir = project_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_files = find_robot_csv_files(data_root, args.split)
    if args.six_axis_only:
        csv_files = filter_six_axis_files(data_root, csv_files)
    if args.require_val_groups and args.group_by != "none":
        csv_files = keep_validation_groups(data_root, csv_files, args.group_by)
    if args.max_files is not None:
        csv_files = csv_files[: args.max_files]
    if not csv_files:
        raise SystemExit("No CSV files selected for PID evaluation.")

    spec = FeatureSpec(action_mode="delta_joint", angle_unit="degrees", task_vocab=collect_task_vocab(csv_files))
    gains = PIDGains(args.pid_kp, args.pid_ki, args.pid_kd)
    rng = random.Random(42)
    per_file = []
    subtask_breakdown: dict[str, dict] = {}

    for index, csv_path in enumerate(csv_files, 1):
        rows = read_robot_csv(csv_path)
        if args.max_steps is not None:
            rows = rows[: args.max_steps + 1]
        if len(rows) < 2:
            continue

        rollout_rows, metrics = rollout_pid(rows, spec, gains, args, rng)
        baseline = evaluate_hold_baselines(rows, spec)
        subtask = evaluate_subtask_success(rollout_rows, args.goal_threshold_deg)
        waypoint = evaluate_waypoint_reach(rollout_rows, args.goal_threshold_deg)
        safety = evaluate_safety(args, data_root, csv_path, rollout_rows, out_dir / "prepared_urdf")
        info = group_info_for_csv(data_root, csv_path, args.group_by) if args.group_by != "none" else None
        group_key = info.key if info is not None else "all"
        row = {
            "file": str(csv_path.relative_to(data_root) if csv_path.is_relative_to(data_root) else csv_path),
            "policy_group_by": args.group_by,
            "policy_group_key": group_key,
            "selected_policy_group_key": group_key,
            "policy_group_exact_match": 1.0,
            **metrics,
            **baseline,
            "num_subtasks": subtask["num_subtasks"],
            "subtasks_reached": subtask["subtasks_reached"],
            "subtask_success_rate": subtask["subtask_success_rate"],
            "num_waypoints": waypoint["num_waypoints"],
            "waypoints_reached": waypoint["waypoints_reached"],
            "waypoint_reach_rate": waypoint["waypoint_reach_rate"],
            **safety,
        }
        subtask_ok = subtask["subtask_success_rate"] is None or subtask["subtask_success_rate"] >= 1.0
        waypoint_ok = waypoint["waypoint_reach_rate"] is None or waypoint["waypoint_reach_rate"] >= 1.0
        row["task_success"] = float(subtask_ok and waypoint_ok)
        per_file.append(row)

        for detail in subtask["details"]:
            stat = subtask_breakdown.setdefault(detail["task"], {"reached": 0, "total": 0, "errors": []})
            stat["total"] += 1
            stat["reached"] += int(detail["reached"])
            stat["errors"].append(detail["final_error_deg"])

        print(
            f"[{index}/{len(csv_files)}] {csv_path.name} group={group_key} "
            f"rollout={row['rollout_joint_mae_deg']:.3f}deg final={row['rollout_final_joint_mae_deg']:.3f}deg "
            f"subtasks={row['subtasks_reached']}/{row['num_subtasks']} waypoints={row['waypoints_reached']}/{row['num_waypoints']}"
        )

    if not per_file:
        raise SystemExit("No valid trajectories were evaluated.")

    policy_payload = {"policy_type": "grouped", "base_policy_type": "pid", "group_by": args.group_by}
    policy_path = out_dir / "pid_controller"
    summary = build_summary(args, per_file, policy_payload, policy_path, subtask_breakdown)
    summary["pid_gains"] = {"kp": args.pid_kp, "ki": args.pid_ki, "kd": args.pid_kd}
    summary["pid_target_offset"] = args.target_offset
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_per_file_csv(out_dir / "per_file_metrics.csv", per_file)
    print("")
    print(f"Saved summary: {out_dir / 'summary.json'}")
    print(f"Saved per-file metrics: {out_dir / 'per_file_metrics.csv'}")
    print_summary(summary)


def keep_validation_groups(data_root: Path, csv_files: list[Path], group_by: str) -> list[Path]:
    train_groups = group_files_by(data_root, filter_six_axis_files(data_root, find_robot_csv_files(data_root, "Training")), group_by)
    val_groups = group_files_by(data_root, filter_six_axis_files(data_root, find_robot_csv_files(data_root, "Validation")), group_by)
    matched = set(train_groups) & set(val_groups)
    return [path for path in csv_files if group_info_for_csv(data_root, path, group_by).key in matched]


def rollout_pid(
    rows: list[dict[str, str]],
    spec: FeatureSpec,
    gains: PIDGains,
    args: argparse.Namespace,
    rng: random.Random,
) -> tuple[list[dict], dict]:
    ref_q = [q_from_row(row, spec) for row in rows]
    noise = math.radians(args.init_noise_deg)
    q = [ref_q[0][j] + rng.gauss(0.0, noise) for j in range(6)]
    pid = JointPID(gains)
    max_step = math.radians(args.max_step_deg)
    rollout_rows = []
    errors = []

    for step, (row, next_row) in enumerate(zip(rows[:-1], rows[1:])):
        dt = timestamp_delta(row, next_row) or args.fallback_dt
        if dt <= 0:
            dt = args.fallback_dt
        target = ref_q[min(step + max(args.target_offset, 0), len(ref_q) - 1)]
        action = pid.step([target[j] - q[j] for j in range(6)], dt)
        action = [max(-max_step, min(max_step, value)) for value in action]
        q_next = [q[j] + action[j] for j in range(6)]
        teacher_next_q = q_from_row(next_row, spec)
        error_deg = mean_abs_deg(vector_diff(q_next, teacher_next_q))
        errors.append(error_deg)

        record = {
            "step": step,
            "timestamp": row.get("timestamp", ""),
            "current_task": row.get("current_task", ""),
            "target_task": (next_row.get("current_task") or "").strip(),
            "waypoint": (next_row.get("waypoint") or "").strip(),
            "dt": dt,
            "teacher_forced_joint_mae_deg": error_deg,
            "rollout_joint_mae_deg": error_deg,
        }
        for i in range(6):
            record[f"pred_joint{i + 1}_rad"] = q_next[i]
            record[f"teacher_joint{i + 1}_rad"] = teacher_next_q[i]
            record[f"pred_joint{i + 1}_deg"] = math.degrees(q_next[i])
            record[f"teacher_joint{i + 1}_deg"] = math.degrees(teacher_next_q[i])
        rollout_rows.append(record)
        q = q_next

    return rollout_rows, {
        "num_steps": len(rollout_rows),
        "teacher_forced_joint_mae_deg": sum(errors) / len(errors) if errors else 0.0,
        "rollout_joint_mae_deg": sum(errors) / len(errors) if errors else 0.0,
        "rollout_final_joint_mae_deg": errors[-1] if errors else 0.0,
    }


if __name__ == "__main__":
    main()
