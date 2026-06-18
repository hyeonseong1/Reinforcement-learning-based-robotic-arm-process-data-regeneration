#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from path_utils import data_path, project_path

from bc_robot.data import FeatureSpec, annotate_phase, find_robot_csv_files, q_from_row, read_robot_csv
from bc_robot.grouping import filter_six_axis_files, group_info_for_csv
from bc_robot.model import require_torch
from bc_robot.safety import make_safety_checker
from scripts.simulate import choose_device, load_policy_for_csv, rollout_kinematic, write_rollout


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a robot policy over robot CSV trajectories.")
    parser.add_argument("--data-root", default="Dataset", help="Dataset root containing Training/ and Validation/.")
    parser.add_argument("--policy", default="outputs/bc_delta/policy.pt", help="Trained BC policy checkpoint.")
    parser.add_argument("--split", default="Validation", choices=["Training", "Validation", "all"])
    parser.add_argument("--out-dir", default="outputs/bc_delta/eval", help="Directory for evaluation outputs.")
    parser.add_argument("--max-files", type=int, default=None, help="Evaluate only the first N CSV files (after --process/--robot-substr filtering).")
    parser.add_argument("--process", default=None, help="Only evaluate files whose process code contains this (mirrors train_irpo selection).")
    parser.add_argument("--robot-substr", default=None, help="Only evaluate files whose robot key contains this (mirrors train_irpo selection).")
    parser.add_argument("--max-steps", type=int, default=None, help="Evaluate only the first N rollout steps per CSV.")
    parser.add_argument("--fallback-dt", type=float, default=0.1)
    parser.add_argument("--max-step-deg", type=float, default=20.0, help="Safety clamp for one policy step.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0.")
    parser.add_argument("--write-rollouts", action="store_true", help="Also save per-file rollout CSVs.")
    parser.add_argument("--rollout-warning-deg", type=float, default=10.0)
    parser.add_argument("--final-warning-deg", type=float, default=30.0)
    parser.add_argument(
        "--require-policy-exact-match",
        action="store_true",
        help="Skip files whose grouped policy falls back to the default group.",
    )
    parser.add_argument(
        "--no-six-axis-only",
        dest="six_axis_only",
        action="store_false",
        help="Evaluate all robots. By default only 6-axis robots are used.",
    )
    parser.set_defaults(six_axis_only=True)
    parser.add_argument(
        "--goal-threshold-deg",
        type=float,
        default=5.0,
        help="Mean joint error threshold (deg) for reaching a sub-task or waypoint pose.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch, _ = require_torch()
    device = choose_device(torch, args.device)

    data_root = data_path(args.data_root)
    out_dir = project_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    policy_path = project_path(args.policy)
    policy_payload = torch.load(policy_path, map_location=device)
    policy_cache: dict = {}

    csv_files = find_robot_csv_files(data_root, split=args.split)
    if args.six_axis_only:
        csv_files = filter_six_axis_files(data_root, csv_files)
    if args.process is not None or args.robot_substr is not None:
        def _matches(path):
            info = group_info_for_csv(data_root, path, "process_robot")
            ok_p = args.process is None or args.process in (info.process_code or "")
            ok_r = args.robot_substr is None or args.robot_substr in (info.robot_key or "")
            return ok_p and ok_r
        csv_files = [f for f in csv_files if _matches(f)]
    if args.max_files is not None:
        csv_files = csv_files[: args.max_files]
    if not csv_files:
        raise SystemExit(f"No CSV files found for split={args.split}.")

    per_file = []
    subtask_breakdown: dict[str, dict] = {}
    max_step_rad = math.radians(args.max_step_deg)
    for index, csv_path in enumerate(csv_files, 1):
        rows = read_robot_csv(csv_path)
        # Annotate phase over the full demo before truncation (phase clock must
        # match training: i / (len-1) of the whole trajectory).
        annotate_phase(rows)
        if args.max_steps is not None:
            rows = rows[: args.max_steps + 1]
        if len(rows) < 2:
            continue

        runtime = load_policy_for_csv(torch, policy_payload, data_root, csv_path, device, cache=policy_cache)
        if args.require_policy_exact_match and not runtime["group_exact_match"]:
            print(f"[{index}/{len(csv_files)}] {csv_path.name} skipped: no exact policy group")
            continue
        spec = runtime["spec"]
        model = runtime["model"]
        normalizer = runtime["normalizer"]

        rollout_rows, metrics = rollout_kinematic(
            torch,
            model,
            normalizer,
            rows,
            spec,
            device,
            fallback_dt=args.fallback_dt,
            max_step_rad=max_step_rad,
        )
        baseline = evaluate_hold_baselines(rows, spec)
        subtask = evaluate_subtask_success(rollout_rows, args.goal_threshold_deg)
        waypoint = evaluate_waypoint_reach(rollout_rows, args.goal_threshold_deg)
        safety = evaluate_safety(
            args,
            data_root,
            csv_path,
            rollout_rows,
            out_dir / "prepared_urdf",
        )
        row = {
            "file": str(csv_path.relative_to(data_root) if csv_path.is_relative_to(data_root) else csv_path),
            "policy_group_by": runtime["group_by"],
            "policy_group_key": runtime["group_key"],
            "selected_policy_group_key": runtime["selected_group_key"],
            "policy_group_exact_match": float(runtime["group_exact_match"]),
            "num_steps": metrics["num_steps"],
            "teacher_forced_joint_mae_deg": metrics["teacher_forced_joint_mae_deg"],
            "rollout_joint_mae_deg": metrics["rollout_joint_mae_deg"],
            "rollout_final_joint_mae_deg": metrics["rollout_final_joint_mae_deg"],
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

        if args.write_rollouts:
            rollout_path = out_dir / "rollouts" / f"{index:04d}_{csv_path.stem}_rollout.csv"
            rollout_path.parent.mkdir(parents=True, exist_ok=True)
            write_rollout(rollout_path, rollout_rows)

        print(
            f"[{index}/{len(csv_files)}] {csv_path.name} "
            f"group={row['selected_policy_group_key']} "
            f"tf={row['teacher_forced_joint_mae_deg']:.3f}deg "
            f"rollout={row['rollout_joint_mae_deg']:.3f}deg "
            f"final={row['rollout_final_joint_mae_deg']:.3f}deg "
            f"subtasks={row['subtasks_reached']}/{row['num_subtasks']} "
            f"waypoints={row['waypoints_reached']}/{row['num_waypoints']} "
            f"success={int(row['task_success'])} "
            f"collision={row['collision_steps_ratio']:.3f} "
            f"collision_free={int(row['collision_free'])} "
            f"joint_limit={row['joint_limit_violation_rate']:.3f}"
        )

    if not per_file:
        raise SystemExit("No valid trajectories were evaluated.")

    summary = build_summary(args, per_file, policy_payload, policy_path, subtask_breakdown)
    summary_path = out_dir / "summary.json"
    per_file_path = out_dir / "per_file_metrics.csv"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_per_file_csv(per_file_path, per_file)

    print("")
    print(f"Saved summary: {summary_path}")
    print(f"Saved per-file metrics: {per_file_path}")
    print_summary(summary)


def evaluate_hold_baselines(rows: list[dict[str, str]], spec: FeatureSpec) -> dict:
    qs = [q_from_row(row, spec) for row in rows]
    zero_action_errors = []
    hold_initial_errors = []
    q0 = qs[0]

    for q, q_next in zip(qs[:-1], qs[1:]):
        zero_action_errors.append(mean_abs_deg(vector_diff(q, q_next)))
        hold_initial_errors.append(mean_abs_deg(vector_diff(q0, q_next)))

    return {
        "zero_action_teacher_forced_joint_mae_deg": safe_mean(zero_action_errors),
        "hold_initial_rollout_joint_mae_deg": safe_mean(hold_initial_errors),
        "hold_initial_final_joint_mae_deg": hold_initial_errors[-1] if hold_initial_errors else 0.0,
    }


def evaluate_subtask_success(rollout_rows: list[dict], reach_threshold_deg: float) -> dict:
    """Success per sub-task: did the rollout reach the demonstration pose at the
    end of each contiguous ``target_task`` segment within the threshold?"""
    if not rollout_rows:
        return {"num_subtasks": 0, "subtasks_reached": 0, "subtask_success_rate": None, "details": []}

    segments: list[tuple[str, dict]] = []
    seg_name = rollout_rows[0].get("target_task", "")
    seg_last = rollout_rows[0]
    for record in rollout_rows[1:]:
        name = record.get("target_task", "")
        if name != seg_name:
            segments.append((seg_name, seg_last))
            seg_name = name
        seg_last = record
    segments.append((seg_name, seg_last))

    details = []
    reached = 0
    for name, last_record in segments:
        error = float(last_record["rollout_joint_mae_deg"])
        ok = error <= reach_threshold_deg
        reached += int(ok)
        details.append({"task": name, "reached": ok, "final_error_deg": error})

    total = len(segments)
    return {
        "num_subtasks": total,
        "subtasks_reached": reached,
        "subtask_success_rate": reached / total if total else None,
        "details": details,
    }


def evaluate_waypoint_reach(rollout_rows: list[dict], reach_threshold_deg: float) -> dict:
    """Success per waypoint: at every flagged waypoint pose, did the rollout reach
    the demonstration pose within the threshold?"""
    details = []
    reached = 0
    for record in rollout_rows:
        if not record.get("waypoint"):
            continue
        error = float(record["rollout_joint_mae_deg"])
        ok = error <= reach_threshold_deg
        reached += int(ok)
        details.append(
            {
                "step": int(record["step"]),
                "task": record.get("target_task", ""),
                "reached": ok,
                "error_deg": error,
            }
        )

    total = len(details)
    return {
        "num_waypoints": total,
        "waypoints_reached": reached,
        "waypoint_reach_rate": reached / total if total else None,
        "details": details,
    }


def evaluate_safety(
    args: argparse.Namespace,
    data_root: Path,
    csv_path: Path,
    rollout_rows: list[dict],
    prepared_urdf_dir: Path,
) -> dict:
    try:
        checker = make_safety_checker(data_root, csv_path, prepared_urdf_dir)
    except FileNotFoundError as exc:
        print(f"[warning] Safety check unavailable for {csv_path.name}: {exc}")
        return {
            "collision_steps_ratio": 0.0,
            "collision_free": 1.0,
            "joint_limit_violation_rate": 0.0,
            "safety_available": 0.0,
        }
    try:
        collision_steps = 0
        joint_limit_steps = 0

        for record in rollout_rows:
            q = [float(record[f"pred_joint{i}_rad"]) for i in range(1, 7)]
            safety = checker.check_q(q)
            collision_steps += int(safety["collision"])
            joint_limit_steps += int(safety["joint_limit"])

        num_steps = len(rollout_rows)
        return {
            "collision_steps_ratio": collision_steps / num_steps if num_steps else 0.0,
            "collision_free": float(collision_steps == 0),
            "joint_limit_violation_rate": joint_limit_steps / num_steps if num_steps else 0.0,
            "safety_available": 1.0,
        }
    finally:
        checker.close()


def build_summary(
    args: argparse.Namespace,
    per_file: list[dict],
    policy_payload: dict,
    policy_path: Path,
    subtask_breakdown: dict[str, dict],
) -> dict:
    total_steps = sum(row["num_steps"] for row in per_file)
    total_subtasks = sum(row["num_subtasks"] for row in per_file)
    subtasks_reached = sum(row["subtasks_reached"] for row in per_file)
    total_waypoints = sum(row["num_waypoints"] for row in per_file)
    waypoints_reached = sum(row["waypoints_reached"] for row in per_file)
    return {
        "policy": str(policy_path),
        "policy_type": policy_payload.get("policy_type", "bc"),
        "base_policy_type": policy_payload.get("base_policy_type", policy_payload.get("policy_type", "bc")),
        "policy_group_by": policy_payload.get("group_by", "none") if policy_payload.get("policy_type") == "grouped" else "none",
        "split": args.split,
        "num_files": len(per_file),
        "num_steps_total": total_steps,
        "max_step_deg": args.max_step_deg,
        "reach_threshold_deg": args.goal_threshold_deg,
        "success_definition": (
            "A sub-task is reached when the rollout joint pose at the end of its task "
            "segment is within reach_threshold_deg; a waypoint is reached when the rollout "
            "joint pose at the flagged step is within reach_threshold_deg. A file is a "
            "task_success when all sub-tasks and all waypoints are reached."
        ),
        "task_metrics": {
            "subtask_success_rate": subtasks_reached / total_subtasks if total_subtasks else None,
            "subtask_success_rate_per_file_mean": mean_skip_none([row["subtask_success_rate"] for row in per_file]),
            "subtasks_reached": subtasks_reached,
            "num_subtasks": total_subtasks,
            "waypoint_reach_rate": waypoints_reached / total_waypoints if total_waypoints else None,
            "waypoint_reach_rate_per_file_mean": mean_skip_none([row["waypoint_reach_rate"] for row in per_file]),
            "waypoints_reached": waypoints_reached,
            "num_waypoints": total_waypoints,
            "collision_free_rate": safe_mean([row["collision_free"] for row in per_file]),
            "task_success_rate": safe_mean([row["task_success"] for row in per_file]),
            "subtask_success_by_name": subtask_success_by_name(subtask_breakdown),
        },
        "metrics": {
            "teacher_forced_joint_mae_deg": stats(per_file, "teacher_forced_joint_mae_deg"),
            "rollout_joint_mae_deg": stats(per_file, "rollout_joint_mae_deg"),
            "rollout_final_joint_mae_deg": stats(per_file, "rollout_final_joint_mae_deg"),
            "zero_action_teacher_forced_joint_mae_deg": stats(per_file, "zero_action_teacher_forced_joint_mae_deg"),
            "hold_initial_rollout_joint_mae_deg": stats(per_file, "hold_initial_rollout_joint_mae_deg"),
            "hold_initial_final_joint_mae_deg": stats(per_file, "hold_initial_final_joint_mae_deg"),
            "collision_steps_ratio": stats(per_file, "collision_steps_ratio"),
            "joint_limit_violation_rate": stats(per_file, "joint_limit_violation_rate"),
        },
        "counts": {
            "policy_groups_used": len({row["selected_policy_group_key"] for row in per_file}),
            "files_with_policy_group_fallback": sum(row["policy_group_exact_match"] < 1.0 for row in per_file),
            "files_rollout_mae_over_warning": sum(
                row["rollout_joint_mae_deg"] > args.rollout_warning_deg for row in per_file
            ),
            "files_final_mae_over_warning": sum(
                row["rollout_final_joint_mae_deg"] > args.final_warning_deg for row in per_file
            ),
            "rollout_warning_deg": args.rollout_warning_deg,
            "final_warning_deg": args.final_warning_deg,
        },
        "worst_5_by_rollout_mae": sorted(per_file, key=lambda row: row["rollout_joint_mae_deg"], reverse=True)[:5],
        "best_5_by_rollout_mae": sorted(per_file, key=lambda row: row["rollout_joint_mae_deg"])[:5],
    }


def subtask_success_by_name(subtask_breakdown: dict[str, dict]) -> dict:
    result = {}
    for name, stat in sorted(subtask_breakdown.items()):
        total = stat["total"]
        result[name] = {
            "success_rate": stat["reached"] / total if total else None,
            "reached": stat["reached"],
            "count": total,
            "mean_final_error_deg": statistics.mean(stat["errors"]) if stat["errors"] else None,
        }
    return result


def mean_skip_none(values: list) -> float | None:
    present = [float(value) for value in values if value is not None]
    return sum(present) / len(present) if present else None


def stats(rows: list[dict], key: str) -> dict:
    values = [float(row[key]) for row in rows]
    ordered = sorted(values)
    return {
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "p25": percentile(ordered, 0.25),
        "p75": percentile(ordered, 0.75),
    }


def percentile(ordered_values: list[float], ratio: float) -> float:
    if not ordered_values:
        return 0.0
    index = round((len(ordered_values) - 1) * ratio)
    return ordered_values[index]


def write_per_file_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(summary: dict) -> None:
    metrics = summary["metrics"]
    counts = summary["counts"]
    task = summary["task_metrics"]
    print("Policy evaluation summary")
    print(f"- files: {summary['num_files']}, steps: {summary['num_steps_total']}")
    print(
        f"- policy grouping: {summary['policy_group_by']}, "
        f"groups used={counts['policy_groups_used']}, fallback files={counts['files_with_policy_group_fallback']}"
    )
    print(f"- reach threshold: {summary['reach_threshold_deg']:.3f} deg")
    print_optional_rate(
        f"sub-task success rate ({task['subtasks_reached']}/{task['num_subtasks']} sub-tasks)",
        task["subtask_success_rate"],
    )
    print_optional_rate("sub-task success rate (per-file mean)", task["subtask_success_rate_per_file_mean"])
    print_optional_rate(
        f"waypoint reach rate ({task['waypoints_reached']}/{task['num_waypoints']} waypoints)",
        task["waypoint_reach_rate"],
    )
    print_optional_rate("waypoint reach rate (per-file mean)", task["waypoint_reach_rate_per_file_mean"])
    print_rate("collision-free rate", task["collision_free_rate"])
    print_rate("task success rate (all sub-tasks and waypoints reached)", task["task_success_rate"])
    print_subtask_breakdown(task["subtask_success_by_name"])
    print_metric("teacher-forced joint MAE", metrics["teacher_forced_joint_mae_deg"])
    print_metric("rollout joint MAE", metrics["rollout_joint_mae_deg"])
    print_metric("rollout final joint MAE", metrics["rollout_final_joint_mae_deg"])
    print_metric("hold-initial rollout MAE", metrics["hold_initial_rollout_joint_mae_deg"])
    print_ratio("collision steps ratio", metrics["collision_steps_ratio"])
    print_ratio("joint limit violation rate", metrics["joint_limit_violation_rate"])
    print(
        f"- rollout>{counts['rollout_warning_deg']:.1f}deg: "
        f"{counts['files_rollout_mae_over_warning']}/{summary['num_files']} files"
    )
    print(
        f"- final>{counts['final_warning_deg']:.1f}deg: "
        f"{counts['files_final_mae_over_warning']}/{summary['num_files']} files"
    )


def print_metric(label: str, metric: dict) -> None:
    print(
        f"- {label}: mean={metric['mean']:.3f}, median={metric['median']:.3f}, "
        f"min={metric['min']:.3f}, max={metric['max']:.3f} deg"
    )


def print_ratio(label: str, metric: dict) -> None:
    print(
        f"- {label}: mean={metric['mean']:.3f}, median={metric['median']:.3f}, "
        f"min={metric['min']:.3f}, max={metric['max']:.3f}"
    )


def print_rate(label: str, value: float) -> None:
    print(f"- {label}: {value:.3f}")


def print_optional_rate(label: str, value: float | None) -> None:
    print(f"- {label}: {'n/a' if value is None else f'{value:.3f}'}")


def print_subtask_breakdown(by_name: dict) -> None:
    if not by_name:
        return
    print("- sub-task success by name:")
    for name, stat in by_name.items():
        rate = "n/a" if stat["success_rate"] is None else f"{stat['success_rate']:.3f}"
        mean_err = "n/a" if stat["mean_final_error_deg"] is None else f"{stat['mean_final_error_deg']:.2f}deg"
        print(f"    {name}: {rate} ({stat['reached']}/{stat['count']}, mean_err={mean_err})")


def mean_abs_deg(values_rad: list[float]) -> float:
    return safe_mean([abs(math.degrees(value)) for value in values_rad])


def vector_diff(left: list[float], right: list[float]) -> list[float]:
    return [a - b for a, b in zip(left, right)]


def safe_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


if __name__ == "__main__":
    main()
