#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from path_utils import data_path, project_path

from bc_robot.data import find_robot_csv_files
from bc_robot.grouping import (
    filter_six_axis_files,
    group_files_by,
    group_metadata_for_files,
)
from bc_robot.model import require_torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run IRPO per process_robot group and summarize baseline-vs-IRPO improvements."
    )
    parser.add_argument("--data-root", default="Dataset")
    parser.add_argument("--output-dir", default="outputs/irpo_grouped")
    parser.add_argument("--group-by", default="process_robot", choices=["process_robot"])
    parser.add_argument("--min-train-files", type=int, default=1)
    parser.add_argument("--min-val-files", type=int, default=1)
    parser.add_argument("--max-groups", type=int, default=None, help="Optional cap for quick experiments.")
    parser.add_argument("--group-key-contains", default=None, help="Optional substring filter for group keys.")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse a group run if irpo_history.json exists.")
    parser.add_argument("--dry-run", action="store_true", help="Only print selected groups.")

    parser.add_argument("--num-train-files", type=int, default=3)
    parser.add_argument("--max-val-files", type=int, default=6)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden-sizes", default="256,256,128")
    parser.add_argument("--arch", default="simba", choices=["simba", "mlp"],
                        help="Per-group policy architecture (forwarded to train_irpo.py).")
    parser.add_argument("--simba-hidden", type=int, default=256)
    parser.add_argument("--simba-blocks", type=int, default=2)
    parser.add_argument("--simba-expansion", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--reach-threshold-deg", type=float, default=5.0)
    parser.add_argument("--max-step-deg", type=float, default=20.0)
    parser.add_argument("--rollouts-per-file", type=int, default=8)
    parser.add_argument("--accept-reach", type=float, default=0.6)
    parser.add_argument("--target-trajectories", type=int, default=0)
    parser.add_argument("--admit-top-k-per-file", type=int, default=0)
    parser.add_argument("--min-admit-reach", type=float, default=0.0)
    parser.add_argument("--explore-noise-deg", type=float, default=1.0)
    parser.add_argument("--betas", default="1.0,0.9,0.7,0.5")
    parser.add_argument(
        "--rl-only",
        action="store_true",
        help="Disable PID correction in every group by forwarding --rl-only to train_irpo.py.",
    )
    parser.add_argument(
        "--pid-only",
        action="store_true",
        help="Seed each group's initial dataset with PID trajectories instead of raw demos.",
    )
    parser.add_argument("--augment-pid", type=int, default=1)
    parser.add_argument("--seed-experience", default=None,
                        help="PPO experience.json to seed each group's iteration-0 BC dataset.")
    parser.add_argument("--init-noise-deg", type=float, default=3.0)
    parser.add_argument("--substeps", type=int, default=12)
    parser.add_argument("--motor-force", type=float, default=500.0)
    parser.add_argument("--max-rows", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.rl_only:
        args.betas = "0"
    data_root = data_path(args.data_root)
    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_groups, val_groups, metadata = select_groups(args, data_root)
    selected = []
    for key in sorted(train_groups):
        if args.group_key_contains and args.group_key_contains not in key:
            continue
        train_count = len(train_groups[key])
        val_count = len(val_groups.get(key, []))
        if train_count < args.min_train_files or val_count < args.min_val_files:
            continue
        selected.append((key, train_count, val_count, metadata[key]))
        if args.max_groups is not None and len(selected) >= args.max_groups:
            break

    if not selected:
        raise SystemExit("No IRPO groups selected; relax filters or check Dataset.")

    print(f"[IRPO grouped] selected {len(selected)} groups")
    for key, train_count, val_count, meta in selected:
        val_note = "validation" if val_count else "train_fallback"
        print(
            f"  - {key}: train={train_count} val={val_count} eval={val_note} "
            f"process={meta.get('process_code')} robot={meta.get('robot_key')}"
        )

    if args.dry_run:
        return

    rows = []
    for index, (key, train_count, val_count, meta) in enumerate(selected, 1):
        group_dir = output_dir / "groups" / key
        print(f"\n[group {index}/{len(selected)}] {key}")
        history_path = group_dir / "irpo_history.json"
        if args.skip_existing and history_path.exists():
            print(f"  reuse {history_path}")
        else:
            run_group(args, data_root, group_dir, meta)

        if not history_path.exists():
            rows.append(error_row(key, train_count, val_count, meta, "missing_history"))
            continue
        rows.append(summarize_group(key, train_count, val_count, meta, history_path))

    write_summary(output_dir, rows)
    write_grouped_policy(output_dir, selected, metadata, args.group_by)
    print(f"\nSaved grouped IRPO summary to {output_dir / 'summary.csv'}")
    print(f"Saved grouped IRPO policy bundle to {output_dir / 'policy.pt'}")


def select_groups(args: argparse.Namespace, data_root: Path):
    train_files = filter_six_axis_files(data_root, find_robot_csv_files(data_root, "Training"))
    val_files = filter_six_axis_files(data_root, find_robot_csv_files(data_root, "Validation"))
    train_groups = group_files_by(data_root, train_files, args.group_by)
    val_groups = group_files_by(data_root, val_files, args.group_by)
    metadata = group_metadata_for_files(data_root, args.group_by, train_files + val_files)
    return train_groups, val_groups, metadata


def run_group(args: argparse.Namespace, data_root: Path, group_dir: Path, meta: dict) -> None:
    process_code = meta.get("process_code") or ""
    robot_key = meta.get("robot_key") or ""
    if not process_code or not robot_key:
        raise RuntimeError(f"Cannot run IRPO without process/robot metadata: {meta}")

    cmd = [
        sys.executable,
        str(Path(__file__).with_name("train_irpo.py")),
        "--data-root",
        str(data_root),
        "--output-dir",
        str(group_dir),
        "--process",
        process_code,
        "--robot-substr",
        robot_key,
        "--num-train-files",
        str(args.num_train_files),
        "--max-val-files",
        str(args.max_val_files),
        "--iterations",
        str(args.iterations),
        "--epochs",
        str(args.epochs),
        "--lr",
        str(args.lr),
        "--hidden-sizes",
        args.hidden_sizes,
        "--arch",
        args.arch,
        "--simba-hidden",
        str(args.simba_hidden),
        "--simba-blocks",
        str(args.simba_blocks),
        "--simba-expansion",
        str(args.simba_expansion),
        "--seed",
        str(args.seed),
        "--device",
        args.device,
        "--reach-threshold-deg",
        str(args.reach_threshold_deg),
        "--max-step-deg",
        str(args.max_step_deg),
        "--rollouts-per-file",
        str(args.rollouts_per_file),
        "--accept-reach",
        str(args.accept_reach),
        "--target-trajectories",
        str(args.target_trajectories),
        "--admit-top-k-per-file",
        str(args.admit_top_k_per_file),
        "--min-admit-reach",
        str(args.min_admit_reach),
        "--explore-noise-deg",
        str(args.explore_noise_deg),
        "--betas",
        args.betas,
        "--init-noise-deg",
        str(args.init_noise_deg),
        "--substeps",
        str(args.substeps),
        "--motor-force",
        str(args.motor_force),
        "--use-train-as-val-if-empty",
    ]
    if args.rl_only:
        cmd.append("--rl-only")
    if args.pid_only:
        cmd.extend(["--pid-only", "--augment-pid", str(args.augment_pid)])
    if args.seed_experience:
        cmd.extend(["--seed-experience", args.seed_experience])
    if args.max_rows is not None:
        cmd.extend(["--max-rows", str(args.max_rows)])
    subprocess.run(cmd, check=True)


def summarize_group(key: str, train_count: int, val_count: int, meta: dict, history_path: Path) -> dict:
    history = json.loads(history_path.read_text(encoding="utf-8"))
    if not history:
        return error_row(key, train_count, val_count, meta, "empty_history")
    baseline = history[0]
    final = history[-1]
    total_attempted = sum(int(row.get("rollouts_attempted", 0) or 0) for row in history)
    total_admitted = sum(int(row.get("rollouts_admitted", 0) or 0) for row in history)
    total_topk_admitted = sum(int(row.get("rollouts_admitted_by_top_k", 0) or 0) for row in history)
    total_threshold_admitted = sum(int(row.get("rollouts_admitted_by_threshold", 0) or 0) for row in history)
    return {
        "group_key": key,
        "process_code": meta.get("process_code") or "",
        "process_name": meta.get("process_name") or "",
        "robot_key": meta.get("robot_key") or "",
        "train_files_total": train_count,
        "val_files_total": val_count,
        "baseline_iteration": baseline.get("iteration", 0),
        "final_iteration": final.get("iteration", ""),
        "baseline_num_trajectories": baseline.get("num_trajectories", ""),
        "final_num_trajectories": final.get("num_trajectories", ""),
        "total_rollouts_attempted": total_attempted,
        "total_rollouts_admitted": total_admitted,
        "total_rollouts_admitted_by_threshold": total_threshold_admitted,
        "total_rollouts_admitted_by_top_k": total_topk_admitted,
        "val_source": final.get("val_source", "validation" if val_count else "train_fallback"),
        "baseline_track_mae_median_deg": baseline.get("track_mae_median_deg", ""),
        "final_track_mae_median_deg": final.get("track_mae_median_deg", ""),
        "track_mae_median_delta_deg": delta(final, baseline, "track_mae_median_deg"),
        "track_mae_median_improvement_pct": improvement_pct(baseline, final, "track_mae_median_deg", lower_is_better=True),
        "baseline_subtask_reach_rate": baseline.get("subtask_reach_rate", ""),
        "final_subtask_reach_rate": final.get("subtask_reach_rate", ""),
        "subtask_reach_rate_delta": delta(final, baseline, "subtask_reach_rate"),
        "baseline_waypoint_reach_rate": baseline.get("waypoint_reach_rate", ""),
        "final_waypoint_reach_rate": final.get("waypoint_reach_rate", ""),
        "waypoint_reach_rate_delta": delta(final, baseline, "waypoint_reach_rate"),
        "baseline_collision_steps_ratio": baseline.get("collision_steps_ratio", ""),
        "final_collision_steps_ratio": final.get("collision_steps_ratio", ""),
        "collision_steps_ratio_delta": delta(final, baseline, "collision_steps_ratio"),
        "num_val_files_evaluated": final.get("num_val_files", ""),
        "history_path": str(history_path),
        "status": "ok",
    }


def error_row(key: str, train_count: int, val_count: int, meta: dict, status: str) -> dict:
    return {
        "group_key": key,
        "process_code": meta.get("process_code") or "",
        "process_name": meta.get("process_name") or "",
        "robot_key": meta.get("robot_key") or "",
        "train_files_total": train_count,
        "val_files_total": val_count,
        "status": status,
    }


def delta(final: dict, baseline: dict, key: str):
    if key not in final or key not in baseline:
        return ""
    return final[key] - baseline[key]


def improvement_pct(baseline: dict, final: dict, key: str, lower_is_better: bool):
    if key not in final or key not in baseline or baseline[key] == 0:
        return ""
    if lower_is_better:
        return 100.0 * (baseline[key] - final[key]) / baseline[key]
    return 100.0 * (final[key] - baseline[key]) / baseline[key]


def write_summary(output_dir: Path, rows: list[dict]) -> None:
    json_path = output_dir / "summary.json"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    fieldnames = sorted({field for row in rows for field in row})
    preferred = [
        "group_key",
        "status",
        "process_code",
        "process_name",
        "robot_key",
        "train_files_total",
        "val_files_total",
        "baseline_iteration",
        "final_iteration",
        "baseline_num_trajectories",
        "final_num_trajectories",
        "val_source",
        "baseline_track_mae_median_deg",
        "final_track_mae_median_deg",
        "track_mae_median_delta_deg",
        "track_mae_median_improvement_pct",
        "baseline_subtask_reach_rate",
        "final_subtask_reach_rate",
        "subtask_reach_rate_delta",
        "baseline_waypoint_reach_rate",
        "final_waypoint_reach_rate",
        "waypoint_reach_rate_delta",
        "baseline_collision_steps_ratio",
        "final_collision_steps_ratio",
        "collision_steps_ratio_delta",
        "num_val_files_evaluated",
        "history_path",
    ]
    ordered = [field for field in preferred if field in fieldnames] + [field for field in fieldnames if field not in preferred]
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ordered)
        writer.writeheader()
        writer.writerows(rows)


def write_grouped_policy(output_dir: Path, selected: list[tuple], metadata: dict, group_by: str) -> None:
    torch, _ = require_torch()
    groups = {}
    sizes = {}
    for key, train_count, _val_count, _meta in selected:
        policy_path = output_dir / "groups" / key / "policy.pt"
        if not policy_path.exists():
            continue
        payload = torch.load(policy_path, map_location="cpu")
        groups[key] = {
            "metadata": metadata.get(key, {"key": key, "group_by": group_by}),
            "policy": payload,
        }
        sizes[key] = train_count

    if not groups:
        raise RuntimeError("No group policy.pt files were created.")
    default_group_key = max(sizes, key=sizes.get)
    torch.save(
        {
            "policy_type": "grouped",
            "base_policy_type": "bc",
            "source": "irpo_grouped",
            "group_by": group_by,
            "default_group_key": default_group_key,
            "groups": groups,
        },
        output_dir / "policy.pt",
    )


if __name__ == "__main__":
    main()