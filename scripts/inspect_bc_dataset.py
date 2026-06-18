#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from path_utils import data_path

from bc_robot.data import (
    FeatureSpec,
    build_transitions,
    collect_task_vocab,
    find_robot_csv_files,
    infer_robot_label_json,
    state_names,
)
from bc_robot.urdf import find_cad_urdf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect robot teaching CSVs for BC/offline RL use.")
    parser.add_argument("--data-root", default="Dataset")
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--max-rows-per-file", type=int, default=None)
    parser.add_argument("--action-mode", default="delta_joint", choices=["delta_joint", "next_joint", "joint_velocity"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = data_path(args.data_root)
    train_files = find_robot_csv_files(data_root, split="Training")
    val_files = find_robot_csv_files(data_root, split="Validation")
    all_files = train_files + val_files
    if args.max_files:
        all_files = all_files[: args.max_files]

    spec = FeatureSpec(
        action_mode=args.action_mode,
        task_vocab=collect_task_vocab(all_files, max_rows_per_file=args.max_rows_per_file),
    )
    transitions = build_transitions(all_files, spec, max_rows_per_file=args.max_rows_per_file)

    examples = []
    for csv_path in all_files[:5]:
        examples.append(
            {
                "csv": str(csv_path),
                "robot_label_json": str(infer_robot_label_json(data_root, csv_path) or ""),
                "cad_urdf": str(find_cad_urdf(data_root, csv_path) or ""),
            }
        )

    summary = {
        "num_train_csv": len(train_files),
        "num_validation_csv": len(val_files),
        "num_selected_csv": len(all_files),
        "num_transitions": transitions.num_transitions,
        "skipped_rows": transitions.skipped_rows,
        "state_dim": len(state_names(spec)),
        "action_dim": 6,
        "num_task_tokens": len(spec.task_vocab or []),
        "example_links": examples,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
