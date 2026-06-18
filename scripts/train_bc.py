#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from path_utils import data_path, project_path

from bc_robot.augment import PIDGains, build_augmented_transitions
from bc_robot.data import (
    FeatureSpec,
    TransitionArrays,
    action_names,
    build_transitions,
    collect_task_vocab,
    find_robot_csv_files,
    state_names,
)
from bc_robot.grouping import GROUP_BY_CHOICES, filter_six_axis_files, group_files_by, group_metadata_for_files
from bc_robot.model import make_mlp, parse_hidden_sizes, require_torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a behavior cloning policy from robot teaching CSVs.")
    parser.add_argument("--data-root", default="Dataset", help="Dataset root containing Training/ and Validation/.")
    parser.add_argument("--output-dir", default="outputs/bc_delta", help="Directory for policy and metrics.")
    parser.add_argument("--action-mode", default="delta_joint", choices=["delta_joint", "next_joint", "joint_velocity"])
    parser.add_argument("--angle-unit", default="degrees", choices=["degrees", "radians"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden-sizes", default="256,256,128")
    parser.add_argument("--activation", default="relu", choices=["relu", "gelu", "tanh"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0.")
    parser.add_argument("--max-train-files", type=int, default=None)
    parser.add_argument("--max-val-files", type=int, default=None)
    parser.add_argument("--max-rows-per-file", type=int, default=None)
    parser.add_argument("--fallback-dt", type=float, default=0.1)
    parser.add_argument(
        "--group-by",
        default="process_robot",
        choices=GROUP_BY_CHOICES,
        help="Train separate policies per process and robot (default), or "
            "by process only, robot only, or a single combined policy ('none').",
    )
    parser.add_argument(
        "--require-val-groups",
        action="store_true",
        help="For grouped training, keep only groups that also exist in the validation split.",
    )
    parser.add_argument(
        "--no-six-axis-only",
        dest="six_axis_only",
        action="store_false",
        help="Keep all robots. By default only 6-axis robots are used.",
    )
    parser.set_defaults(six_axis_only=True)
    parser.add_argument(
        "--augment-pid",
        type=int,
        default=4,
        help="PID-augmented trajectories generated per training file (0 disables). "
        "Counters data scarcity in fine-grained groups.",
    )
    parser.add_argument(
        "--pid-only",
        action="store_true",
        help="Train only on PID-generated trajectories; original demos are used only as PID set-points.",
    )
    parser.add_argument("--augment-init-noise-deg", type=float, default=3.0, help="Stddev of initial joint perturbation.")
    parser.add_argument("--augment-setpoint-jitter-deg", type=float, default=0.0, help="Stddev of per-step set-point jitter.")
    parser.add_argument("--augment-kp", type=float, default=0.6, help="PID proportional gain for augmentation.")
    parser.add_argument("--augment-ki", type=float, default=0.0, help="PID integral gain for augmentation.")
    parser.add_argument("--augment-kd", type=float, default=0.05, help="PID derivative gain for augmentation.")
    parser.add_argument("--augment-max-step-deg", type=float, default=20.0, help="Per-step joint delta clamp for augmentation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch, _ = require_torch()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_root = data_path(args.data_root)
    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_files = find_robot_csv_files(data_root, split="Training")
    val_files = find_robot_csv_files(data_root, split="Validation")
    if args.six_axis_only:
        before = len(train_files) + len(val_files)
        train_files = filter_six_axis_files(data_root, train_files)
        val_files = filter_six_axis_files(data_root, val_files)
        dropped = before - len(train_files) - len(val_files)
        print(f"6-axis filter: kept {len(train_files)} train / {len(val_files)} val files, dropped {dropped} non-6-axis.")
    if args.max_train_files:
        train_files = train_files[: args.max_train_files]
    if args.max_val_files:
        val_files = val_files[: args.max_val_files]
    if not train_files:
        raise SystemExit("No training CSV files found under Training/01.원천데이터.")
    if not val_files:
        raise SystemExit("No validation CSV files found under Validation/01.원천데이터.")
    if args.require_val_groups and args.group_by != "none":
        val_keys = set(group_files_by(data_root, val_files, args.group_by))
        train_groups = group_files_by(data_root, train_files, args.group_by)
        matched_keys = sorted(set(train_groups) & val_keys)
        before = len(train_files)
        train_files = [path for key in matched_keys for path in train_groups[key]]
        print(
            f"validation-group filter: kept {len(train_files)} / {before} training files "
            f"across {len(matched_keys)} train+validation groups."
        )
        if not train_files:
            raise SystemExit("No training files remain after --require-val-groups.")

    if args.group_by == "none":
        train_bc_group(
            torch,
            args,
            train_files,
            val_files,
            output_dir,
            group_key="all",
            group_metadata={"key": "all", "group_by": "none"},
            save_policy_path=output_dir / "policy.pt",
        )
        print(f"Saved best policy to {output_dir / 'policy.pt'}")
        return

    train_grouped_bc(torch, args, data_root, train_files, val_files, output_dir)


def train_grouped_bc(torch, args: argparse.Namespace, data_root: Path, train_files: list[Path], val_files: list[Path], output_dir: Path) -> None:
    train_groups = group_files_by(data_root, train_files, args.group_by)
    val_groups = group_files_by(data_root, val_files, args.group_by)
    metadata = group_metadata_for_files(data_root, args.group_by, train_files + val_files)
    default_group_key = max(train_groups, key=lambda key: len(train_groups[key]))

    grouped_payload = {
        "policy_type": "grouped",
        "base_policy_type": "bc",
        "group_by": args.group_by,
        "default_group_key": default_group_key,
        "groups": {},
        "training_args": vars(args),
    }
    grouped_metrics = {
        "policy_type": "grouped",
        "base_policy_type": "bc",
        "group_by": args.group_by,
        "default_group_key": default_group_key,
        "num_groups": 0,
        "groups": {},
        "val_only_groups": sorted(set(val_groups) - set(train_groups)),
    }
    feature_specs = {
        "policy_type": "grouped",
        "group_by": args.group_by,
        "groups": {},
    }

    for index, key in enumerate(sorted(train_groups), 1):
        group_train_files = train_groups[key]
        group_val_files = val_groups.get(key) or group_train_files
        used_train_as_val = key not in val_groups
        group_dir = output_dir / "groups" / key
        meta = metadata.get(key, {"key": key, "group_by": args.group_by})
        print("")
        print(
            f"[group {index}/{len(train_groups)}] {key}: "
            f"train_files={len(group_train_files)} val_files={len(group_val_files)}"
        )
        if used_train_as_val:
            print(f"[warning] No validation files for {key}; using training files for validation metrics.")

        result = train_bc_group(
            torch,
            args,
            group_train_files,
            group_val_files,
            group_dir,
            group_key=key,
            group_metadata=meta,
            save_policy_path=group_dir / "policy.pt",
        )
        result["metrics"]["used_train_as_val"] = used_train_as_val
        result["metrics"]["group_metadata"] = meta
        (group_dir / "metrics.json").write_text(json.dumps(result["metrics"], ensure_ascii=False, indent=2), encoding="utf-8")

        grouped_payload["groups"][key] = {
            "metadata": meta,
            "policy": result["policy"],
        }
        grouped_metrics["groups"][key] = result["metrics"]
        feature_specs["groups"][key] = result["policy"]["feature_spec"]

    grouped_metrics["num_groups"] = len(grouped_payload["groups"])
    if not grouped_payload["groups"]:
        raise SystemExit("No grouped policies were trained.")

    torch.save(grouped_payload, output_dir / "policy.pt")
    (output_dir / "metrics.json").write_text(json.dumps(grouped_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "feature_spec.json").write_text(json.dumps(feature_specs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved grouped BC policy bundle to {output_dir / 'policy.pt'}")


def train_bc_group(
    torch,
    args: argparse.Namespace,
    train_files: list[Path],
    val_files: list[Path],
    output_dir: Path,
    group_key: str,
    group_metadata: dict,
    save_policy_path: Path | None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    task_vocab = collect_task_vocab(train_files + val_files, max_rows_per_file=args.max_rows_per_file)
    spec = FeatureSpec(
        action_mode=args.action_mode,
        angle_unit=args.angle_unit,
        task_vocab=task_vocab,
    )

    print(f"Loading transitions from {len(train_files)} train files and {len(val_files)} validation files...")
    train = build_transitions(
        train_files,
        spec,
        max_rows_per_file=args.max_rows_per_file,
        fallback_dt=args.fallback_dt,
    )
    val = build_transitions(
        val_files,
        spec,
        max_rows_per_file=args.max_rows_per_file,
        fallback_dt=args.fallback_dt,
    )

    num_real_train = train.num_transitions
    num_augmented = 0
    if args.pid_only and args.augment_pid <= 0:
        raise SystemExit("--pid-only requires --augment-pid > 0.")
    if args.augment_pid > 0:
        aug = build_augmented_transitions(
            train_files,
            spec,
            num_aug=args.augment_pid,
            gains=PIDGains(kp=args.augment_kp, ki=args.augment_ki, kd=args.augment_kd),
            init_noise_deg=args.augment_init_noise_deg,
            setpoint_jitter_deg=args.augment_setpoint_jitter_deg,
            max_step_deg=args.augment_max_step_deg,
            fallback_dt=args.fallback_dt,
            seed=args.seed,
            max_rows_per_file=args.max_rows_per_file,
        )
        num_augmented = aug.num_transitions
        if args.pid_only:
            train = aug
            print(
                f"PID-only training: using {num_augmented} PID-generated transitions "
                f"({args.augment_pid}/file); {num_real_train} real transitions used only as set-points."
            )
        else:
            train = TransitionArrays(
                states=train.states + aug.states,
                actions=train.actions + aug.actions,
                source_files=train.source_files + aug.source_files,
                skipped_rows=train.skipped_rows + aug.skipped_rows,
            )
            print(f"PID augmentation: +{num_augmented} transitions ({args.augment_pid}/file) on top of {num_real_train} real.")

    if train.num_transitions == 0 or val.num_transitions == 0:
        raise SystemExit("No valid transitions were built from CSV files.")

    device = choose_device(torch, args.device)
    x_train = torch.tensor(train.states, dtype=torch.float32)
    y_train = torch.tensor(train.actions, dtype=torch.float32)
    x_val = torch.tensor(val.states, dtype=torch.float32)
    y_val = torch.tensor(val.actions, dtype=torch.float32)

    x_mean = x_train.mean(dim=0)
    x_std = x_train.std(dim=0, unbiased=False).clamp_min(1e-6)
    y_mean = y_train.mean(dim=0)
    y_std = y_train.std(dim=0, unbiased=False).clamp_min(1e-6)

    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_train, y_train),
        batch_size=args.batch_size,
        shuffle=True,
    )

    hidden_sizes = parse_hidden_sizes(args.hidden_sizes)
    model = make_mlp(x_train.shape[1], y_train.shape[1], hidden_sizes, activation=args.activation).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.MSELoss()

    best_val_loss = float("inf")
    best_epoch = 0
    best_payload = None
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            xb = normalize(xb, x_mean.to(device), x_std.to(device))
            yb = normalize(yb, y_mean.to(device), y_std.to(device))

            pred = model(xb)
            loss = loss_fn(pred, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            batch_size = xb.shape[0]
            train_loss_sum += float(loss.detach().cpu()) * batch_size
            seen += batch_size

        train_loss = train_loss_sum / max(seen, 1)
        val_metrics = evaluate(torch, model, x_val, y_val, x_mean, x_std, y_mean, y_std, device, args.action_mode)
        row = {"epoch": epoch, "train_loss": train_loss, **val_metrics}
        history.append(row)
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.6f} "
            f"val_mse={val_metrics['val_mse']:.6f} val_joint_mae_deg={val_metrics['val_joint_mae_deg']:.4f}"
        )

        if val_metrics["val_mse"] < best_val_loss:
            best_val_loss = val_metrics["val_mse"]
            best_epoch = epoch
            best_payload = build_policy_payload(
                model,
                spec,
                hidden_sizes,
                args.activation,
                x_mean,
                x_std,
                y_mean,
                y_std,
                state_names(spec),
                action_names(spec),
            )
            if save_policy_path is not None:
                torch.save(best_payload, save_policy_path)

    if best_payload is None:
        raise SystemExit(f"No best policy was selected for group {group_key}.")

    metrics = {
        "group_key": group_key,
        "group_metadata": group_metadata,
        "best_epoch": best_epoch,
        "best_val_mse": best_val_loss,
        "num_train_files": len(train_files),
        "num_val_files": len(val_files),
        "num_train_transitions": train.num_transitions,
        "train_data_source": "pid_only" if args.pid_only else "real_plus_pid" if args.augment_pid > 0 else "real_only",
        "num_real_train_transitions": num_real_train,
        "num_augmented_train_transitions": num_augmented,
        "num_val_transitions": val.num_transitions,
        "skipped_train_rows": train.skipped_rows,
        "skipped_val_rows": val.skipped_rows,
        "state_dim": len(train.states[0]),
        "action_dim": len(train.actions[0]),
        "history": history,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "feature_spec.json").write_text(json.dumps(spec.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return {"policy": best_payload, "metrics": metrics}


def choose_device(torch, requested: str):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def normalize(tensor, mean, std):
    return (tensor - mean) / std


def denormalize(tensor, mean, std):
    return tensor * std + mean


def evaluate(torch, model, x, y, x_mean, x_std, y_mean, y_std, device, action_mode: str) -> dict:
    model.eval()
    with torch.no_grad():
        x_device = normalize(x.to(device), x_mean.to(device), x_std.to(device))
        pred_norm = model(x_device)
        pred = denormalize(pred_norm.cpu(), y_mean, y_std)
        diff = pred - y
        mse = torch.mean(diff * diff).item()
        mae = torch.mean(torch.abs(diff)).item()
        joint_mae_deg = math_degrees(mae)
        if action_mode == "joint_velocity":
            joint_mae_deg = math_degrees(mae)
    return {"val_mse": mse, "val_mae": mae, "val_joint_mae_deg": joint_mae_deg}


def math_degrees(value: float) -> float:
    return value * 180.0 / 3.141592653589793


def build_policy_payload(
    model,
    spec: FeatureSpec,
    hidden_sizes: list[int],
    activation: str,
    x_mean,
    x_std,
    y_mean,
    y_std,
    state_name_list: list[str],
    action_name_list: list[str],
) -> dict:
    return {
        "policy_type": "bc",
        "model_state": model.state_dict(),
        "input_dim": len(state_name_list),
        "output_dim": len(action_name_list),
        "hidden_sizes": hidden_sizes,
        "activation": activation,
        "feature_spec": spec.to_dict(),
        "state_names": state_name_list,
        "action_names": action_name_list,
        "normalizer": {
            "x_mean": x_mean.tolist(),
            "x_std": x_std.tolist(),
            "y_mean": y_mean.tolist(),
            "y_std": y_std.tolist(),
        },
    }


if __name__ == "__main__":
    main()
