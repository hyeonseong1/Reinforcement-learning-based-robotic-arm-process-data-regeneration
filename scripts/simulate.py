#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import time
from pathlib import Path

from path_utils import data_path, project_path, resolve_data_file

from bc_robot.data import (
    FeatureSpec,
    annotate_phase,
    apply_action_to_q,
    build_state,
    find_robot_csv_files,
    q_from_row,
    read_robot_csv,
    timestamp_delta,
)
from bc_robot.grouping import group_info_for_csv
from bc_robot.model import make_mlp, make_simba, require_torch
from bc_robot.urdf import actuated_joint_indices, find_cad_urdf, prepare_urdf_for_pybullet
# bc_robot.fql is an optional auxiliary module (Flow Q-Learning); it is only needed for
# FQL policy bundles, which are not part of the main PPO/IRPO comparison. Import lazily so
# simulate.py keeps working for every other policy even if fql.py is absent.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a trained BC policy on a recorded robot trajectory context.")
    parser.add_argument("--data-root", default="Dataset")
    parser.add_argument("--policy", default="outputs/bc_delta/policy.pt")
    parser.add_argument("--csv", default=None, help="Robot-state CSV used as task/context schedule.")
    parser.add_argument("--replay", action="store_true",
                        help="Replay the original CSV joint trajectory as-is (no policy) — "
                             "renders the ground-truth demonstration.")
    parser.add_argument("--backend", default="kinematic", choices=["kinematic", "pybullet"])
    parser.add_argument("--out", default="outputs/bc_delta/rollout.csv")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--fallback-dt", type=float, default=0.1)
    parser.add_argument("--max-step-deg", type=float, default=20.0, help="Safety clamp for one policy step.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--urdf", default=None, help="Optional URDF override for pybullet backend.")
    parser.add_argument("--gui", action="store_true", help="Use PyBullet GUI instead of DIRECT.")
    parser.add_argument("--sim-steps-per-policy-step", type=int, default=12)
    parser.add_argument("--motor-force", type=float, default=500.0)
    parser.add_argument("--sleep", type=float, default=0.0, help="Seconds to sleep after each policy step in GUI mode.")
    parser.add_argument("--video", default=None, help="Optional mp4/gif path rendered from the PyBullet rollout.")
    parser.add_argument("--video-fps", type=int, default=30)
    parser.add_argument("--video-width", type=int, default=960)
    parser.add_argument("--video-height", type=int, default=720)
    parser.add_argument("--video-every", type=int, default=1, help="Capture every N policy steps.")
    parser.add_argument("--camera-distance-scale", type=float, default=3.0, help="Larger values show more of the scene.")
    parser.add_argument("--camera-fov", type=float, default=65.0, help="Camera field of view in degrees.")
    parser.add_argument("--camera-yaw", type=float, default=45.0,
                        help="Camera azimuth in degrees. Add 180 to view from the opposite side "
                             "(useful when the robot is occluded by scene geometry).")
    parser.add_argument("--camera-pitch", type=float, default=-32.0, help="Camera elevation in degrees.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_root = data_path(args.data_root)
    csv_path = resolve_data_file(args.csv, data_root) if args.csv else default_csv(data_root)

    rows = read_robot_csv(csv_path)
    # Phase must be annotated over the FULL demo before any truncation so the
    # phase clock matches training (i / (len-1) of the whole trajectory).
    annotate_phase(rows)
    if args.max_steps is not None:
        rows = rows[: args.max_steps + 1]
    if len(rows) < 2:
        raise SystemExit("The selected CSV must contain at least two rows.")

    if args.replay:
        spec = FeatureSpec()
        rollout_rows, metrics = replay_rollout(rows, spec, fallback_dt=args.fallback_dt)
        metrics["policy"] = "replay (original demonstration)"
    else:
        torch, _ = require_torch()
        device = choose_device(torch, args.device)
        policy_path = project_path(args.policy)
        policy_payload = torch.load(policy_path, map_location=device)
        runtime = load_policy_for_csv(torch, policy_payload, data_root, csv_path, device)
        spec = runtime["spec"]

        rollout_rows, metrics = rollout_kinematic(
            torch,
            runtime["model"],
            runtime["normalizer"],
            rows,
            spec,
            device,
            fallback_dt=args.fallback_dt,
            max_step_rad=math.radians(args.max_step_deg),
        )
        metrics["policy"] = str(policy_path)
        metrics["policy_group_by"] = runtime["group_by"]
        metrics["policy_group_key"] = runtime["group_key"]
        metrics["selected_policy_group_key"] = runtime["selected_group_key"]
        metrics["policy_group_exact_match"] = runtime["group_exact_match"]

    if args.backend == "pybullet":
        run_pybullet(args, csv_path, rollout_rows, spec)

    output_path = project_path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_rollout(output_path, rollout_rows)
    metrics_path = output_path.with_suffix(".metrics.json")
    metrics["csv"] = str(csv_path)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved rollout to {output_path}")
    print(f"Saved metrics to {metrics_path}")
    if not args.replay:
        print(f"teacher-forced next-joint MAE: {metrics['teacher_forced_joint_mae_deg']:.4f} deg")
        print(f"rollout final joint error MAE: {metrics['rollout_final_joint_mae_deg']:.4f} deg")


def default_csv(data_root: Path) -> Path:
    candidates = find_robot_csv_files(data_root, split="Validation") or find_robot_csv_files(data_root, split="Training")
    if not candidates:
        raise SystemExit("No robot CSV found. Pass --csv explicitly.")
    return candidates[0]


def choose_device(torch, requested: str):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def load_policy_model(torch, policy_payload: dict, device):
    if policy_payload.get("policy_type") == "grouped":
        raise ValueError("Grouped policy bundles must be selected with load_policy_for_csv().")

    normalizer = {
        key: torch.tensor(value, dtype=torch.float32, device=device)
        for key, value in policy_payload["normalizer"].items()
    }

    policy_type = policy_payload.get("policy_type", "bc")
    if policy_type == "fql":
        from bc_robot.fql import FQLOneStepActor
        _, nn = require_torch()
        actor = FQLOneStepActor(
            nn,
            policy_payload["input_dim"],
            policy_payload["output_dim"],
            policy_payload["actor_hidden_sizes"],
            policy_payload.get("activation", "gelu"),
            policy_payload.get("actor_layer_norm", False),
        ).to_module().to(device)
        actor.load_state_dict(policy_payload["actor_onestep_state"])
        actor.eval()
        return {
            "policy_type": "fql",
            "actor": actor,
            "action_dim": policy_payload["output_dim"],
            "action_clip": policy_payload.get("action_clip", 5.0),
        }, normalizer

    if policy_payload.get("arch") == "simba":
        model = make_simba(
            policy_payload["input_dim"],
            policy_payload["output_dim"],
            hidden_dim=policy_payload["simba_hidden"],
            num_blocks=policy_payload["simba_blocks"],
            expansion=policy_payload["simba_expansion"],
        ).to(device)
    else:
        model = make_mlp(
            policy_payload["input_dim"],
            policy_payload["output_dim"],
            policy_payload["hidden_sizes"],
            activation=policy_payload.get("activation", "relu"),
        ).to(device)
    model.load_state_dict(policy_payload["model_state"])
    model.eval()
    return model, normalizer


def load_policy_for_csv(
    torch,
    policy_payload: dict,
    data_root: Path,
    csv_path: Path,
    device,
    cache: dict | None = None,
) -> dict:
    if policy_payload.get("policy_type") == "demo_grouped":
        return _load_demo_grouped_policy(torch, policy_payload, csv_path, device, cache)

    if policy_payload.get("policy_type") != "grouped":
        cache_key = "__single__"
        if cache is not None and cache_key in cache:
            return cache[cache_key]
        model, normalizer = load_policy_model(torch, policy_payload, device)
        runtime = {
            "model": model,
            "normalizer": normalizer,
            "spec": FeatureSpec.from_dict(policy_payload["feature_spec"]),
            "group_by": "none",
            "group_key": "all",
            "selected_group_key": "all",
            "group_exact_match": True,
            "group_metadata": {"key": "all", "group_by": "none"},
        }
        if cache is not None:
            cache[cache_key] = runtime
        return runtime

    group_by = policy_payload["group_by"]
    requested = group_info_for_csv(data_root, csv_path, group_by)
    selected_key = requested.key
    exact_match = True
    groups = policy_payload.get("groups", {})
    if selected_key not in groups:
        exact_match = False
        selected_key = policy_payload.get("default_group_key")
        if selected_key not in groups:
            raise KeyError(f"No policy group for {requested.key}, and default group is unavailable.")
        print(f"[warning] No policy group for {requested.key}; using default group {selected_key}.")

    cache_key = f"group::{selected_key}"
    if cache is not None and cache_key in cache:
        runtime = dict(cache[cache_key])
        runtime["group_key"] = requested.key
        runtime["group_exact_match"] = exact_match
        return runtime

    entry = groups[selected_key]
    sub_policy = entry["policy"]
    model, normalizer = load_policy_model(torch, sub_policy, device)
    runtime = {
        "model": model,
        "normalizer": normalizer,
        "spec": FeatureSpec.from_dict(sub_policy["feature_spec"]),
        "group_by": group_by,
        "group_key": requested.key,
        "selected_group_key": selected_key,
        "group_exact_match": exact_match,
        "group_metadata": entry.get("metadata", {}),
    }
    if cache is not None:
        cache[cache_key] = dict(runtime)
    return runtime


def _load_demo_grouped_policy(torch, policy_payload: dict, csv_path: Path, device, cache: dict | None) -> dict:
    """Select the per-demo policy from a train_ppo.py bundle (PPO / IRPO+SimBa).

    These are phase-conditioned tracking policies trained per demonstration; an
    exact demo match reproduces that demo, the default-demo fallback does not
    generalize to unseen demos (held-out track MAE ~54 deg, see result.md).
    """
    demos = policy_payload.get("demos", {})
    requested_key = csv_path.name
    selected_key = requested_key
    exact_match = True
    if selected_key not in demos:
        exact_match = False
        selected_key = policy_payload.get("default_demo")
        if selected_key not in demos:
            raise KeyError(f"No per-demo policy for {requested_key}, and the default demo is unavailable.")
        print(f"[warning] No per-demo policy for {requested_key}; using default demo {selected_key}. "
              "Per-demo tracking policies do not generalize to unseen demos.")

    cache_key = f"demo::{selected_key}"
    if cache is not None and cache_key in cache:
        runtime = dict(cache[cache_key])
        runtime["group_key"] = requested_key
        runtime["group_exact_match"] = exact_match
        return runtime

    sub_policy = demos[selected_key]
    model, normalizer = load_policy_model(torch, sub_policy, device)
    runtime = {
        "model": model,
        "normalizer": normalizer,
        "spec": FeatureSpec.from_dict(sub_policy["feature_spec"]),
        "group_by": "demo",
        "group_key": requested_key,
        "selected_group_key": selected_key,
        "group_exact_match": exact_match,
        "group_metadata": {"key": selected_key, "group_by": "demo",
                           "method": policy_payload.get("method", "ppo")},
    }
    if cache is not None:
        cache[cache_key] = dict(runtime)
    return runtime


def predict_action(torch, model, normalizer: dict, state: list[float], device) -> list[float]:
    with torch.no_grad():
        x = torch.tensor([state], dtype=torch.float32, device=device)
        x = (x - normalizer["x_mean"]) / normalizer["x_std"]
        if isinstance(model, dict) and model.get("policy_type") == "fql":
            from bc_robot.fql import one_step_actor_forward
            noise = torch.zeros((1, model["action_dim"]), dtype=torch.float32, device=device)
            y_norm = one_step_actor_forward(torch, model["actor"], x, noise)
            action_clip = model.get("action_clip", 0.0)
            if action_clip > 0:
                y_norm = y_norm.clamp(-action_clip, action_clip)
        else:
            y_norm = model(x)
        y = y_norm * normalizer["y_std"] + normalizer["y_mean"]
    return y.squeeze(0).detach().cpu().tolist()


def rollout_kinematic(
    torch,
    model,
    normalizer: dict,
    rows: list[dict[str, str]],
    spec: FeatureSpec,
    device,
    fallback_dt: float,
    max_step_rad: float,
) -> tuple[list[dict], dict]:
    q = q_from_row(rows[0], spec)
    rollout_rows: list[dict] = []
    teacher_forced_abs_errors: list[float] = []
    rollout_abs_errors: list[float] = []

    for step, (row, next_row) in enumerate(zip(rows[:-1], rows[1:])):
        dt = timestamp_delta(row, next_row) or fallback_dt
        if dt <= 0:
            dt = fallback_dt

        teacher_state = build_state(row, spec)
        teacher_action = predict_action(torch, model, normalizer, teacher_state, device)
        teacher_action = clamp_action(q_from_row(row, spec), teacher_action, spec, dt, max_step_rad)
        teacher_pred_next_q = apply_action_to_q(q_from_row(row, spec), teacher_action, spec, dt)
        teacher_next_q = q_from_row(next_row, spec)

        state = build_state(row, spec, q_override_rad=q)
        action = predict_action(torch, model, normalizer, state, device)
        action = clamp_action(q, action, spec, dt, max_step_rad)
        q_next = apply_action_to_q(q, action, spec, dt)

        teacher_error_deg = mean_abs_deg(vector_diff(teacher_pred_next_q, teacher_next_q))
        rollout_error_deg = mean_abs_deg(vector_diff(q_next, teacher_next_q))
        teacher_forced_abs_errors.append(teacher_error_deg)
        rollout_abs_errors.append(rollout_error_deg)

        record = {
            "step": step,
            "timestamp": row.get("timestamp", ""),
            "current_task": row.get("current_task", ""),
            "target_task": (next_row.get("current_task") or "").strip(),
            "waypoint": (next_row.get("waypoint") or "").strip(),
            "dt": dt,
            "teacher_forced_joint_mae_deg": teacher_error_deg,
            "rollout_joint_mae_deg": rollout_error_deg,
        }
        for i in range(6):
            record[f"pred_joint{i + 1}_rad"] = q_next[i]
            record[f"teacher_joint{i + 1}_rad"] = teacher_next_q[i]
            record[f"pred_joint{i + 1}_deg"] = math.degrees(q_next[i])
            record[f"teacher_joint{i + 1}_deg"] = math.degrees(teacher_next_q[i])
        rollout_rows.append(record)
        q = q_next

    metrics = {
        "num_steps": len(rollout_rows),
        "teacher_forced_joint_mae_deg": safe_mean(teacher_forced_abs_errors),
        "rollout_joint_mae_deg": safe_mean(rollout_abs_errors),
        "rollout_final_joint_mae_deg": rollout_abs_errors[-1] if rollout_abs_errors else 0.0,
    }
    return rollout_rows, metrics


def replay_rollout(
    rows: list[dict[str, str]],
    spec: FeatureSpec,
    fallback_dt: float,
) -> tuple[list[dict], dict]:
    """Ground-truth playback: emit the original CSV joint trajectory in the same
    record layout as rollout_kinematic so run_pybullet/write_rollout work unchanged."""
    rollout_rows: list[dict] = []
    for step, (row, next_row) in enumerate(zip(rows[:-1], rows[1:])):
        dt = timestamp_delta(row, next_row) or fallback_dt
        if dt <= 0:
            dt = fallback_dt
        q_next = q_from_row(next_row, spec)
        record = {
            "step": step,
            "timestamp": row.get("timestamp", ""),
            "current_task": row.get("current_task", ""),
            "target_task": (next_row.get("current_task") or "").strip(),
            "waypoint": (next_row.get("waypoint") or "").strip(),
            "dt": dt,
            "teacher_forced_joint_mae_deg": 0.0,
            "rollout_joint_mae_deg": 0.0,
        }
        for i in range(6):
            record[f"pred_joint{i + 1}_rad"] = q_next[i]
            record[f"teacher_joint{i + 1}_rad"] = q_next[i]
            record[f"pred_joint{i + 1}_deg"] = math.degrees(q_next[i])
            record[f"teacher_joint{i + 1}_deg"] = math.degrees(q_next[i])
        rollout_rows.append(record)

    metrics = {
        "num_steps": len(rollout_rows),
        "mode": "replay",
        "teacher_forced_joint_mae_deg": 0.0,
        "rollout_joint_mae_deg": 0.0,
        "rollout_final_joint_mae_deg": 0.0,
    }
    return rollout_rows, metrics


def clamp_action(q: list[float], action: list[float], spec: FeatureSpec, dt: float, max_step_rad: float) -> list[float]:
    if max_step_rad <= 0:
        return action
    if spec.action_mode == "delta_joint":
        return [_clamp(value, -max_step_rad, max_step_rad) for value in action]
    if spec.action_mode == "joint_velocity":
        max_velocity = max_step_rad / max(dt, 1e-6)
        return [_clamp(value, -max_velocity, max_velocity) for value in action]

    target = []
    for current, next_value in zip(q, action):
        target.append(current + _clamp(next_value - current, -max_step_rad, max_step_rad))
    return target


def run_pybullet(args: argparse.Namespace, csv_path: Path, rollout_rows: list[dict], spec: FeatureSpec) -> None:
    try:
        import pybullet as p
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "PyBullet is required for --backend pybullet. "
            "Install dependencies with: pip install -r requirements-bc.txt"
        ) from exc
    except ImportError as exc:
        raise SystemExit(
            "PyBullet could not import one of its binary dependencies. "
            "In this project that usually means NumPy is missing or broken. "
            "Run: pip install -r requirements-bc.txt"
        ) from exc

    data_root = data_path(args.data_root)
    output_path = project_path(args.out)
    urdf_path = resolve_data_file(args.urdf, data_root) if args.urdf else find_cad_urdf(data_root, csv_path)
    if urdf_path is None:
        raise SystemExit("Could not infer a matching CAD URDF. Pass --urdf explicitly.")

    prepared = prepare_urdf_for_pybullet(urdf_path, data_root, output_path.parent / "prepared_urdf")
    connection = p.GUI if args.gui else p.DIRECT
    p.connect(connection)
    writer = None
    try:
        p.setGravity(0, 0, -9.81)
        body = p.loadURDF(str(prepared), useFixedBase=True, flags=p.URDF_USE_INERTIA_FROM_FILE)
        joint_indices = actuated_joint_indices(p, body)
        if len(joint_indices) < 6:
            raise SystemExit(f"URDF has fewer than 6 actuated joints: {prepared}")
        view_matrix, projection_matrix = make_camera(
            p,
            body,
            args.video_width,
            args.video_height,
            args.camera_distance_scale,
            args.camera_fov,
            args.camera_yaw,
            args.camera_pitch,
        )
        if args.video:
            writer = make_video_writer(str(project_path(args.video)), args.video_fps)

        first_q = [float(rollout_rows[0][f"pred_joint{i}_rad"]) for i in range(1, 7)]
        for joint_index, q_value in zip(joint_indices, first_q):
            p.resetJointState(body, joint_index, q_value)

        for step_index, record in enumerate(rollout_rows):
            target_q = [float(record[f"pred_joint{i}_rad"]) for i in range(1, 7)]
            p.setJointMotorControlArray(
                body,
                joint_indices,
                p.POSITION_CONTROL,
                targetPositions=target_q,
                forces=[args.motor_force] * 6,
            )
            for _ in range(args.sim_steps_per_policy_step):
                p.stepSimulation()
            if writer is not None and step_index % max(1, args.video_every) == 0:
                writer.append_data(render_frame(p, args.video_width, args.video_height, view_matrix, projection_matrix))
            if args.gui and args.sleep > 0:
                time.sleep(args.sleep)
    finally:
        if writer is not None:
            writer.close()
        p.disconnect()
    if args.video:
        print(f"Saved video to {project_path(args.video)}")


def make_video_writer(path: str, fps: int):
    try:
        import imageio.v2 as imageio
    except ModuleNotFoundError:
        try:
            return OpenCVVideoWriter(path, fps)
        except SystemExit:
            return FFmpegVideoWriter(path, fps)
    video_path = Path(path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    return imageio.get_writer(str(video_path), fps=fps)


class OpenCVVideoWriter:
    def __init__(self, path: str, fps: int) -> None:
        try:
            import cv2
        except ModuleNotFoundError as exc:
            raise SystemExit(
                "Video export requires imageio or opencv-python. "
                "Install one of them, for example: pip install imageio imageio-ffmpeg"
            ) from exc
        self.cv2 = cv2
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        suffix = self.path.suffix.lower()
        fourcc_name = "mp4v" if suffix == ".mp4" else "MJPG"
        self.fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
        self.fps = fps
        self.writer = None

    def append_data(self, frame) -> None:
        if self.writer is None:
            height, width = frame.shape[:2]
            self.writer = self.cv2.VideoWriter(str(self.path), self.fourcc, self.fps, (width, height))
            if not self.writer.isOpened():
                raise SystemExit(f"Could not open video writer for {self.path}")
        self.writer.write(self.cv2.cvtColor(frame, self.cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()


class FFmpegVideoWriter:
    def __init__(self, path: str, fps: int) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            for candidate in ("/home/hs/anaconda3/bin/ffmpeg", "/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
                if Path(candidate).exists():
                    ffmpeg = candidate
                    break
        if ffmpeg is None:
            raise SystemExit(
                "Video export requires imageio, opencv-python, or ffmpeg on PATH. "
                "Install one of them, for example: pip install imageio imageio-ffmpeg"
            )
        self.ffmpeg = ffmpeg
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.process = None

    def append_data(self, frame) -> None:
        if self.process is None:
            height, width = frame.shape[:2]
            cmd = [
                self.ffmpeg,
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(self.fps),
                "-i",
                "-",
                "-an",
                "-vcodec",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(self.path),
            ]
            self.process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.process.stdin.write(frame.tobytes())

    def close(self) -> None:
        if self.process is None:
            return
        assert self.process.stdin is not None
        self.process.stdin.close()
        stderr = self.process.stderr.read().decode("utf-8", errors="replace") if self.process.stderr else ""
        code = self.process.wait()
        if code != 0:
            raise SystemExit(f"ffmpeg failed while writing {self.path}:\n{stderr[-2000:]}")


def make_camera(p, body: int, width: int, height: int, distance_scale: float, fov: float,
                yaw: float = 45.0, pitch: float = -32.0):
    lower, upper = p.getAABB(body)
    center = [(lo + hi) * 0.5 for lo, hi in zip(lower, upper)]
    extent = max(max(hi - lo for lo, hi in zip(lower, upper)), 1.0)
    distance = max(3.5, extent * max(distance_scale, 0.1))
    view_matrix = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=center,
        distance=distance,
        yaw=yaw,
        pitch=pitch,
        roll=0.0,
        upAxisIndex=2,
    )
    projection_matrix = p.computeProjectionMatrixFOV(
        fov=fov,
        aspect=float(width) / float(height),
        nearVal=0.01,
        farVal=max(50.0, distance + extent * 6.0),
    )
    return view_matrix, projection_matrix


def render_frame(p, width: int, height: int, view_matrix, projection_matrix):
    try:
        import numpy as np
    except ModuleNotFoundError as exc:
        raise SystemExit("Video export requires numpy.") from exc
    _, _, rgba, _, _ = p.getCameraImage(
        width,
        height,
        viewMatrix=view_matrix,
        projectionMatrix=projection_matrix,
        renderer=p.ER_TINY_RENDERER,
    )
    frame = np.reshape(rgba, (height, width, 4))[:, :, :3]
    return frame.astype(np.uint8)


def write_rollout(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def vector_diff(left: list[float], right: list[float]) -> list[float]:
    return [a - b for a, b in zip(left, right)]


def mean_abs_deg(values_rad: list[float]) -> float:
    return safe_mean([abs(math.degrees(value)) for value in values_rad])


def safe_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


if __name__ == "__main__":
    main()
