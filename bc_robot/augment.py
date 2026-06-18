"""PID-based trajectory augmentation for scarce per-group robot data.

Fine-grained grouping (process x robot) leaves only a handful of demonstration
trajectories per group, which is too little for behavior cloning. This module
synthesizes extra trajectories with a joint-space PID controller: starting from a
slightly perturbed initial pose, the controller tracks the demonstration as a
moving set-point and is logged back into the same CSV-row format. The perturbed
start makes the policy see "off the demonstration" states paired with corrective
actions that return to it, which both grows the dataset and counters the
compounding closed-loop error that plain BC suffers from.

Only 6-axis robots are handled (six joints), matching the rest of the project.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from bc_robot.data import (
    EE_POSITION_COLUMNS,
    EE_ROTATION_COLUMNS,
    JOINT_ACCEL_COLUMNS,
    JOINT_ANGLE_COLUMNS,
    JOINT_TORQUE_COLUMNS,
    JOINT_VELOCITY_COLUMNS,
    FeatureSpec,
    TransitionArrays,
    q_from_row,
    read_robot_csv,
    transitions_from_rows,
)

NUM_JOINTS = 6


@dataclass(frozen=True)
class PIDGains:
    kp: float = 0.6
    ki: float = 0.0
    kd: float = 0.05


class JointPID:
    """Per-joint PID producing a joint-position delta toward the set-point."""

    def __init__(self, gains: PIDGains, num_joints: int = NUM_JOINTS) -> None:
        self.gains = gains
        self.num_joints = num_joints
        self.reset()

    def reset(self) -> None:
        self._integral = [0.0] * self.num_joints
        self._prev_error = [0.0] * self.num_joints

    def step(self, error: list[float], dt: float) -> list[float]:
        dt = dt if dt > 0 else 1e-3
        control = []
        for j in range(self.num_joints):
            self._integral[j] += error[j] * dt
            derivative = (error[j] - self._prev_error[j]) / dt
            control.append(
                self.gains.kp * error[j]
                + self.gains.ki * self._integral[j]
                + self.gains.kd * derivative
            )
            self._prev_error[j] = error[j]
        return control


def pid_augment_rows(
    reference_rows: list[dict[str, str]],
    spec: FeatureSpec,
    gains: PIDGains,
    init_noise_deg: float,
    setpoint_jitter_deg: float,
    max_step_deg: float,
    rng: random.Random,
    fallback_dt: float,
) -> list[dict[str, str]]:
    """Simulate one perturbed PID rollout that tracks the demonstration poses."""
    ref_q = [q_from_row(row, spec) for row in reference_rows]  # radians
    init_noise = math.radians(init_noise_deg)
    jitter = math.radians(setpoint_jitter_deg)
    max_step = math.radians(max_step_deg) if max_step_deg > 0 else float("inf")

    pid = JointPID(gains)
    q = [ref_q[0][j] + rng.gauss(0.0, init_noise) for j in range(NUM_JOINTS)]
    prev_q: list[float] | None = None
    prev_vel: list[float] | None = None

    rows: list[dict[str, str]] = []
    for t, ref_row in enumerate(reference_rows):
        dt = _row_dt(reference_rows, t, fallback_dt)
        velocity = [0.0] * NUM_JOINTS if prev_q is None else [(q[j] - prev_q[j]) / dt for j in range(NUM_JOINTS)]
        accel = [0.0] * NUM_JOINTS if prev_vel is None else [(velocity[j] - prev_vel[j]) / dt for j in range(NUM_JOINTS)]
        rows.append(_synth_row(q, velocity, accel, ref_row, spec))

        target = ref_q[t]
        if jitter > 0:
            target = [target[j] + rng.gauss(0.0, jitter) for j in range(NUM_JOINTS)]
        control = pid.step([target[j] - q[j] for j in range(NUM_JOINTS)], dt)
        control = [_clamp(c, -max_step, max_step) for c in control]

        prev_q = q
        prev_vel = velocity
        q = [q[j] + control[j] for j in range(NUM_JOINTS)]

    return rows


def build_augmented_transitions(
    csv_files: list,
    spec: FeatureSpec,
    num_aug: int,
    gains: PIDGains,
    init_noise_deg: float,
    setpoint_jitter_deg: float,
    max_step_deg: float,
    fallback_dt: float,
    seed: int,
    max_rows_per_file: int | None = None,
) -> TransitionArrays:
    states: list[list[float]] = []
    actions: list[list[float]] = []
    sources: list[str] = []
    skipped = 0
    if num_aug <= 0:
        return TransitionArrays(states, actions, sources, skipped)

    rng = random.Random(seed)
    for path in csv_files:
        rows = read_robot_csv(path, max_rows=max_rows_per_file)
        if len(rows) < 2:
            continue
        for k in range(num_aug):
            aug_rows = pid_augment_rows(
                rows,
                spec,
                gains,
                init_noise_deg,
                setpoint_jitter_deg,
                max_step_deg,
                rng,
                fallback_dt,
            )
            s, a, src, sk = transitions_from_rows(aug_rows, spec, f"{path}#pid_aug{k}", fallback_dt=fallback_dt)
            states.extend(s)
            actions.extend(a)
            sources.extend(src)
            skipped += sk

    return TransitionArrays(states=states, actions=actions, source_files=sources, skipped_rows=skipped)


def _synth_row(
    q_rad: list[float],
    vel_rad_s: list[float],
    accel_rad_s2: list[float],
    ref_row: dict[str, str],
    spec: FeatureSpec,
) -> dict[str, str]:
    row: dict[str, str] = {}
    for column, value in zip(JOINT_ANGLE_COLUMNS, q_rad):
        row[column] = _fmt_angle(value, spec)
    for column, value in zip(JOINT_VELOCITY_COLUMNS, vel_rad_s):
        row[column] = _fmt_angle(value, spec)
    for column in JOINT_TORQUE_COLUMNS:
        row[column] = "0.0"
    for column, value in zip(JOINT_ACCEL_COLUMNS, accel_rad_s2):
        row[column] = _fmt_angle(value, spec)
    # End-effector pose is copied from the matching demonstration step; perturbations
    # are small and converge, and the project provides no guaranteed FK to recompute it.
    for column in EE_POSITION_COLUMNS + EE_ROTATION_COLUMNS:
        row[column] = ref_row.get(column, "")
    row["timestamp"] = ref_row.get("timestamp", "")
    row["current_task"] = ref_row.get("current_task", "")
    row["waypoint"] = ref_row.get("waypoint", "")
    row["description"] = ref_row.get("description", "")
    return row


def _fmt_angle(value_rad: float, spec: FeatureSpec) -> str:
    if spec.angle_unit == "degrees":
        return repr(math.degrees(value_rad))
    return repr(value_rad)


def _row_dt(rows: list[dict[str, str]], index: int, fallback_dt: float) -> float:
    from bc_robot.data import timestamp_delta

    if index + 1 < len(rows):
        dt = timestamp_delta(rows[index], rows[index + 1])
    elif index > 0:
        dt = timestamp_delta(rows[index - 1], rows[index])
    else:
        dt = None
    if dt is None or dt <= 0:
        return fallback_dt
    return dt


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))
