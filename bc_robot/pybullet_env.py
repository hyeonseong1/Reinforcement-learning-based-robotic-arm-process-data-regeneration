"""A real PyBullet physics environment for one robot scene / demonstration.

Loads the scene URDF (robot + obstacles) that matches a robot-state CSV, steps a
6-axis arm under position control, and exposes observations in the same column
layout the CSV uses so the BC policy and feature pipeline work unchanged. Used as
the *online* environment for IRPO: the policy is rolled out (with exploration
noise) in real physics, rewarded by goal tracking and penalized for collisions,
and the resulting trajectories feed demonstration boosting.
"""
from __future__ import annotations

import importlib
import math
from pathlib import Path

from bc_robot.data import (
    EE_POSITION_COLUMNS,
    EE_ROTATION_COLUMNS,
    JOINT_ACCEL_COLUMNS,
    JOINT_ANGLE_COLUMNS,
    JOINT_TORQUE_COLUMNS,
    JOINT_VELOCITY_COLUMNS,
    FeatureSpec,
    q_from_row,
)
from bc_robot.safety import (
    collision_link_sets,
    has_scene_collision,
    read_joint_limits,
    suppress_native_output,
    violates_joint_limits,
)
from bc_robot.urdf import actuated_joint_indices, find_cad_urdf, prepare_urdf_for_pybullet

NUM_JOINTS = 6


class RobotSceneEnv:
    def __init__(
        self,
        data_root: str | Path,
        csv_path: str | Path,
        reference_rows: list[dict],
        spec: FeatureSpec,
        prepared_dir: str | Path,
        substeps: int = 12,
        motor_force: float = 500.0,
        max_step_deg: float = 20.0,
    ) -> None:
        self.spec = spec
        self.reference_rows = reference_rows
        self.ref_q = [q_from_row(r, spec) for r in reference_rows]
        self.horizon = len(reference_rows)
        self.substeps = substeps
        self.motor_force = motor_force
        self.max_step = math.radians(max_step_deg)

        urdf = find_cad_urdf(data_root, csv_path)
        if urdf is None:
            raise FileNotFoundError(f"No CAD URDF for {Path(csv_path).name}")
        prepared = prepare_urdf_for_pybullet(urdf, data_root, prepared_dir)

        self.p = importlib.import_module("pybullet")
        with suppress_native_output():
            self.client = self.p.connect(self.p.DIRECT)
            self.p.setGravity(0, 0, -9.81)
            flags = self.p.URDF_USE_INERTIA_FROM_FILE | self.p.URDF_USE_SELF_COLLISION
            self.body = self.p.loadURDF(str(prepared), useFixedBase=True, flags=flags)
        self.joints = actuated_joint_indices(self.p, self.body)[:NUM_JOINTS]
        if len(self.joints) < NUM_JOINTS:
            self.close()
            raise FileNotFoundError(f"URDF has <6 actuated joints: {prepared}")
        self.limits = read_joint_limits(self.p, self.body, self.joints)
        self.robot_links, self.scene_links = collision_link_sets(self.p, self.body, self.joints)
        self.ee_link = self._find_ee_link()
        self._t = 0
        self._prev_q = None
        self._prev_vel = None

    # ------------------------------------------------------------------ control
    def reset(self, start_q: list[float], t0: int = 0) -> dict:
        """Reset to start_q at reference index t0 (t0 > 0 = reference state initialization)."""
        for idx, qv in zip(self.joints, start_q):
            self.p.resetJointState(self.body, idx, qv)
        self._t = max(0, min(int(t0), self.horizon - 1))
        self._prev_q = None
        self._prev_vel = None
        return self._observe()

    def step(self, action: list[float], compute_collision: bool = True):
        """Kinematic + collision step. Action semantics follow ``spec.action_mode``:
        ``delta_joint`` = per-joint position delta (rad), ``next_joint`` = absolute
        target joint position (rad, tracked like a rate-limited PD set-point).

        The arm is advanced kinematically (the dataset URDFs carry no inertial data,
        so full rigid-body dynamics are not meaningful), while PyBullet supplies real
        scene collision detection and forward kinematics from the loaded assets.
        Set ``compute_collision=False`` to skip the costly collision query during
        training rollouts where it is not part of the reward. Returns
        (obs, reward, done, info).
        """
        q = self._joint_positions()
        if self.spec.action_mode == "next_joint":
            action = [action[j] - q[j] for j in range(NUM_JOINTS)]
        q_new = []
        for j in range(NUM_JOINTS):
            delta = max(-self.max_step, min(self.max_step, action[j]))
            value = q[j] + delta
            limit = self.limits[j]
            if limit is not None:
                value = max(limit[0], min(limit[1], value))
            q_new.append(value)
        for idx, qv in zip(self.joints, q_new):
            self.p.resetJointState(self.body, idx, qv)
        self._t += 1

        if compute_collision:
            self.p.performCollisionDetection()
            collision = float(has_scene_collision(self.p, self.body, self.robot_links, self.scene_links))
        else:
            collision = 0.0
        joint_limit = float(violates_joint_limits(q_new, self.limits))
        t_ref = min(self._t, self.horizon - 1)
        track_err = _mean_abs_deg(q_new, self.ref_q[t_ref])
        reward = -track_err - 5.0 * collision - 1.0 * joint_limit

        obs = self._observe()
        done = self._t >= self.horizon - 1
        info = {"track_err_deg": track_err, "collision": collision, "joint_limit": joint_limit, "t": self._t}
        return obs, reward, done, info

    # ------------------------------------------------------------------ observe
    def _observe(self) -> dict:
        q = self._joint_positions()
        dt = self._ref_dt()
        # Kinematic env: velocity/accel from finite differences, torque unobserved (0).
        vel = [0.0] * NUM_JOINTS if self._prev_q is None else [(q[j] - self._prev_q[j]) / dt for j in range(NUM_JOINTS)]
        accel = [0.0] * NUM_JOINTS if self._prev_vel is None else [
            (vel[j] - self._prev_vel[j]) / dt for j in range(NUM_JOINTS)
        ]
        torque = [0.0] * NUM_JOINTS
        self._prev_q, self._prev_vel = q, vel

        ref_row = self.reference_rows[min(self._t, self.horizon - 1)]
        ls = self.p.getLinkState(self.body, self.ee_link, computeForwardKinematics=True)
        ee_pos_mm = [v * 1000.0 for v in ls[0]]
        ee_rpy_deg = [math.degrees(a) for a in self.p.getEulerFromQuaternion(ls[1])]

        row: dict[str, str] = {}
        for col, v in zip(JOINT_ANGLE_COLUMNS, q):
            row[col] = repr(self._to_unit(v))
        for col, v in zip(JOINT_VELOCITY_COLUMNS, vel):
            row[col] = repr(self._to_unit(v))
        for col, v in zip(JOINT_TORQUE_COLUMNS, torque):
            row[col] = repr(v)
        for col, v in zip(JOINT_ACCEL_COLUMNS, accel):
            row[col] = repr(self._to_unit(v))
        for col, v in zip(EE_POSITION_COLUMNS, ee_pos_mm):
            row[col] = repr(v)
        for col, v in zip(EE_ROTATION_COLUMNS, ee_rpy_deg):
            row[col] = repr(v)
        row["timestamp"] = ref_row.get("timestamp", "")
        row["current_task"] = ref_row.get("current_task", "")
        row["waypoint"] = ref_row.get("waypoint", "")
        row["description"] = ref_row.get("description", "")
        # Same normalized-progress definition as data.annotate_phase on demo rows.
        row["_phase"] = repr(self._t / max(1, self.horizon - 1))
        return row

    def _joint_positions(self) -> list[float]:
        return [self.p.getJointState(self.body, idx)[0] for idx in self.joints]

    def _to_unit(self, value_rad: float) -> float:
        return math.degrees(value_rad) if self.spec.angle_unit == "degrees" else value_rad

    def _ref_dt(self) -> float:
        from bc_robot.data import timestamp_delta
        t = min(self._t, self.horizon - 2) if self.horizon >= 2 else 0
        dt = timestamp_delta(self.reference_rows[t], self.reference_rows[t + 1]) if self.horizon >= 2 else None
        return dt if (dt and dt > 0) else 0.1

    def _find_ee_link(self) -> int:
        preferred = ("tool_center_point", "tcp", "gripper", "ee", "end_effector", "flange")
        names = {}
        for j in range(self.p.getNumJoints(self.body)):
            names[j] = self.p.getJointInfo(self.body, j)[12].decode("utf-8").lower()
        for key in preferred:
            for idx, name in names.items():
                if key in name:
                    return idx
        return max(self.joints)

    def close(self) -> None:
        try:
            self.p.disconnect(self.client)
        except Exception:
            pass


def _mean_abs_deg(a, b) -> float:
    return sum(abs(math.degrees(x - y)) for x, y in zip(a, b)) / len(a)
