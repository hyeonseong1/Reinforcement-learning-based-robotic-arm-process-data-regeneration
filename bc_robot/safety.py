from __future__ import annotations

import contextlib
import importlib
import os
import sys
from pathlib import Path

from bc_robot.urdf import actuated_joint_indices, find_cad_urdf, prepare_urdf_for_pybullet


class SafetyChecker:
    def __init__(self, pybullet_client, connection: int, body: int, joint_indices: list[int]):
        self.p = pybullet_client
        self.connection = connection
        self.body = body
        self.joint_indices = joint_indices[:6]
        self.joint_limits = read_joint_limits(self.p, self.body, self.joint_indices)
        self.robot_collision_links, self.scene_collision_links = collision_link_sets(
            self.p,
            self.body,
            self.joint_indices,
        )

    def check_q(self, q: list[float]) -> dict[str, float]:
        for joint_index, q_value in zip(self.joint_indices, q):
            self.p.resetJointState(self.body, joint_index, q_value)
        self.p.performCollisionDetection()
        collision = has_scene_collision(
            self.p,
            self.body,
            self.robot_collision_links,
            self.scene_collision_links,
        )
        joint_limit = violates_joint_limits(q, self.joint_limits)
        return {
            "collision": float(collision),
            "joint_limit": float(joint_limit),
        }

    def close(self) -> None:
        self.p.disconnect(self.connection)


def make_safety_checker(data_root: str | Path, csv_path: str | Path, output_dir: str | Path) -> SafetyChecker:
    data_root = Path(data_root)
    csv_path = Path(csv_path)
    urdf_path = find_cad_urdf(data_root, csv_path)
    if urdf_path is None:
        raise SystemExit(f"Could not infer a matching CAD URDF for {csv_path}.")

    try:
        with suppress_native_output():
            p = importlib.import_module("pybullet")
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "PyBullet is required for safety reward/evaluation. "
            "Install dependencies with: pip install -r requirements-bc.txt"
        ) from exc

    prepared = prepare_urdf_for_pybullet(urdf_path, data_root, output_dir)
    connection = p.connect(p.DIRECT)
    try:
        flags = p.URDF_USE_INERTIA_FROM_FILE | p.URDF_USE_SELF_COLLISION
        with suppress_native_output():
            body = p.loadURDF(str(prepared), useFixedBase=True, flags=flags)
        joint_indices = actuated_joint_indices(p, body)
        if len(joint_indices) < 6:
            raise SystemExit(f"URDF has fewer than 6 actuated joints: {prepared}")
        return SafetyChecker(p, connection, body, joint_indices)
    except Exception:
        p.disconnect(connection)
        raise


def read_joint_limits(pybullet_client, body: int, joint_indices: list[int]) -> list[tuple[float, float] | None]:
    limits: list[tuple[float, float] | None] = []
    for joint_index in joint_indices:
        info = pybullet_client.getJointInfo(body, joint_index)
        lower = float(info[8])
        upper = float(info[9])
        if lower <= upper:
            limits.append((lower, upper))
        else:
            limits.append(None)
    return limits


def collision_link_sets(pybullet_client, body: int, joint_indices: list[int]) -> tuple[set[int], set[int]]:
    support_link_names = {"world", "base_link", "robot_base", "mobile_robot", "mobile_robot_middlecase"}
    link_names = {-1: "world"}
    parent_by_link: dict[int, int] = {}
    for joint_index in range(pybullet_client.getNumJoints(body)):
        info = pybullet_client.getJointInfo(body, joint_index)
        link_names[joint_index] = info[12].decode("utf-8")
        parent_by_link[joint_index] = int(info[16])

    actuated_child_links = set(joint_indices)
    robot_links = {
        link_index
        for link_index in link_names
        if link_index >= 0 and has_ancestor(link_index, actuated_child_links, parent_by_link)
    }
    scene_links = {
        link_index
        for link_index, name in link_names.items()
        if link_index >= 0 and link_index not in robot_links and name not in support_link_names
    }
    return robot_links, scene_links


def has_ancestor(link_index: int, ancestors: set[int], parent_by_link: dict[int, int]) -> bool:
    current = link_index
    while current != -1:
        if current in ancestors:
            return True
        current = parent_by_link.get(current, -1)
    return False


def violates_joint_limits(q: list[float], limits: list[tuple[float, float] | None], tolerance: float = 1e-6) -> bool:
    for value, limit in zip(q, limits):
        if limit is None:
            continue
        lower, upper = limit
        if value < lower - tolerance or value > upper + tolerance:
            return True
    return False


def has_scene_collision(
    pybullet_client,
    body: int,
    robot_collision_links: set[int],
    scene_collision_links: set[int],
) -> bool:
    for contact in pybullet_client.getContactPoints(bodyA=body, bodyB=body):
        link_a = int(contact[3])
        link_b = int(contact[4])
        a_is_robot = link_a in robot_collision_links
        b_is_robot = link_b in robot_collision_links
        a_is_scene = link_a in scene_collision_links
        b_is_scene = link_b in scene_collision_links
        if (a_is_robot and b_is_scene) or (b_is_robot and a_is_scene):
            return True
    return False


@contextlib.contextmanager
def suppress_native_output():
    stdout_fd = sys.stdout.fileno()
    stderr_fd = sys.stderr.fileno()
    saved_stdout = os.dup(stdout_fd)
    saved_stderr = os.dup(stderr_fd)
    try:
        with open(os.devnull, "w", encoding="utf-8") as devnull:
            os.dup2(devnull.fileno(), stdout_fd)
            os.dup2(devnull.fileno(), stderr_fd)
            yield
    finally:
        os.dup2(saved_stdout, stdout_fd)
        os.dup2(saved_stderr, stderr_fd)
        os.close(saved_stdout)
        os.close(saved_stderr)
