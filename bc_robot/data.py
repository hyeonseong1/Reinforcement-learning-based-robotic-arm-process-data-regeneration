from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

JOINT_ANGLE_COLUMNS = [f"joint{i}_angle" for i in range(1, 7)]
JOINT_VELOCITY_COLUMNS = [f"joint{i}_velocity" for i in range(1, 7)]
JOINT_TORQUE_COLUMNS = [f"joint{i}_torque" for i in range(1, 7)]
JOINT_ACCEL_COLUMNS = [f"joint{i}_acceleration" for i in range(1, 7)]
EE_POSITION_COLUMNS = ["EE_x", "EE_y", "EE_z"]
EE_ROTATION_COLUMNS = ["EE_rx", "EE_ry", "EE_rz"]

ACTION_MODES = {"delta_joint", "next_joint", "joint_velocity"}


@dataclass
class FeatureSpec:
    action_mode: str = "delta_joint"
    angle_unit: str = "degrees"
    ee_position_scale: float = 0.001
    include_task_onehot: bool = True
    include_waypoint_flag: bool = True
    include_phase: bool = False
    # Fourier features of phase: sin/cos(2^k * 2π * p) for k=0..N-1. Plain MLPs are
    # spectrally biased and smooth over fast trajectory segments (high-frequency content
    # of the phase->target mapping); positional encoding restores that resolution.
    phase_fourier: int = 0
    # vel/torque/accel and recorded EE pose are sensor signals the kinematic PyBullet
    # env cannot reproduce (torque unobserved, EE frame differs ~185mm even on exact
    # replay) -> RL turns these off to keep demo rows and env rows in one feature space.
    include_dynamics: bool = True
    include_ee: bool = True
    task_vocab: list[str] | None = None

    def __post_init__(self) -> None:
        if self.action_mode not in ACTION_MODES:
            raise ValueError(f"Unsupported action_mode: {self.action_mode}")
        if self.angle_unit not in {"degrees", "radians"}:
            raise ValueError(f"Unsupported angle_unit: {self.angle_unit}")
        if self.task_vocab is None:
            self.task_vocab = []

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "FeatureSpec":
        return cls(**payload)


@dataclass
class TransitionArrays:
    states: list[list[float]]
    actions: list[list[float]]
    source_files: list[str]
    skipped_rows: int = 0

    @property
    def num_transitions(self) -> int:
        return len(self.states)


def find_robot_csv_files(data_root: str | Path, split: str = "all") -> list[Path]:
    root = Path(data_root)
    splits: list[str]
    if split == "all":
        splits = ["Training", "Validation"]
    elif split in {"Training", "Validation"}:
        splits = [split]
    else:
        raise ValueError("split must be one of all, Training, Validation")

    files: list[Path] = []
    for split_name in splits:
        source_root = root / split_name / "01.원천데이터"
        if not source_root.exists():
            continue
        files.extend(
            path
            for path in source_root.rglob("*.csv")
            if "로봇_상태_데이터" in str(path.parent)
        )
    return sorted(files)


def infer_robot_label_json(data_root: str | Path, csv_path: str | Path) -> Path | None:
    root = Path(data_root)
    path = Path(csv_path)
    try:
        rel = path.relative_to(root)
    except ValueError:
        rel = path

    if len(rel.parts) < 4:
        return None

    split = rel.parts[0]
    parent_name = rel.parts[-2]
    label_prefix = "TL" if split == "Training" else "VL"
    source_prefix = "TS" if split == "Training" else "VS"
    label_parent = parent_name.replace(source_prefix, label_prefix, 1)
    candidate = root / split / "02.라벨링데이터" / label_parent / f"{path.stem}.json"
    return candidate if candidate.exists() else None


def load_label_json(path: str | Path | None) -> dict:
    if path is None:
        return {}
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def read_robot_csv(path: str | Path, max_rows: int | None = None) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for i, raw_row in enumerate(reader):
            if max_rows is not None and i >= max_rows:
                break
            rows.append({(key or "").lstrip("\ufeff"): value for key, value in raw_row.items()})
    return rows


def collect_task_vocab(csv_files: Iterable[str | Path], max_rows_per_file: int | None = None) -> list[str]:
    tasks: set[str] = set()
    for path in csv_files:
        for row in read_robot_csv(path, max_rows=max_rows_per_file):
            task = (row.get("current_task") or "").strip()
            if task:
                tasks.add(task)
    return sorted(tasks)


def build_state(row: dict[str, str], spec: FeatureSpec, q_override_rad: list[float] | None = None) -> list[float]:
    state: list[float] = []

    if q_override_rad is None:
        state.extend(_joint_values(row, JOINT_ANGLE_COLUMNS, spec))
    else:
        if len(q_override_rad) != 6:
            raise ValueError("q_override_rad must contain 6 joint values")
        state.extend(q_override_rad)

    if spec.include_dynamics:
        state.extend(_joint_values(row, JOINT_VELOCITY_COLUMNS, spec))
        state.extend(_float_values(row, JOINT_TORQUE_COLUMNS))
        state.extend(_joint_values(row, JOINT_ACCEL_COLUMNS, spec))
    if spec.include_ee:
        state.extend([_to_float(row.get(column)) * spec.ee_position_scale for column in EE_POSITION_COLUMNS])
        state.extend(_joint_values(row, EE_ROTATION_COLUMNS, spec))

    if spec.include_waypoint_flag:
        state.append(1.0 if (row.get("waypoint") or "").strip() else 0.0)

    if spec.include_task_onehot:
        vocab = spec.task_vocab or []
        current_task = (row.get("current_task") or "").strip()
        state.extend(1.0 if current_task == task else 0.0 for task in vocab)
        state.append(0.0 if current_task in vocab else 1.0)

    if spec.include_phase:
        # Normalized trajectory progress in [0, 1] (a clock, not a reference pose).
        # Disambiguates states a trajectory visits at different times (DeepMimic-style
        # phase variable); rows are annotated via annotate_phase / the env.
        phase = float(row.get("_phase") or 0.0)
        state.append(phase)
        for k in range(spec.phase_fourier):
            angle = (2.0 ** k) * 2.0 * math.pi * phase
            state.append(math.sin(angle))
            state.append(math.cos(angle))

    return state


def annotate_phase(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Stamp each row with its normalized progress `_phase` = i / (len-1), in place."""
    denom = max(1, len(rows) - 1)
    for i, row in enumerate(rows):
        row["_phase"] = repr(i / denom)
    return rows


def build_action(
    row: dict[str, str],
    next_row: dict[str, str],
    spec: FeatureSpec,
    fallback_dt: float = 0.1,
) -> list[float]:
    q = _joint_values(row, JOINT_ANGLE_COLUMNS, spec)
    q_next = _joint_values(next_row, JOINT_ANGLE_COLUMNS, spec)

    if spec.action_mode == "delta_joint":
        return [b - a for a, b in zip(q, q_next)]
    if spec.action_mode == "next_joint":
        return q_next

    dt = timestamp_delta(row, next_row) or fallback_dt
    if dt <= 0:
        dt = fallback_dt
    return [(b - a) / dt for a, b in zip(q, q_next)]


def apply_action_to_q(q: list[float], action: list[float], spec: FeatureSpec, dt: float) -> list[float]:
    if spec.action_mode == "delta_joint":
        return [a + b for a, b in zip(q, action)]
    if spec.action_mode == "next_joint":
        return list(action)
    return [a + b * dt for a, b in zip(q, action)]


def transitions_from_rows(
    rows: list[dict[str, str]],
    spec: FeatureSpec,
    source: str,
    fallback_dt: float = 0.1,
) -> tuple[list[list[float]], list[list[float]], list[str], int]:
    states: list[list[float]] = []
    actions: list[list[float]] = []
    sources: list[str] = []
    skipped = 0
    if len(rows) < 2:
        return states, actions, sources, skipped

    for row, next_row in zip(rows[:-1], rows[1:]):
        try:
            states.append(build_state(row, spec))
            actions.append(build_action(row, next_row, spec, fallback_dt=fallback_dt))
            sources.append(source)
        except (TypeError, ValueError):
            skipped += 1
    return states, actions, sources, skipped


def build_transitions(
    csv_files: Iterable[str | Path],
    spec: FeatureSpec,
    max_rows_per_file: int | None = None,
    fallback_dt: float = 0.1,
) -> TransitionArrays:
    states: list[list[float]] = []
    actions: list[list[float]] = []
    source_files: list[str] = []
    skipped_rows = 0

    for path in csv_files:
        rows = read_robot_csv(path, max_rows=max_rows_per_file)
        file_states, file_actions, file_sources, file_skipped = transitions_from_rows(
            rows, spec, str(path), fallback_dt=fallback_dt
        )
        states.extend(file_states)
        actions.extend(file_actions)
        source_files.extend(file_sources)
        skipped_rows += file_skipped

    return TransitionArrays(states=states, actions=actions, source_files=source_files, skipped_rows=skipped_rows)


def q_from_row(row: dict[str, str], spec: FeatureSpec) -> list[float]:
    return _joint_values(row, JOINT_ANGLE_COLUMNS, spec)


def timestamp_delta(row: dict[str, str], next_row: dict[str, str]) -> float | None:
    first = _parse_timestamp(row.get("timestamp", ""))
    second = _parse_timestamp(next_row.get("timestamp", ""))
    if first is None or second is None:
        return None
    return (second - first).total_seconds()


def state_names(spec: FeatureSpec) -> list[str]:
    names: list[str] = []
    names.extend([f"q{i}_rad" for i in range(1, 7)])
    names.extend([f"dq{i}_rad_s" for i in range(1, 7)])
    names.extend([f"tau{i}" for i in range(1, 7)])
    names.extend([f"ddq{i}_rad_s2" for i in range(1, 7)])
    names.extend(["ee_x_m", "ee_y_m", "ee_z_m"])
    names.extend(["ee_rx_rad", "ee_ry_rad", "ee_rz_rad"])
    if spec.include_waypoint_flag:
        names.append("waypoint_flag")
    if spec.include_task_onehot:
        names.extend([f"task:{task}" for task in spec.task_vocab or []])
        names.append("task:<unknown>")
    return names


def action_names(spec: FeatureSpec) -> list[str]:
    suffix = {
        "delta_joint": "delta_rad",
        "next_joint": "target_rad",
        "joint_velocity": "velocity_rad_s",
    }[spec.action_mode]
    return [f"joint{i}_{suffix}" for i in range(1, 7)]


def _joint_values(row: dict[str, str], columns: list[str], spec: FeatureSpec) -> list[float]:
    values = _float_values(row, columns)
    if spec.angle_unit == "degrees":
        return [math.radians(value) for value in values]
    return values


def _float_values(row: dict[str, str], columns: list[str]) -> list[float]:
    return [_to_float(row.get(column)) for column in columns]


def _to_float(value: str | None) -> float:
    if value is None or value == "":
        return 0.0
    return float(value)


def _parse_timestamp(value: str) -> datetime | None:
    value = value.strip()
    if not value:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            pass
    return None
