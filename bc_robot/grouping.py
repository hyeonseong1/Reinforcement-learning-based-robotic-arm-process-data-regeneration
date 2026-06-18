from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from bc_robot.data import infer_robot_label_json


PROCESS_NAMES = {
    "AA": "정형 반복 핸들링",
    "BB": "비전 연계 투입",
    "CC": "이동로봇 협업 기반 이송",
    "DD": "검사 연계 제품 반출",
    "EE": "다중 로봇 협업 기반 공정 인터페이스",
}

GROUP_BY_CHOICES = ("none", "process", "robot", "process_robot")
UNKNOWN_PROCESS = "unknown_process"
UNKNOWN_ROBOT = "unknown_robot"

# This project only handles 6-axis robots. Robot models whose real structure is
# not 6-axis are excluded. Determined from the dataset URDFs: in single-robot
# scenes every model has 6 actuated joints except Franka Emika Panda (7-DOF),
# whose 6-joint state logs are therefore truncated/inconsistent.
NON_SIX_AXIS_ROBOTS = frozenset({"Franka_Emika_Panda"})


def is_six_axis_file(data_root: str | Path, csv_path: str | Path) -> bool:
    """True unless any robot acting in this CSV is a known non-6-axis model."""
    models = infer_robot_models(data_root, csv_path)
    return not any(model in NON_SIX_AXIS_ROBOTS for model in models)


def filter_six_axis_files(data_root: str | Path, csv_files: list[Path]) -> list[Path]:
    return [path for path in csv_files if is_six_axis_file(data_root, path)]


@dataclass(frozen=True)
class RobotCsvInfo:
    env_code: str
    process_code: str
    item_id: str
    sequence_id: str

    @property
    def process_name(self) -> str:
        return PROCESS_NAMES.get(self.process_code, self.process_code)


@dataclass(frozen=True)
class GroupInfo:
    key: str
    group_by: str
    process_code: str | None
    process_name: str | None
    robot_key: str | None
    robot_models: tuple[str, ...]

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["robot_models"] = list(self.robot_models)
        return payload


def parse_robot_csv_info(csv_path: str | Path) -> RobotCsvInfo | None:
    parts = Path(csv_path).stem.split("_")
    if len(parts) < 6 or parts[0] != "M" or parts[1] != "RB":
        return None
    _, _, env_code, process_code, item_id, sequence_id, *_ = parts
    return RobotCsvInfo(
        env_code=env_code,
        process_code=process_code,
        item_id=item_id,
        sequence_id=sequence_id,
    )


def group_info_for_csv(data_root: str | Path, csv_path: str | Path, group_by: str) -> GroupInfo:
    if group_by not in GROUP_BY_CHOICES:
        raise ValueError(f"group_by must be one of {', '.join(GROUP_BY_CHOICES)}")

    info = parse_robot_csv_info(csv_path)
    process_code = info.process_code if info is not None else UNKNOWN_PROCESS
    process_name = info.process_name if info is not None else UNKNOWN_PROCESS
    robot_models = tuple(infer_robot_models(data_root, csv_path))
    robot_key = "+".join(robot_models) if robot_models else UNKNOWN_ROBOT

    if group_by == "none":
        key = "all"
    elif group_by == "process":
        key = f"process_{process_code}"
    elif group_by == "robot":
        key = f"robot_{slugify(robot_key)}"
    else:
        key = f"process_{process_code}__robot_{slugify(robot_key)}"

    return GroupInfo(
        key=key,
        group_by=group_by,
        process_code=process_code,
        process_name=process_name,
        robot_key=robot_key,
        robot_models=robot_models,
    )


def group_files_by(
    data_root: str | Path,
    csv_files: list[Path],
    group_by: str,
) -> dict[str, list[Path]]:
    grouped: dict[str, list[Path]] = {}
    for csv_path in csv_files:
        key = group_info_for_csv(data_root, csv_path, group_by).key
        grouped.setdefault(key, []).append(csv_path)
    return dict(sorted(grouped.items()))


def group_metadata_for_files(data_root: str | Path, group_by: str, csv_files: list[Path]) -> dict[str, dict]:
    metadata: dict[str, dict] = {}
    for csv_path in csv_files:
        info = group_info_for_csv(data_root, csv_path, group_by)
        metadata.setdefault(info.key, info.to_dict())
    return metadata


def infer_robot_models(data_root: str | Path, csv_path: str | Path) -> list[str]:
    label_path = infer_robot_label_json(data_root, csv_path)
    if label_path is None:
        return [UNKNOWN_ROBOT]

    try:
        payload = json.loads(Path(label_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return [UNKNOWN_ROBOT]

    text = json.dumps(payload, ensure_ascii=False)
    names: list[str] = []
    patterns = [
        r"작업\s*로봇\d+\s*[은는]\s*([^,\s이며]+)",
        r"작업\s*로봇\s*[은는]\s*([^,\s이며]+)",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            add_unique(names, clean_robot_name(match.group(1)))

    return names or [UNKNOWN_ROBOT]


def add_unique(values: list[str], value: str) -> None:
    if value and value not in values:
        values.append(value)


def clean_robot_name(value: str) -> str:
    return value.strip().strip(" .")


def slugify(value: str) -> str:
    value = value.strip() or "unknown"
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    slug = slug.strip("_")
    return slug or "unknown"
