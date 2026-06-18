from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path, PureWindowsPath


def infer_cad_stem_from_robot_csv(csv_path: str | Path) -> str | None:
    parts = Path(csv_path).stem.split("_")
    if len(parts) < 6 or parts[0] != "M" or parts[1] != "RB":
        return None
    _, _, env_code, process_code, item_id, *_ = parts
    return f"M_3D_{env_code}_{process_code}_{item_id}"


def find_cad_urdf(data_root: str | Path, csv_path: str | Path) -> Path | None:
    stem = infer_cad_stem_from_robot_csv(csv_path)
    if stem is None:
        return None
    label_root = Path(data_root)
    matches = sorted(label_root.rglob(f"{stem}.urdf"))
    return matches[0] if matches else None


def build_stl_index(data_root: str | Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in Path(data_root).rglob("*.stl"):
        index.setdefault(path.name, path.resolve())
    return index


def prepare_urdf_for_pybullet(
    urdf_path: str | Path,
    data_root: str | Path,
    output_dir: str | Path,
) -> Path:
    source = Path(urdf_path)
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / source.name

    tree = ET.parse(source)
    root = tree.getroot()
    stl_index = build_stl_index(data_root)
    missing: list[str] = []

    # PyBullet's URDF loader opens mesh paths with the system narrow-char API on
    # Windows, so the dataset's non-ASCII directory names (e.g. 01.원천데이터) make
    # loadURDF fail. Copy each referenced mesh next to the prepared URDF once and
    # reference it relatively (PyBullet resolves relative to the URDF file).
    mesh_dir = target_dir / "meshes"
    for mesh in root.findall(".//mesh"):
        filename = mesh.attrib.get("filename", "")
        basename = _mesh_basename(filename)
        replacement = stl_index.get(basename)
        if replacement is None:
            missing.append(basename)
            continue
        if _is_ascii(str(replacement)):
            mesh.set("filename", str(replacement))
        else:
            mesh_dir.mkdir(parents=True, exist_ok=True)
            local = mesh_dir / basename
            if not local.exists() or local.stat().st_size != replacement.stat().st_size:
                shutil.copyfile(replacement, local)
            mesh.set("filename", f"meshes/{basename}")

    if missing:
        unique = ", ".join(sorted(set(missing))[:8])
        raise FileNotFoundError(f"Could not resolve {len(set(missing))} STL files in URDF, e.g. {unique}")

    tree.write(target, encoding="utf-8", xml_declaration=True)
    return target


def actuated_joint_indices(pybullet_client, body_id: int) -> list[int]:
    preferred = [f"joint_{i}" for i in range(1, 7)]
    joints_by_name: dict[str, int] = {}
    movable: list[int] = []

    for joint_index in range(pybullet_client.getNumJoints(body_id)):
        info = pybullet_client.getJointInfo(body_id, joint_index)
        name = info[1].decode("utf-8")
        joint_type = info[2]
        joints_by_name[name] = joint_index
        if joint_type != pybullet_client.JOINT_FIXED:
            movable.append(joint_index)

    selected = [joints_by_name[name] for name in preferred if name in joints_by_name]
    if len(selected) >= 6:
        return selected[:6]
    return movable[:6]


def _mesh_basename(filename: str) -> str:
    normalized = filename.replace("/", "\\")
    return PureWindowsPath(normalized).name


def _is_ascii(value: str) -> bool:
    try:
        value.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False
