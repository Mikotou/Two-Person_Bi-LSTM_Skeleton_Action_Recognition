import re
from pathlib import Path
from typing import Any

import numpy as np
import torch

EXPECTED_JOINTS = 25
MAX_BODIES = 2

FILE_PATTERN = re.compile(
    r"S(?P<setup>\d{3})C(?P<camera>\d{3})P(?P<subject>\d{3})R(?P<rep>\d{3})A(?P<action>\d{3})"
)

NTU120_XSUB_TRAIN_SUBJECTS = {
    1, 2, 4, 5, 8, 9,
    13, 14, 15, 16, 17, 18, 19,
    25, 27, 28, 31, 34, 35, 38,
    45, 46, 47, 49, 50,
    52, 53, 54, 55, 56, 57, 58, 59,
    70, 74, 78, 80, 81, 82, 83, 84, 85, 86,
    89, 91, 92, 93, 94, 95, 97, 98, 100, 103,
}


def parse_sample_name(file_path: Path) -> dict[str, int]:
    """Read setup, camera, subject, repeat, and action from the file name."""
    match = FILE_PATTERN.search(file_path.stem)
    if match is None:
        raise ValueError(f"Cannot parse NTU file name: {file_path.name}")
    return {key: int(value) for key, value in match.groupdict().items()}


def official_split(meta: dict[str, Any], protocol: str) -> str:
    """Return official train/test split."""
    if protocol == "ntu120_xsub":
        return "train" if meta["subject"] in NTU120_XSUB_TRAIN_SUBJECTS else "test"

    if protocol == "ntu120_xset":
        return "train" if meta["setup"] % 2 == 0 else "test"

    raise ValueError(f"Unsupported protocol: {protocol}")


def build_label_mapping(num_classes: int = 120) -> tuple[dict[int, int], dict[int, int]]:
    """Map action id 1-120 to class id 0-119."""
    action_to_class = {action_id: action_id - 1 for action_id in range(1, num_classes + 1)}
    class_to_action = {class_id: class_id + 1 for class_id in range(num_classes)}
    return action_to_class, class_to_action


def load_missing_names(missing_file: Path | None) -> set[str]:
    """Read names of missing NTU skeleton files."""
    if missing_file is None:
        return set()

    missing_file = Path(missing_file)
    if not missing_file.exists():
        return set()

    with open(missing_file, "r", encoding="utf-8") as f:
        return {Path(line.strip()).stem for line in f if line.strip()}


def read_two_person_xyz(file_path: Path) -> tuple[torch.Tensor, dict]:
    """Read only xyz and return [T, 2, 25, 3]."""
    file_path = Path(file_path)
    max_bodies_in_file = 0

    with open(file_path, "r", encoding="utf-8") as f:
        num_frames = int(f.readline().strip())
        frames = np.zeros((num_frames, MAX_BODIES, EXPECTED_JOINTS, 3), dtype=np.float32)

        for t in range(num_frames):
            num_bodies = int(f.readline().strip())
            max_bodies_in_file = max(max_bodies_in_file, num_bodies)

            for body_idx in range(num_bodies):
                f.readline()  # body info, not used
                num_joints = int(f.readline().strip())

                for joint_idx in range(num_joints):
                    values = f.readline().split()
                    if body_idx < MAX_BODIES and joint_idx < EXPECTED_JOINTS:
                        frames[t, body_idx, joint_idx, 0] = float(values[0])
                        frames[t, body_idx, joint_idx, 1] = float(values[1])
                        frames[t, body_idx, joint_idx, 2] = float(values[2])

    info = {
        "num_frames": int(num_frames),
        "max_bodies_in_file": int(max_bodies_in_file),
        "is_single_person_only": bool(max_bodies_in_file <= 1),
    }
    return torch.from_numpy(frames), info
