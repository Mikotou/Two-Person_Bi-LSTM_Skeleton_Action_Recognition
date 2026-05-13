import re
import random
import shutil
import multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
from tqdm.auto import tqdm


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

RAW_ROOT = Path(r"./skeleton data")
SAVE_ROOT = Path(r"./ntu_preprocessed")

# Available protocols:
# "ntu120_xsub"
# "ntu120_xset"
PROTOCOL = "ntu120_xset"

EXPECTED_JOINTS = 25
MAX_BODIES = 2

NUM_WORKERS = 12

SAVE_RAW_SKELETON = False

DELETE_SHARDS_AFTER_MERGE = True

MISSING_FILE = Path(r"./NTU_RGBD120_samples_with_missing_skeletons.txt")


FILE_PATTERN = re.compile(
    r"S(?P<setup>\d{3})C(?P<camera>\d{3})P(?P<subject>\d{3})R(?P<rep>\d{3})A(?P<action>\d{3})",
    re.IGNORECASE,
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

# NTU 25-joint skeleton bone connections.
# Written in 1-based joint index, then converted to 0-based index.
NTU_BONES_1BASED = [
    (1, 2), (2, 21), (3, 21), (4, 3),
    (5, 21), (6, 5), (7, 6), (8, 7),
    (9, 21), (10, 9), (11, 10), (12, 11),
    (13, 1), (14, 13), (15, 14), (16, 15),
    (17, 1), (18, 17), (19, 18), (20, 19),
    (22, 8), (23, 8), (24, 12), (25, 12),
]

NTU_BONES = [(parent - 1, child - 1) for parent, child in NTU_BONES_1BASED]


def parse_sample_name(file_path: Path) -> dict:
    match = FILE_PATTERN.search(file_path.stem)

    if match is None:
        raise ValueError(f"Cannot parse NTU file name: {file_path.name}")

    return {k: int(v) for k, v in match.groupdict().items()}

def official_split(meta: dict, protocol: str) -> str:

    if protocol == "ntu120_xsub":
        return "train" if meta["subject"] in NTU120_XSUB_TRAIN_SUBJECTS else "test"

    if protocol == "ntu120_xset":
        return "train" if meta["setup"] % 2 == 0 else "test"

    raise ValueError(f"Unsupported protocol: {protocol}")


def build_fixed_label_mapping(num_classes: int):
    action_to_class = {
        action_id: action_id - 1
        for action_id in range(1, num_classes + 1)
    }

    class_to_action = {
        class_idx: action_id
        for action_id, class_idx in action_to_class.items()
    }

    return action_to_class, class_to_action


def load_missing_names(missing_file):
    if missing_file is None:
        return set()

    missing_file = Path(missing_file)

    if not missing_file.exists():
        raise FileNotFoundError(f"Missing skeleton list not found: {missing_file}")

    missing_names = set()

    with open(missing_file, "r", encoding="utf-8") as f:
        for line in f:
            name = line.strip()

            if name:
                missing_names.add(Path(name).stem)

    return missing_names


def safe_torch_load(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def parse_xyz(line: str):
    values = line.split()
    return float(values[0]), float(values[1]), float(values[2])


def read_two_person_unified_xyz(
    file_path,
    expected_joints=EXPECTED_JOINTS,
    max_bodies=MAX_BODIES,
):
    """
    Read one NTU skeleton file and convert it to [T, 2, 25, 3].

    Single-person sample:
        person 2 is zero-filled.

    Two-person sample:
        both persons are kept.

    """
    file_path = Path(file_path)

    max_bodies_in_file = 0

    with open(file_path, "r", encoding="utf-8") as f:
        num_frames = int(f.readline().strip())

        frames = np.zeros(
            (num_frames, max_bodies, expected_joints, 3),
            dtype=np.float32,
        )#frames: [T, 2, 25, 3]

        for frame_idx in range(num_frames):
            num_bodies = int(f.readline().strip())
            max_bodies_in_file = max(max_bodies_in_file, num_bodies)

            for body_idx in range(num_bodies):
                _body_info = f.readline()
                num_joints = int(f.readline().strip())

                for joint_idx in range(num_joints):
                    line = f.readline()

                    if body_idx < max_bodies and joint_idx < expected_joints:
                        x, y, z = parse_xyz(line)
                        frames[frame_idx, body_idx, joint_idx, 0] = x
                        frames[frame_idx, body_idx, joint_idx, 1] = y
                        frames[frame_idx, body_idx, joint_idx, 2] = z

    x = torch.from_numpy(frames)

    info = {
        "num_frames": int(num_frames),
        "max_bodies_in_file": int(max_bodies_in_file),
        "is_single_person_only": bool(max_bodies_in_file <= 1),
    }

    return x, info


def person_valid_mask(person_xyz: torch.Tensor) -> torch.Tensor:
    return person_xyz.abs().sum(dim=(1, 2)) > 0


def normalize_person_sequence(person_xyz: torch.Tensor) -> torch.Tensor:
    """
    person_xyz: [T, 25, 3]

    Output:
        root-centered and bone-scale normalized sequence.
    """
    x = person_xyz.clone()
    valid = person_valid_mask(x)

    if valid.sum() == 0:
        return x

    root = x[:, 0:1, :]
    x = x - root

    bone_lengths = []

    for parent, child in NTU_BONES:
        bone_vec = x[valid, child, :] - x[valid, parent, :]
        bone_len = torch.linalg.norm(bone_vec, dim=-1)
        bone_lengths.append(bone_len)

    scale = torch.cat(bone_lengths).mean().clamp_min(1e-6)
    x = x / scale

    x[~valid] = 0.0

    return x


def extract_joint_bone_features(person_xyz: torch.Tensor) -> torch.Tensor:
    """
    person_xyz: [T, 25, 3]

    Output:
        feature: [T, 150]
        joint feature: [T, 75]
        bone feature:  [T, 75]
    """
    x = normalize_person_sequence(person_xyz)

    bones = torch.zeros_like(x)

    for parent, child in NTU_BONES:
        bones[:, child, :] = x[:, child, :] - x[:, parent, :]#[T, 25, 3]

    joint_feature = x.reshape(x.shape[0], -1)
    bone_feature = bones.reshape(bones.shape[0], -1)

    return torch.cat([joint_feature, bone_feature], dim=-1)


def extract_two_person_features(raw_x: torch.Tensor) -> torch.Tensor:
    """
    raw_x: [T, 2, 25, 3]

    Output:
        features: [T, 2, 150]
    """
    person_1_feature = extract_joint_bone_features(raw_x[:, 0, :, :])
    person_2_feature = extract_joint_bone_features(raw_x[:, 1, :, :])

    return torch.stack([person_1_feature, person_2_feature], dim=1)


def split_list(items, num_chunks: int):
    if num_chunks <= 1:
        return [items]

    chunks = [[] for _ in range(num_chunks)]

    for idx, item in enumerate(items):
        chunks[idx % num_chunks].append(item)

    return [chunk for chunk in chunks if len(chunk) > 0]


def process_file_chunk(
    worker_id: int,
    file_paths,
    shard_path,
    protocol: str,
    num_classes: int,
):
    """
    Each worker processes one chunk and saves one shard file.
    This avoids sending large tensors back to the main process.
    """
    random.seed(SEED + worker_id)
    np.random.seed(SEED + worker_id)
    torch.manual_seed(SEED + worker_id)

    items = []
    bad_files = []

    skipped_out_of_protocol = 0

    for file_path in file_paths:
        file_path = Path(file_path)

        try:
            meta = parse_sample_name(file_path)
            action_id = meta["action"]

            if action_id < 1 or action_id > num_classes:
                skipped_out_of_protocol += 1
                continue

            raw_x, info = read_two_person_unified_xyz(
                file_path=file_path,
                expected_joints=EXPECTED_JOINTS,
                max_bodies=MAX_BODIES,
            )

            features = extract_two_person_features(raw_x)

            class_idx = action_id - 1
            split = official_split(meta, protocol)

            sample = {
                "features": features,  # [T, 2, 150]
                "label": int(class_idx),
                "class_idx": int(class_idx),
                "action_id": int(action_id),
                "setup": int(meta["setup"]),
                "camera": int(meta["camera"]),
                "subject": int(meta["subject"]),
                "rep": int(meta["rep"]),
                "num_frames": int(info["num_frames"]),
                "source_file": str(file_path),
                "sample_name": file_path.stem,
                "max_bodies_in_file": int(info["max_bodies_in_file"]),
                "is_single_person_only": bool(info["is_single_person_only"]),
            }

            if SAVE_RAW_SKELETON:
                sample["x"] = raw_x  # [T, 2, 25, 3]

            record = {
                "label": int(class_idx),
                "class_idx": int(class_idx),
                "action_id": int(action_id),
                "setup": int(meta["setup"]),
                "camera": int(meta["camera"]),
                "subject": int(meta["subject"]),
                "rep": int(meta["rep"]),
                "num_frames": int(info["num_frames"]),
                "source_file": str(file_path),
                "sample_name": file_path.stem,
                "is_single_person_only": bool(info["is_single_person_only"]),
                "max_bodies_in_file": int(info["max_bodies_in_file"]),
            }

            items.append({
                "split": split,
                "sample": sample,
                "record": record,
            })

        except Exception as exc:
            bad_files.append({
                "file": file_path.name,
                "error": str(exc),
            })

    shard_obj = {
        "worker_id": int(worker_id),
        "items": items,
        "bad_files": bad_files,
        "skipped_out_of_protocol": int(skipped_out_of_protocol),
    }

    torch.save(shard_obj, shard_path)

    return {
        "worker_id": int(worker_id),
        "shard_path": str(shard_path),
        "num_items": len(items),
        "bad_files": len(bad_files),
        "skipped_out_of_protocol": int(skipped_out_of_protocol),
    }


def merge_shards(
    shard_paths,
    subset_root: Path,
    protocol: str,
    num_classes: int,
    action_to_class: dict,
    class_to_action: dict,
):
    dataset_path = subset_root / "dataset.pt"
    split_meta_path = subset_root / "split_meta.pt"

    samples = []
    train_records = []
    test_records = []

    all_bad_files = []
    skipped_out_of_protocol = 0

    print("\nMerging shard files into dataset.pt...")

    for shard_path in tqdm(shard_paths, desc="Merging shards"):
        shard_obj = safe_torch_load(shard_path, map_location="cpu")

        skipped_out_of_protocol += int(shard_obj["skipped_out_of_protocol"])
        all_bad_files.extend(shard_obj["bad_files"])

        for item in shard_obj["items"]:
            global_index = len(samples)

            sample = item["sample"]
            record = dict(item["record"])
            split = item["split"]

            samples.append(sample)
            record["index"] = int(global_index)

            if split == "train":
                train_records.append(record)
            else:
                test_records.append(record)

    train_records = sorted(train_records, key=lambda r: r["sample_name"])
    test_records = sorted(test_records, key=lambda r: r["sample_name"])

    train_indices = [r["index"] for r in train_records]
    test_indices = [r["index"] for r in test_records]

    dataset_obj = {
        "protocol": protocol,
        "num_classes": num_classes,
        "samples": samples,
        "train_indices": train_indices,
        "test_indices": test_indices,
        "action_to_class": action_to_class,
        "class_to_action": class_to_action,
        "data_version": "official_T_2_150_features_parallel",
        "raw_skeleton_saved": bool(SAVE_RAW_SKELETON),
        "feature_shape": "[T, 2, 150]",
        "raw_shape": "[T, 2, 25, 3]",
        "feature_description": "per-person root-normalized joint feature + bone feature",
        "note": "Official NTU split. Data are stored in one dataset.pt file.",
    }

    split_meta = {
        "protocol": protocol,
        "num_classes": num_classes,
        "dataset_file": str(dataset_path),
        "train_indices": train_indices,
        "test_indices": test_indices,
        "val_indices": [],
        "train_records": train_records,
        "test_records": test_records,
        "val_records": [],
        "action_to_class": action_to_class,
        "class_to_action": class_to_action,
        "data_version": "official_T_2_150_features_parallel",
        "feature_shape": "[T, 2, 150]",
        "raw_shape": "[T, 2, 25, 3]",
        "feature_description": "per-person root-normalized joint feature + bone feature",
    }

    print("\nSaving dataset.pt. This may take a while...")
    torch.save(dataset_obj, dataset_path)

    print("Saving split_meta.pt...")
    torch.save(split_meta, split_meta_path)

    if all_bad_files:
        bad_file_path = subset_root / "bad_files.txt"

        with open(bad_file_path, "w", encoding="utf-8") as f:
            for item in all_bad_files:
                f.write(f"{item['file']}\t{item['error']}\n")

    summary = {
        "total_samples": len(samples),
        "train_samples": len(train_indices),
        "test_samples": len(test_indices),
        "bad_files": len(all_bad_files),
        "skipped_out_of_protocol": int(skipped_out_of_protocol),
        "dataset_path": str(dataset_path),
        "split_meta_path": str(split_meta_path),
    }

    return summary


def prepare_official_dataset():
    print(f"\n========== Preparing official dataset: {PROTOCOL} ==========")

    num_classes = 120
    action_to_class, class_to_action = build_fixed_label_mapping(num_classes)

    subset_root = SAVE_ROOT / PROTOCOL
    shard_root = subset_root / "shards"

    subset_root.mkdir(parents=True, exist_ok=True)

    if shard_root.exists():
        shutil.rmtree(shard_root)

    shard_root.mkdir(parents=True, exist_ok=True)

    all_files = sorted(RAW_ROOT.rglob("*.skeleton"))

    missing_names = load_missing_names(MISSING_FILE)

    if missing_names:
        before_count = len(all_files)
        all_files = [f for f in all_files if f.stem not in missing_names]
        after_count = len(all_files)

        print(f"Missing skeleton names: {len(missing_names)}")
        print(f"Files before missing removal: {before_count}")
        print(f"Files after missing removal:  {after_count}")

    if len(all_files) == 0:
        raise RuntimeError(f"No .skeleton files found in {RAW_ROOT}")

    actual_workers = max(1, int(NUM_WORKERS))

    if NUM_WORKERS <= 0:
        actual_workers = 1

    actual_workers = min(actual_workers, len(all_files))

    chunks = split_list(all_files, actual_workers)

    print(f"Raw root: {RAW_ROOT}")
    print(f"Save root: {subset_root}")
    print(f"Protocol: {PROTOCOL}")
    print(f"Number of classes: {num_classes}")
    print(f"Total skeleton files: {len(all_files)}")
    print(f"Requested workers: {NUM_WORKERS}")
    print(f"Actual workers: {actual_workers}")
    print("Saved feature shape per sample: [T, 2, 150]")
    print(f"Save raw skeleton: {SAVE_RAW_SKELETON}")

    shard_paths = []

    if actual_workers == 1:
        shard_path = shard_root / "shard_000.pt"

        result = process_file_chunk(
            worker_id=0,
            file_paths=chunks[0],
            shard_path=shard_path,
            protocol=PROTOCOL,
            num_classes=num_classes,
        )

        print(
            f"Worker {result['worker_id']} finished | "
            f"samples={result['num_items']} | "
            f"bad={result['bad_files']} | "
            f"out={result['skipped_out_of_protocol']}"
        )

        shard_paths.append(shard_path)

    else:
        with ProcessPoolExecutor(max_workers=actual_workers) as executor:
            futures = []

            for worker_id, chunk in enumerate(chunks):
                shard_path = shard_root / f"shard_{worker_id:03d}.pt"

                future = executor.submit(
                    process_file_chunk,
                    worker_id,
                    chunk,
                    shard_path,
                    PROTOCOL,
                    num_classes,
                )

                futures.append(future)
                shard_paths.append(shard_path)

            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Processing shards",
            ):
                result = future.result()

                print(
                    f"Worker {result['worker_id']} finished | "
                    f"samples={result['num_items']} | "
                    f"bad={result['bad_files']} | "
                    f"out={result['skipped_out_of_protocol']}"
                )

    summary = merge_shards(
        shard_paths=sorted(shard_paths),
        subset_root=subset_root,
        protocol=PROTOCOL,
        num_classes=num_classes,
        action_to_class=action_to_class,
        class_to_action=class_to_action,
    )

    print("\nOfficial preprocessing completed.")
    print(f"Protocol: {PROTOCOL}")
    print(f"Total samples: {summary['total_samples']}")
    print(f"Train samples: {summary['train_samples']}")
    print(f"Official test samples: {summary['test_samples']}")
    print(f"Bad files: {summary['bad_files']}")
    print(f"Skipped out-of-protocol files: {summary['skipped_out_of_protocol']}")
    print(f"Dataset file: {summary['dataset_path']}")
    print(f"Split file: {summary['split_meta_path']}")

    if DELETE_SHARDS_AFTER_MERGE:
        shutil.rmtree(shard_root)
        print(f"Deleted shard folder: {shard_root}")
    else:
        print(f"Shard folder kept: {shard_root}")


def main():
    SAVE_ROOT.mkdir(parents=True, exist_ok=True)
    prepare_official_dataset()


if __name__ == "__main__":
    mp.freeze_support()
    main()