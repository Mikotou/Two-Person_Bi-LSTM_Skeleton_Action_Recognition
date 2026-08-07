import multiprocessing as mp
import os
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from tqdm.auto import tqdm

from bone_feature import build_bone_stream
from config import CONFIG
from feature_utils import compute_velocity, two_person_valid_mask
from interaction_feature import build_interaction_stream, build_orientation_stream
from joint_feature import build_joint_stream
from skeleton_io import (
    build_label_mapping,
    load_missing_names,
    official_split,
    parse_sample_name,
    read_two_person_xyz,
)

NUM_CLASSES = 120
RAW_ROOT = Path(CONFIG["raw_root"])
SAVE_ROOT = Path(CONFIG["preprocess_save_root"])
PROTOCOL = CONFIG["protocol"]
DATA_VERSION = CONFIG["data_version"]
SHARD_SIZE = int(CONFIG.get("preprocess_shard_size", 512))
NUM_WORKERS = int(CONFIG.get("preprocess_num_workers", 0))
MAIN_THREADS = max(1, int(CONFIG.get("preprocess_main_threads", 4)))
WORKER_THREADS = max(1, int(CONFIG.get("preprocess_worker_threads", 1)))
CHUNKSIZE = max(1, int(CONFIG.get("preprocess_chunksize", 4)))
START_METHOD = str(CONFIG.get("preprocess_start_method", "fork"))
MISSING_FILE = Path(CONFIG["missing_file"]) if CONFIG.get("missing_file") else None

# Fixed no-acceleration V3 feature sizes.
JOINT_DIM = 6          # xyz 3 + velocity 3
BONE_DIM = 8           # vector 3 + length 1 + velocity 3 + adjacent cosine 1
INTERACTION_DIM = 8    # relation 3 + distance 1 + velocity 3 + extra 1
ORIENTATION_TOKENS = 4
ORIENTATION_DIM = 4

TQDM_STYLE = {
    "dynamic_ncols": True,
    "ascii": " \u2501",
    "colour": "green",
    "bar_format": "{desc} {n_fmt}/{total_fmt} {bar:28} {elapsed}<{remaining} {rate_inv_fmt}{postfix}",
}


def available_cpu_count() -> int:
    counts = [os.cpu_count() or 1]
    if hasattr(os, "sched_getaffinity"):
        try:
            counts.append(len(os.sched_getaffinity(0)))
        except OSError:
            pass

    try:
        cpu_max = Path("/sys/fs/cgroup/cpu.max")
        if cpu_max.exists():
            quota, period = cpu_max.read_text(encoding="utf-8").split()[:2]
            if quota != "max":
                counts.append(max(1, int(quota) // int(period)))
        else:
            quota_path = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
            period_path = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
            if quota_path.exists() and period_path.exists():
                quota = int(quota_path.read_text(encoding="utf-8"))
                period = int(period_path.read_text(encoding="utf-8"))
                if quota > 0:
                    counts.append(max(1, quota // period))
    except (OSError, ValueError, ZeroDivisionError):
        pass

    return max(1, min(counts))


def resolve_num_workers(requested: int) -> int:
    available = available_cpu_count()
    if requested > 0:
        return min(requested, available)
    return min(16, max(1, available - 1))


def resolve_start_method(requested: str) -> str:
    methods = mp.get_all_start_methods()
    return requested if requested in methods else "spawn"


def configure_cpu_threads(num_threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)
    torch.set_num_threads(num_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def save_pt(obj: Any, path: Path) -> None:
    """Save a torch object safely."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    torch.save(obj, tmp_path)
    tmp_path.replace(path)


def build_features(
    raw_x: torch.Tensor,
    joint_confidence: torch.Tensor,
) -> dict[str, Any]:
    """Build all streams for one sample."""
    person_mask = two_person_valid_mask(raw_x)
    joint, joint_xyz = build_joint_stream(raw_x, person_mask)
    bone = build_bone_stream(joint_xyz, person_mask, compute_velocity)
    interaction = build_interaction_stream(
        raw_x,
        person_mask,
    )
    orientation, orientation_mask = build_orientation_stream(
        raw_x,
        person_mask,
        joint_confidence,
    )

    return {
        "joint": joint.contiguous(),
        "bone": bone.contiguous(),
        "interaction": interaction.contiguous(),
        "orientation": orientation.contiguous(),
        "joint_confidence": joint_confidence.float().contiguous(),
        "person_mask": person_mask.contiguous(),
        "orientation_mask": orientation_mask.contiguous(),
    }


def process_file(file_path_str: str) -> dict[str, Any]:
    file_path = Path(file_path_str)
    try:
        meta = parse_sample_name(file_path)
        action_id = int(meta["action"])
        if action_id < 1 or action_id > NUM_CLASSES:
            return {"status": "skip", "file": file_path.name}

        raw_x, skeleton_info = read_two_person_xyz(file_path)
        features = build_features(raw_x, skeleton_info["joint_confidence"])
        arrays = {name: value.numpy() for name, value in features.items()}
        return {
            "status": "ok",
            "file": file_path.name,
            "features": arrays,
            "label": action_id - 1,
            "split": official_split(meta, PROTOCOL),
            "setup": int(meta["setup"]),
            "subject": int(meta["subject"]),
        }
    except Exception as exc:
        return {
            "status": "error",
            "file": file_path.name,
            "error": f"{type(exc).__name__}: {exc}",
        }


def iter_parallel_results(
    pool: Any,
    file_paths: list[Path],
    worker_count: int,
) -> Iterator[dict[str, Any]]:
    window_size = max(worker_count * CHUNKSIZE * 4, 1)
    for start in range(0, len(file_paths), window_size):
        batch = (str(path) for path in file_paths[start : start + window_size])
        yield from pool.imap(process_file, batch, chunksize=CHUNKSIZE)


def empty_block() -> dict[str, torch.Tensor]:
    """Create an empty shard block."""
    return {
        "joint_data": torch.empty((0, 2, 25, JOINT_DIM), dtype=torch.float32),
        "bone_data": torch.empty((0, 2, 25, BONE_DIM), dtype=torch.float32),
        "interaction_data": torch.empty((0, 51, INTERACTION_DIM), dtype=torch.float32),
        "orientation_data": torch.empty(
            (0, ORIENTATION_TOKENS, ORIENTATION_DIM),
            dtype=torch.float32,
        ),
        "joint_confidence_data": torch.empty((0, 2, 25), dtype=torch.float32),
        "person_mask_data": torch.empty((0, 2), dtype=torch.bool),
        "orientation_mask_data": torch.empty(
            (0, ORIENTATION_TOKENS),
            dtype=torch.bool,
        ),
        "offsets": torch.zeros((1,), dtype=torch.long),
        "labels": torch.empty((0,), dtype=torch.long),
    }


def pack_items(samples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Pack variable-length samples into one shard."""
    if not samples:
        return empty_block()

    joint_list = []
    bone_list = []
    interaction_list = []
    orientation_list = []
    joint_confidence_list = []
    person_mask_list = []
    orientation_mask_list = []
    offsets = [0]
    labels = []

    for sample in samples:
        length = int(sample["joint"].shape[0])
        if length <= 0:
            raise ValueError("Empty sequence found.")

        joint_list.append(sample["joint"].float().contiguous())
        bone_list.append(sample["bone"].float().contiguous())
        interaction_list.append(sample["interaction"].float().contiguous())
        orientation_list.append(sample["orientation"].float().contiguous())
        joint_confidence_list.append(sample["joint_confidence"].float().contiguous())
        person_mask_list.append(sample["person_mask"].bool().contiguous())
        orientation_mask_list.append(sample["orientation_mask"].bool().contiguous())

        offsets.append(offsets[-1] + length)
        labels.append(int(sample["label"]))

    return {
        "joint_data": torch.cat(joint_list, dim=0).contiguous(),
        "bone_data": torch.cat(bone_list, dim=0).contiguous(),
        "interaction_data": torch.cat(interaction_list, dim=0).contiguous(),
        "orientation_data": torch.cat(orientation_list, dim=0).contiguous(),
        "joint_confidence_data": torch.cat(joint_confidence_list, dim=0).contiguous(),
        "person_mask_data": torch.cat(person_mask_list, dim=0).contiguous(),
        "orientation_mask_data": torch.cat(orientation_mask_list, dim=0).contiguous(),
        "offsets": torch.tensor(offsets, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def save_shard(samples: list[dict[str, Any]], shard_root: Path, shard_idx: int) -> dict[str, str | int]:
    """Save one shard and return small metadata."""
    shard_name = f"shard_{shard_idx:05d}.pt"
    block = pack_items(samples)
    obj = {
        "storage_format": "packed_shard_v1",
        "shard_index": int(shard_idx),
        "num_samples": int(block["labels"].numel()),
        "total_frames": int(block["offsets"][-1].item()),
        "block": block,
    }
    save_pt(obj, shard_root / shard_name)
    return {
        "file": shard_name,
        "num_samples": int(obj["num_samples"]),
        "total_frames": int(obj["total_frames"]),
    }


def prepare_official_dataset() -> None:
    """Create split_meta.pt and shard files."""
    output_root = SAVE_ROOT / f"{PROTOCOL}_{DATA_VERSION}"
    shard_root = output_root / "shards"

    if output_root.exists():
        shutil.rmtree(output_root)
    shard_root.mkdir(parents=True, exist_ok=True)

    all_files = sorted(RAW_ROOT.rglob("*.skeleton"))
    missing_names = load_missing_names(MISSING_FILE) if MISSING_FILE else set()

    if missing_names:
        before = len(all_files)
        all_files = [p for p in all_files if p.stem not in missing_names]
        print(f"Missing list: {len(missing_names)} | files: {before} -> {len(all_files)}")

    if not all_files:
        raise RuntimeError(f"No .skeleton files found in {RAW_ROOT}")

    print(f"\nPreparing: {PROTOCOL}")
    print(f"Raw root: {RAW_ROOT}")
    print(f"Save root: {output_root}")
    print(f"Files: {len(all_files)}")
    worker_count = resolve_num_workers(NUM_WORKERS)
    start_method = resolve_start_method(START_METHOD)

    print(f"Shard size: {SHARD_SIZE}")
    print(
        f"CPU workers: {worker_count} | main threads: {MAIN_THREADS} | "
        f"threads/worker: {WORKER_THREADS} | chunksize: {CHUNKSIZE} | "
        f"start: {start_method}"
    )
    print(
        "Saved: large blocks with joint, bone, interaction, confidence, masks, "
        "labels, setup/subject IDs, split indices"
    )
    print(
        f"Feature dims: joint={JOINT_DIM}, bone={BONE_DIM}, "
        f"interaction={INTERACTION_DIM}, orientation={ORIENTATION_DIM}"
    )
    print("Not saved: acceleration, raw skeleton, RGB, depth, body metadata, source file names")

    action_to_class, class_to_action = build_label_mapping(NUM_CLASSES)

    current_samples = []
    shard_files = []
    index_map = []
    sample_labels = []
    sample_setup_ids = []
    sample_subject_ids = []
    train_indices = []
    test_indices = []
    bad_files = []
    skipped = 0
    total_frames = 0
    shard_idx = 0

    def flush() -> None:
        nonlocal current_samples, shard_idx, total_frames
        if not current_samples:
            return
        meta = save_shard(current_samples, shard_root, shard_idx)
        shard_files.append(meta)
        total_frames += int(meta["total_frames"])
        tqdm.write(f"Saved {meta['file']} | samples={meta['num_samples']} | frames={meta['total_frames']}")
        current_samples = []
        shard_idx += 1

    def consume_results(results: Any) -> None:
        nonlocal skipped
        iterator = tqdm(
            results,
            total=len(all_files),
            desc="Preprocessing",
            unit="file",
            **TQDM_STYLE,
        )
        for result in iterator:
            status = result["status"]
            if status == "skip":
                skipped += 1
                continue

            if status == "error":
                bad_files.append(f"{result['file']}\t{result['error']}")
                continue

            features = {
                name: torch.from_numpy(value)
                for name, value in result["features"].items()
            }
            label = int(result["label"])

            global_idx = len(sample_labels)
            local_idx = len(current_samples)

            features["label"] = label
            current_samples.append(features)
            index_map.append((int(shard_idx), int(local_idx)))
            sample_labels.append(label)
            sample_setup_ids.append(int(result["setup"]))
            sample_subject_ids.append(int(result["subject"]))

            if result["split"] == "train":
                train_indices.append(global_idx)
            else:
                test_indices.append(global_idx)

            if len(current_samples) >= SHARD_SIZE:
                flush()

    if worker_count == 1:
        configure_cpu_threads(WORKER_THREADS)
        consume_results(map(process_file, (str(path) for path in all_files)))
    else:
        context = mp.get_context(start_method)
        with context.Pool(
            processes=worker_count,
            initializer=configure_cpu_threads,
            initargs=(WORKER_THREADS,),
        ) as pool:
            configure_cpu_threads(MAIN_THREADS)
            results = iter_parallel_results(pool, all_files, worker_count)
            consume_results(results)

    flush()

    split_meta = {
        "protocol": PROTOCOL,
        "num_classes": NUM_CLASSES,
        "storage_format": "sharded_blocks",
        "data_version": DATA_VERSION,
        "shard_root": str(shard_root),
        "shard_files": shard_files,
        "index_map": index_map,
        "sample_labels": sample_labels,
        "sample_setup_ids": torch.tensor(sample_setup_ids, dtype=torch.uint8),
        "sample_subject_ids": torch.tensor(sample_subject_ids, dtype=torch.uint8),
        "train_indices": train_indices,
        "test_indices": test_indices,
        "action_to_class": action_to_class,
        "class_to_action": class_to_action,
        "feature_shapes": {
            "joint": ["T", 2, 25, JOINT_DIM],
            "bone": ["T", 2, 25, BONE_DIM],
            "interaction": ["T", 51, INTERACTION_DIM],
            "orientation": ["T", ORIENTATION_TOKENS, ORIENTATION_DIM],
            "joint_confidence": ["T", 2, 25],
            "orientation_mask": ["T", ORIENTATION_TOKENS],
        },
        "feature_description": {
            "joint": "xyz + velocity",
            "bone": "bone vector + length + velocity + adjacent cosine",
            "interaction": "relative vector + distance + velocity + extra",
            "orientation": "person-1 + person-2 + line + relative-angle tokens",
            "joint_confidence": "NTU tracking state mapped to 0.0, 0.5, 1.0",
            "note": "no acceleration; large blocks; normal global shuffle during training",
        },
        "total_samples": len(sample_labels),
        "total_frames": int(total_frames),
        "skipped_out_of_protocol": int(skipped),
    }

    save_pt(split_meta, output_root / "split_meta.pt")

    if bad_files:
        (output_root / "bad_files.txt").write_text("\n".join(bad_files), encoding="utf-8")

    print("\nDone.")
    print(f"Total samples: {len(sample_labels)}")
    print(f"Train/Test: {len(train_indices)} / {len(test_indices)}")
    print(f"Total frames: {total_frames}")
    print(f"Bad files: {len(bad_files)}")
    print(f"Output: {output_root}")


if __name__ == "__main__":
    prepare_official_dataset()
