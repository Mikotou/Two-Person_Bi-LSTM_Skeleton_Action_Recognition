import shutil
from pathlib import Path
from typing import Any

import torch
from tqdm.auto import tqdm

from bone_feature import build_bone_stream
from config import CONFIG, SEED
from data_utils import set_seed
from feature_utils import compute_velocity, two_person_valid_mask
from interaction_feature import build_interaction_stream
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
MISSING_FILE = Path(CONFIG["missing_file"]) if CONFIG.get("missing_file") else None

# Fixed no-acceleration V3 feature sizes.
JOINT_DIM = 6          # xyz 3 + velocity 3
BONE_DIM = 8           # vector 3 + length 1 + velocity 3 + adjacent cosine 1
INTERACTION_DIM = 8    # relation 3 + distance 1 + velocity 3 + extra 1

TQDM_STYLE = {
    "dynamic_ncols": True,
    "ascii": " \u2501",
    "colour": "green",
    "bar_format": "{desc} {n_fmt}/{total_fmt} {bar:28} {elapsed}<{remaining} {rate_inv_fmt}{postfix}",
}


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
    interaction, interaction_mask = build_interaction_stream(
        raw_x,
        person_mask,
        joint_confidence,
    )

    return {
        "joint": joint.contiguous(),
        "bone": bone.contiguous(),
        "interaction": interaction.contiguous(),
        "joint_confidence": joint_confidence.float().contiguous(),
        "person_mask": person_mask.contiguous(),
        "interaction_mask": interaction_mask.contiguous(),
    }


def empty_block() -> dict[str, torch.Tensor]:
    """Create an empty shard block."""
    return {
        "joint_data": torch.empty((0, 2, 25, JOINT_DIM), dtype=torch.float32),
        "bone_data": torch.empty((0, 2, 25, BONE_DIM), dtype=torch.float32),
        "interaction_data": torch.empty((0, 52, INTERACTION_DIM), dtype=torch.float32),
        "joint_confidence_data": torch.empty((0, 2, 25), dtype=torch.float32),
        "person_mask_data": torch.empty((0, 2), dtype=torch.bool),
        "interaction_mask_data": torch.empty((0,), dtype=torch.bool),
        "offsets": torch.zeros((1,), dtype=torch.long),
        "lengths": torch.empty((0,), dtype=torch.long),
        "labels": torch.empty((0,), dtype=torch.long),
    }


def pack_items(samples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Pack variable-length samples into one shard."""
    if not samples:
        return empty_block()

    joint_list = []
    bone_list = []
    interaction_list = []
    joint_confidence_list = []
    person_mask_list = []
    interaction_mask_list = []
    offsets = [0]
    lengths = []
    labels = []

    for sample in samples:
        length = int(sample["joint"].shape[0])
        if length <= 0:
            raise ValueError("Empty sequence found.")

        joint_list.append(sample["joint"].float().contiguous())
        bone_list.append(sample["bone"].float().contiguous())
        interaction_list.append(sample["interaction"].float().contiguous())
        joint_confidence_list.append(sample["joint_confidence"].float().contiguous())
        person_mask_list.append(sample["person_mask"].bool().contiguous())
        interaction_mask_list.append(sample["interaction_mask"].bool().contiguous())

        offsets.append(offsets[-1] + length)
        lengths.append(length)
        labels.append(int(sample["label"]))

    return {
        "joint_data": torch.cat(joint_list, dim=0).contiguous(),
        "bone_data": torch.cat(bone_list, dim=0).contiguous(),
        "interaction_data": torch.cat(interaction_list, dim=0).contiguous(),
        "joint_confidence_data": torch.cat(joint_confidence_list, dim=0).contiguous(),
        "person_mask_data": torch.cat(person_mask_list, dim=0).contiguous(),
        "interaction_mask_data": torch.cat(interaction_mask_list, dim=0).contiguous(),
        "offsets": torch.tensor(offsets, dtype=torch.long),
        "lengths": torch.tensor(lengths, dtype=torch.long),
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
    set_seed(SEED)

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
    print(f"Large block size: {SHARD_SIZE}")
    print("Saved: large blocks with joint, bone, interaction, confidence, masks, labels, split indices")
    print(f"Feature dims: joint={JOINT_DIM}, bone={BONE_DIM}, interaction={INTERACTION_DIM}")
    print("Not saved: acceleration, raw skeleton, RGB, depth, body metadata, source file names")

    action_to_class, class_to_action = build_label_mapping(NUM_CLASSES)

    current_samples = []
    shard_files = []
    index_map = []
    sample_labels = []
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

    for file_path in tqdm(all_files, desc="Preprocessing", unit="file", **TQDM_STYLE):
        try:
            meta = parse_sample_name(file_path)
            action_id = int(meta["action"])
            if action_id < 1 or action_id > NUM_CLASSES:
                skipped += 1
                continue

            raw_x, skeleton_info = read_two_person_xyz(file_path)
            features = build_features(raw_x, skeleton_info["joint_confidence"])
            label = action_id - 1
            split = official_split(meta, PROTOCOL)

            global_idx = len(sample_labels)
            local_idx = len(current_samples)

            features["label"] = int(label)
            current_samples.append(features)
            index_map.append((int(shard_idx), int(local_idx)))
            sample_labels.append(int(label))

            if split == "train":
                train_indices.append(global_idx)
            else:
                test_indices.append(global_idx)

            if len(current_samples) >= SHARD_SIZE:
                flush()

        except Exception as exc:
            bad_files.append(f"{Path(file_path).name}	{exc}")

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
        "train_indices": train_indices,
        "test_indices": test_indices,
        "action_to_class": action_to_class,
        "class_to_action": class_to_action,
        "feature_shapes": {
            "joint": ["T", 2, 25, JOINT_DIM],
            "bone": ["T", 2, 25, BONE_DIM],
            "interaction": ["T", 52, INTERACTION_DIM],
            "joint_confidence": ["T", 2, 25],
        },
        "feature_description": {
            "joint": "xyz + velocity",
            "bone": "bone vector + length + velocity + adjacent cosine",
            "interaction": "relative vector + distance + velocity + extra + relative orientation token",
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
