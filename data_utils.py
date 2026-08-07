import random
from collections.abc import Sequence
from itertools import combinations
from math import comb
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Fix random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_torch_load(path: str | Path, map_location: str | torch.device = "cpu") -> Any:
    """Load a torch file."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_preprocessed_metadata(
    dataset_root: str,
) -> tuple[dict[str, Any], list[int], list[int], dict[int, int], dict[int, int], int, str]:
    """Load sharded dataset metadata."""
    root = Path(dataset_root)
    split_meta_path = root / "split_meta.pt"
    if not split_meta_path.exists():
        raise FileNotFoundError(
            f"Cannot find {split_meta_path}. Run python data_preprocess.py first."
        )

    meta = safe_torch_load(split_meta_path, map_location="cpu")
    meta["shard_root"] = str((root / "shards").resolve())
    if meta.get("storage_format") != "sharded_blocks":
        raise ValueError("This optimized project only supports sharded_blocks.")

    meta["shard_cache_size"] = int(meta.get("shard_cache_size", 2))
    return (
        meta,
        meta["train_indices"],
        meta["test_indices"],
        meta["action_to_class"],
        meta["class_to_action"],
        meta["num_classes"],
        meta["protocol"],
    )


def _select_validation_groups(
    labels: np.ndarray,
    groups: np.ndarray,
    val_fraction: float,
    seed: int,
) -> np.ndarray:
    unique_groups, group_rows = np.unique(groups, return_inverse=True)
    if len(unique_groups) < 2:
        raise ValueError("At least two training groups are required.")

    num_val_groups = int(round(len(unique_groups) * val_fraction))
    num_val_groups = max(1, min(num_val_groups, len(unique_groups) - 1))

    num_classes = int(labels.max()) + 1
    group_class_counts = np.zeros((len(unique_groups), num_classes), dtype=np.int64)
    np.add.at(group_class_counts, (group_rows, labels), 1)
    group_sizes = np.bincount(group_rows, minlength=len(unique_groups))
    group_to_row = {int(group_id): row for row, group_id in enumerate(unique_groups)}
    total_class_counts = group_class_counts.sum(axis=0)
    active_classes = total_class_counts > 0
    candidate_count = comb(len(unique_groups), num_val_groups)

    if candidate_count <= 10000:
        candidates = combinations(unique_groups.tolist(), num_val_groups)
    else:
        rng = np.random.default_rng(seed)
        candidate_set = set()
        while len(candidate_set) < min(4096, candidate_count):
            selected = rng.choice(unique_groups, size=num_val_groups, replace=False)
            candidate_set.add(tuple(sorted(int(value) for value in selected)))
        candidates = sorted(candidate_set)

    best_score = None
    best_groups = None
    for candidate in candidates:
        selected_rows = [group_to_row[int(group_id)] for group_id in candidate]
        val_class_counts = group_class_counts[selected_rows].sum(axis=0)
        train_class_counts = total_class_counts - val_class_counts
        class_ratios = val_class_counts[active_classes] / total_class_counts[active_classes]
        val_sample_fraction = group_sizes[selected_rows].sum() / len(labels)
        score = (
            int(np.count_nonzero(train_class_counts[active_classes] == 0)),
            int(np.count_nonzero(val_class_counts[active_classes] == 0)),
            float(abs(val_sample_fraction - val_fraction)),
            float(np.mean(abs(class_ratios - val_fraction))),
            tuple(int(value) for value in candidate),
        )
        if best_score is None or score < best_score:
            best_score = score
            best_groups = candidate

    return np.asarray(best_groups, dtype=np.int64)


def protocol_group_train_val_split(
    dataset_obj: dict[str, Any],
    train_indices: Sequence[int],
    val_fraction: float = 0.10,
    seed: int = 42,
) -> tuple[list[int], list[int], str, list[int]]:
    """Split official training data by setup for Xset and subject for Xsub."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction should be in (0, 1), got {val_fraction}")

    protocol = str(dataset_obj["protocol"]).lower()
    if protocol == "ntu120_xset":
        group_name = "setup"
        group_values = dataset_obj["sample_setup_ids"]
    elif protocol == "ntu120_xsub":
        group_name = "subject"
        group_values = dataset_obj["sample_subject_ids"]
    else:
        raise ValueError(f"Unsupported protocol: {protocol}")

    indices = np.asarray(train_indices, dtype=np.int64)
    labels = np.asarray(
        [int(dataset_obj["sample_labels"][int(idx)]) for idx in indices],
        dtype=np.int64,
    )
    groups = np.asarray(
        [int(group_values[int(idx)]) for idx in indices],
        dtype=np.int64,
    )
    val_groups = _select_validation_groups(labels, groups, val_fraction, seed)
    val_mask = np.isin(groups, val_groups)

    new_train_indices = indices[~val_mask].tolist()
    val_indices = indices[val_mask].tolist()
    rng = np.random.default_rng(seed)
    rng.shuffle(new_train_indices)
    rng.shuffle(val_indices)

    return new_train_indices, val_indices, group_name, val_groups.tolist()


def worker_init_fn(worker_id: int, seed: int, num_threads: int = 1) -> None:
    """Give each DataLoader worker a different seed."""
    worker_seed = seed + worker_id
    torch.set_num_threads(max(1, int(num_threads)))
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)
