import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypedDict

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
) -> dict[str, Any]:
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

    return meta


class ValidationFold(TypedDict):
    fold: int
    train_indices: list[int]
    val_indices: list[int]
    val_group_ids: list[int]


def _candidate_partition_score(
    group_class_counts: np.ndarray,
    group_sizes: np.ndarray,
    total_class_counts: np.ndarray,
    partition: tuple[tuple[int, ...], ...],
) -> tuple:
    active_classes = total_class_counts > 0
    total_samples = int(group_sizes.sum())
    target_fraction = 1.0 / len(partition)
    missing_train = 0
    missing_val = 0
    sample_deviation = []
    class_deviation = []
    for selected_rows in partition:
        row_ids = list(selected_rows)
        val_class_counts = group_class_counts[row_ids].sum(axis=0)
        train_class_counts = total_class_counts - val_class_counts
        class_ratios = val_class_counts[active_classes] / total_class_counts[active_classes]
        missing_train += int(np.count_nonzero(train_class_counts[active_classes] == 0))
        missing_val += int(np.count_nonzero(val_class_counts[active_classes] == 0))
        sample_deviation.append(
            abs(group_sizes[row_ids].sum() / total_samples - target_fraction)
        )
        class_deviation.append(float(np.mean(abs(class_ratios - target_fraction))))
    return (
        missing_train,
        missing_val,
        float(max(sample_deviation)),
        float(np.mean(class_deviation)),
        partition,
    )


def _select_group_folds(
    labels: np.ndarray,
    groups: np.ndarray,
    num_folds: int,
    seed: int,
    search_candidates: int,
) -> list[np.ndarray]:
    unique_groups, group_rows = np.unique(groups, return_inverse=True)
    if num_folds < 2:
        raise ValueError("cross_validation_folds must be at least 2.")
    if len(unique_groups) < num_folds:
        raise ValueError(
            f"Need at least {num_folds} training groups, got {len(unique_groups)}."
        )
    if search_candidates <= 0:
        raise ValueError("fold_search_candidates must be positive.")

    rng = np.random.default_rng(seed)
    num_classes = int(labels.max()) + 1
    group_class_counts = np.zeros((len(unique_groups), num_classes), dtype=np.int64)
    np.add.at(group_class_counts, (group_rows, labels), 1)
    group_sizes = np.bincount(group_rows, minlength=len(unique_groups))
    total_class_counts = group_class_counts.sum(axis=0)
    candidates: set[tuple[tuple[int, ...], ...]] = set()

    def add_candidate(order: np.ndarray) -> None:
        folds = tuple(
            sorted(
                tuple(sorted(int(row) for row in fold))
                for fold in np.array_split(order, num_folds)
            )
        )
        candidates.add(folds)

    add_candidate(np.arange(len(unique_groups), dtype=np.int64))
    target_candidates = max(1, int(search_candidates))
    attempts = 0
    while len(candidates) < target_candidates and attempts < target_candidates * 4:
        add_candidate(rng.permutation(len(unique_groups)))
        attempts += 1

    best_partition = min(
        candidates,
        key=lambda partition: _candidate_partition_score(
            group_class_counts,
            group_sizes,
            total_class_counts,
            partition,
        ),
    )
    return [unique_groups[list(rows)] for rows in best_partition]


def protocol_group_kfold_splits(
    dataset_obj: dict[str, Any],
    train_indices: Sequence[int],
    num_folds: int = 4,
    seed: int = 42,
    search_candidates: int = 4096,
) -> tuple[list[ValidationFold], str]:
    """Build disjoint protocol-aware validation folds inside official training data."""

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
    group_folds = _select_group_folds(
        labels=labels,
        groups=groups,
        num_folds=num_folds,
        seed=seed,
        search_candidates=search_candidates,
    )
    folds: list[ValidationFold] = []
    for fold_idx, val_groups in enumerate(group_folds, start=1):
        val_mask = np.isin(groups, val_groups)
        fold_train_indices = indices[~val_mask].tolist()
        fold_val_indices = indices[val_mask].tolist()
        rng = np.random.default_rng(seed + fold_idx)
        rng.shuffle(fold_train_indices)
        rng.shuffle(fold_val_indices)
        folds.append({
            "fold": fold_idx,
            "train_indices": fold_train_indices,
            "val_indices": fold_val_indices,
            "val_group_ids": sorted(int(value) for value in val_groups),
        })

    assigned_groups = sorted(
        group_id
        for fold in folds
        for group_id in fold["val_group_ids"]
    )
    if assigned_groups != sorted(int(value) for value in np.unique(groups)):
        raise RuntimeError("Validation folds do not cover each training group exactly once.")
    return folds, group_name


def worker_init_fn(worker_id: int, seed: int, num_threads: int = 1) -> None:
    """Give each DataLoader worker a different seed."""
    worker_seed = seed + worker_id
    torch.set_num_threads(max(1, int(num_threads)))
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)
