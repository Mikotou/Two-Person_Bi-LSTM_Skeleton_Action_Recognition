import random
from collections.abc import Sequence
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


def stratified_train_val_split(
    dataset_obj: dict[str, Any],
    train_indices: Sequence[int],
    val_fraction: float = 0.10,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Split official train set into train and validation by class."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction should be in (0, 1), got {val_fraction}")

    rng = np.random.default_rng(seed)
    class_to_indices = {}

    # collect indices by action classes
    for idx in train_indices:
        label = int(dataset_obj["sample_labels"][int(idx)])
        class_to_indices.setdefault(label, []).append(int(idx))

    new_train_indices = []
    val_indices = []

    for _, indices in sorted(class_to_indices.items()):
        indices = np.array(indices, dtype=np.int64)
        rng.shuffle(indices)

        if len(indices) <= 1:
            n_val = 0
        else:
            n_val = int(round(len(indices) * val_fraction))
            # make sure at least 1 sample in the vald set if the num of the class's sample is less than 10
            # when the num of sample in train set is more than 1
            n_val = max(1, min(n_val, len(indices) - 1))

        val_indices.extend(indices[:n_val].tolist())
        new_train_indices.extend(indices[n_val:].tolist())

    rng.shuffle(new_train_indices)
    rng.shuffle(val_indices)

    if not val_indices:
        raise ValueError("Validation split is empty.")
    return new_train_indices, val_indices


def worker_init_fn(worker_id: int, seed: int) -> None:
    """Give each DataLoader worker a different seed."""
    worker_seed = seed + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)
