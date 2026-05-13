import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_torch_load(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_preprocessed_metadata(dataset_root: str):
    dataset_root_path = Path(dataset_root)

    split_meta_path = dataset_root_path / "split_meta.pt"
    dataset_path = dataset_root_path / "dataset.pt"

    if not split_meta_path.exists():
        raise FileNotFoundError(f"Cannot find split_meta.pt: {split_meta_path}")

    if not dataset_path.exists():
        raise FileNotFoundError(f"Cannot find dataset.pt: {dataset_path}")

    split_meta = safe_torch_load(split_meta_path, map_location="cpu")
    dataset_obj = safe_torch_load(dataset_path, map_location="cpu")

    train_indices = split_meta["train_indices"]
    test_indices = split_meta["test_indices"]

    action_to_class = split_meta["action_to_class"]
    class_to_action = split_meta["class_to_action"]
    num_classes = split_meta["num_classes"]
    protocol = split_meta["protocol"]

    return (
        dataset_obj,
        train_indices,
        test_indices,
        action_to_class,
        class_to_action,
        num_classes,
        protocol,
    )


def stratified_train_val_split(
    dataset_obj: dict,
    train_indices,
    val_fraction: float = 0.10,
    seed: int = 42,
):
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction should be in (0, 1), got {val_fraction}")

    samples = dataset_obj["samples"]
    rng = np.random.default_rng(seed)

    class_to_indices = {}
    #Group the samples in the official training set according to action categories.
    for idx in train_indices:
        label = int(samples[int(idx)]["label"])
        class_to_indices.setdefault(label, []).append(int(idx))

    new_train_indices = []
    val_indices = []

    for label, indices in sorted(class_to_indices.items()):
        indices = np.array(indices, dtype=np.int64)
        rng.shuffle(indices)

        if len(indices) <= 1:
            n_val = 0
        else:
            n_val = int(round(len(indices) * val_fraction))
            n_val = max(1, n_val)
            n_val = min(n_val, len(indices) - 1)

        val_indices.extend(indices[:n_val].tolist())
        new_train_indices.extend(indices[n_val:].tolist())

    rng.shuffle(new_train_indices)
    rng.shuffle(val_indices)

    if len(val_indices) == 0:
        raise ValueError(
            "Validation split is empty. Increase the number of training samples "
            "or adjust val_fraction."
        )

    return new_train_indices, val_indices


def worker_init_fn(worker_id: int, seed: int) -> None:
    worker_seed = seed + worker_id

    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)