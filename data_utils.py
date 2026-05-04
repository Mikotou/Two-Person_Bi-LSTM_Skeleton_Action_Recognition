import random
from pathlib import Path

import numpy as np
import torch

def set_seed(seed: int)-> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_preprocessed_metadata(dataset_root: str):
    dataset_root_path = Path(dataset_root)

    split_meta = torch.load(dataset_root_path / "split_meta.pt", map_location="cpu")
    norm_stats = torch.load(dataset_root_path / "norm_stats.pt", map_location="cpu")

    train_records = split_meta["train_records"]
    val_records = split_meta["val_records"]
    action_to_class = split_meta["action_to_class"]
    class_to_action = split_meta["class_to_action"]

    feature_mean = norm_stats["feature_mean"]
    feature_std = norm_stats["feature_std"]

    return train_records, val_records, action_to_class, class_to_action, feature_mean, feature_std

def records_to_numpy_arrays(records):
    paths = np.asarray([r["path"] for r in records], dtype=np.str_)
    labels = np.asarray([r["class_idx"] for r in records], dtype=np.int64)
    return paths, labels

def worker_init_fn(worker_id: int, seed: int) -> None:
    worker_seed = seed + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)