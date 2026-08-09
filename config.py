from pathlib import Path
from typing import Any

SEED = 42
DEVICE = "cpu"

PROTOCOL = "ntu120_xset"  # "ntu120_xsub" or "ntu120_xset"
MODEL_VERSION = "v4.2"
DATA_VERSION = "v3.6"

CONFIG = {
    # Dataset paths.
    "protocol": PROTOCOL,
    "model_version": MODEL_VERSION,
    "data_version": DATA_VERSION,
    "raw_root": r"./skeleton_data",
    "preprocess_save_root": r"./ntu_preprocessed",
    "dataset_root": f"./ntu_preprocessed/{PROTOCOL}_{DATA_VERSION}",
    "missing_file": r"./NTU_RGBD120_samples_with_missing_skeletons.txt",

    "preprocess_shard_size": 4096,
    "preprocess_num_workers": 0,
    "preprocess_main_threads": 4,
    "preprocess_worker_threads": 1,
    "preprocess_chunksize": 4,
    "preprocess_start_method": "fork",

    "preload_shards": True,
    "shard_cache_size": 2,
    "use_length_bucket_sampler": True,
    "length_bucket_size_multiplier": 20,
    "use_shard_batch_sampler": False,

    # DataLoader settings.
    "train_num_workers": 2,
    "eval_num_workers": 2,
    "dataloader_worker_threads": 1,
    "prefetch_factor": 2,
    "use_spawn_context": False,

    # Model settings.
    "batch_size": 64,
    "hidden_size": 128,
    "num_layers": 1,
    "bidirectional": True,
    "dropout": 0.3,
    "d_model": 64,
    "self_attn_nhead": 4,
    "stream_attn_nhead": 1,
    "local_d_model": 64,
    "local_attn_nhead": 4,
    "local_ffn_dim": 128,
    "local_lstm_hidden_size": 32,
    "local_lstm_num_layers": 1,
    "local_window_size": 64,
    "local_window_stride": 32,
    "local_window_samples": 32,

    # Training settings.
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "num_epochs": 100,
    "early_stopping_patience": 6,
    "val_fraction": 0.10,
    "val_seed": SEED,
    "use_standardization": True,

    # Scheduler settings.
    "scheduler_type": "plateau",
    "scheduler_monitor": "val_loss",
    "scheduler_factor": 0.5,
    "scheduler_patience": 3,
    "scheduler_threshold": 1e-4,
    "scheduler_min_lr": 1e-6,

    # Best checkpoint rule.
    "best_acc_eps": 1e-6,
    "best_loss_eps": 1e-6,

    # Output settings.
    "save_dir": f"./outputs_{MODEL_VERSION}",
    "use_tqdm": True,
}


def ensure_output_dirs(config: dict[str, Any]) -> None:
    """Create output folders."""
    base_dir = Path(config["save_dir"])
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "Xsub").mkdir(parents=True, exist_ok=True)
    (base_dir / "Xset").mkdir(parents=True, exist_ok=True)


def get_protocol_output_dir(save_dir: str, protocol: str) -> Path:
    """Return the output folder for the protocol."""
    name = protocol.lower()
    if "xsub" in name:
        return Path(save_dir) / "Xsub"
    if "xset" in name:
        return Path(save_dir) / "Xset"
    raise ValueError(f"Unsupported protocol: {protocol}")
