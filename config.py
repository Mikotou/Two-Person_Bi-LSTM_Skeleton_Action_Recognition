from pathlib import Path
from typing import Any

SEED = 42
DEVICE = "cpu"

PROTOCOL = "ntu120_xset"  # "ntu120_xsub" or "ntu120_xset"
DATA_VERSION = "v3.2_largeblocks_noacc_mixed"

CONFIG = {
    # Dataset paths.
    "protocol": PROTOCOL,
    "data_version": DATA_VERSION,
    "raw_root": r"./skeleton data",
    "preprocess_save_root": r"./ntu_preprocessed",
    "dataset_root": f"./ntu_preprocessed/{PROTOCOL}_{DATA_VERSION}",
    "missing_file": r"./NTU_RGBD120_samples_with_missing_skeletons.txt",

    # Large-block preprocessing.
    # 8192 gives about 14 files for NTU120. If preprocessing is killed, use 4096.
    "preprocess_shard_size": 8192,

    # Reading mode.
    # Preload all blocks once, then use normal random batches.
    # This is closer to the old one-file training behavior.
    "preload_shards": True,
    "shard_cache_size": 2,
    "use_shard_batch_sampler": False,

    # DataLoader settings.
    # Keep workers at 0 when preload_shards=True to avoid copying large tensors.
    "train_num_workers": 0,
    "eval_num_workers": 0,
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

    # Training settings.
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "num_epochs": 30,
    "val_fraction": 0.10,
    "val_seed": SEED,
    "use_standardization": True,

    # Scheduler settings.
    "scheduler_type": "plateau",
    "scheduler_monitor": "val_loss",
    "scheduler_factor": 0.5,
    "scheduler_patience": 2,
    "scheduler_threshold": 1e-4,
    "scheduler_min_lr": 1e-6,

    # Best checkpoint rule.
    "best_acc_eps": 1e-6,
    "best_loss_eps": 1e-6,

    # Output settings.
    "save_dir": "./outputs_v3_largeblocks_noacc_mixed",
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
