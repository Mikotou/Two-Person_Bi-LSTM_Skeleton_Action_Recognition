from pathlib import Path

SEED = 42
DEVICE = "cpu"

PROTOCOL = "ntu120_xset"  # "ntu120_xsub" or "ntu120_xset"
MODEL_VERSION = "v4.5"
DATA_VERSION = "v4.5"
PREPROCESS_ROOT = "./ntu_preprocessed"

CONFIG = {
    # Dataset paths.
    "protocol": PROTOCOL,
    "model_version": MODEL_VERSION,
    "data_version": DATA_VERSION,
    "raw_root": r"./skeleton_data",
    "preprocess_save_root": PREPROCESS_ROOT,
    "dataset_root": f"{PREPROCESS_ROOT}/{PROTOCOL}_{DATA_VERSION}",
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
    "local_temporal_kernels": (3, 5, 9),

    # Training settings.
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "num_epochs": 100,
    "early_stopping_patience": 6,
    "val_seed": SEED,
    "use_standardization": True,
    "cross_validation_folds": 4,
    "fold_search_candidates": 4096,
    "interaction_yaw_augmentation_degrees": 30.0,
    "interaction_pitch_augmentation_degrees": 15.0,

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

TQDM_STYLE = {
    "dynamic_ncols": True,
    "ascii": " \u2501",
    "colour": "green",
    "bar_format": "{desc} {n_fmt}/{total_fmt} {bar:28} {elapsed}<{remaining} {rate_inv_fmt}{postfix}",
}


def get_protocol_output_dir(save_dir: str, protocol: str) -> Path:
    """Return the output folder for the protocol."""
    name = protocol.lower()
    if "xsub" in name:
        return Path(save_dir) / "Xsub"
    if "xset" in name:
        return Path(save_dir) / "Xset"
    raise ValueError(f"Unsupported protocol: {protocol}")
