from pathlib import Path

SEED = 42
DEVICE = "cpu"

CONFIG = {

    # "ntu120_xsub"
    # "ntu120_xset"
    "protocol": "ntu120_xset",

    "dataset_root": r"./ntu_preprocessed/ntu120_xset",

    "batch_size": 512,
    "hidden_size": 128,
    "num_layers": 1,
    "bidirectional": True,
    "dropout": 0.3,

    "share_person_streams": True,

    "lr": 1e-3,
    "weight_decay": 1e-4,
    "num_epochs": 30,
    "num_workers": 0,

    # Learning rate scheduler.
    # AdamW + ReduceLROnPlateau monitored by validation loss.
    "scheduler_type": "plateau",
    "scheduler_monitor": "val_acc",
    "scheduler_factor": 0.5,
    "scheduler_patience": 3,
    "scheduler_threshold": 1e-4,
    "scheduler_min_lr": 1e-6,

    # primary metric: validation Top-1 accuracy
    # 2nd metric: validation loss
    "best_acc_eps": 1e-6,
    "best_loss_eps": 1e-6,

    "val_fraction": 0.10,
    "val_seed": SEED,

    "use_standardization": False,

    "save_dir": "./outputs_v2.2",
    "use_tqdm": True,
}


def ensure_output_dirs(config: dict) -> None:
    """
    Create the base output directory and the two protocol-specific subdirectories.
    """
    base_dir = Path(config["save_dir"])
    base_dir.mkdir(parents=True, exist_ok=True)

    (base_dir / "Xsub").mkdir(parents=True, exist_ok=True)
    (base_dir / "Xset").mkdir(parents=True, exist_ok=True)


def get_protocol_output_dir(save_dir: str, protocol: str) -> Path:
    """
    Return the output subdirectory according to the protocol name.
    """
    protocol_lower = protocol.lower()

    if "xsub" in protocol_lower:
        return Path(save_dir) / "Xsub"

    if "xset" in protocol_lower:
        return Path(save_dir) / "Xset"

    raise ValueError(
        f"Unsupported protocol for output directory selection: {protocol}. "
        "Expected protocol containing 'xsub' or 'xset'."
    )