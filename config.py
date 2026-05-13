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

    "val_fraction": 0.10,
    "val_seed": SEED,

    "use_standardization": False,

    "save_dir": "./outputs_v2",
    "use_tqdm": True,
}


def ensure_output_dirs(config: dict) -> None:
    Path(config["save_dir"]).mkdir(parents=True, exist_ok=True)