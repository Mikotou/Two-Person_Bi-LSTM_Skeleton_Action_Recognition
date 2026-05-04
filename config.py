from pathlib import Path

SEED = 42
DEVICE = "cpu"

CONFIG = {
    "dataset_root": r"./ntu_preprocessed/single_person",
    "batch_size": 128,
    "hidden_size": 128,
    "num_layers": 1,
    "bidirectional": True,
    "dropout": 0.0,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "num_epochs": 20,
    "num_workers": 2,
    "use_standardization": True,
    "learning_curve_fractions": [0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
    "learning_curve_epochs": 5,
    "save_dir": "./outputs_bilstm_ntu120_windows",
    "use_tqdm": True,
}

def ensure_output_dirs(config: dict) -> None:
    Path(config["save_dir"]).mkdir(parents=True, exist_ok=True)