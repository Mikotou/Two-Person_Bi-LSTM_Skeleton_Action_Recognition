import multiprocessing as mp
from functools import partial
from pathlib import Path

import torch

from config import CONFIG, DEVICE, SEED, ensure_output_dirs
from data_utils import load_preprocessed_metadata, records_to_numpy_arrays, set_seed, worker_init_fn
from dataset import NTUPTDataset, build_dataloader
from engine import train_model
from experiments import run_learning_curve_experiment
from model import BiLSTMClassifier
from plots import plot_learning_curve, plot_training_history


def main():
    set_seed(SEED)
    ensure_output_dirs(CONFIG)

    device = "cuda:0" if torch.cuda.is_available() else DEVICE
    print("Current device:", device)

    (
        train_records,
        val_records,
        action_to_class,
        class_to_action,
        feature_mean,
        feature_std,
    ) = load_preprocessed_metadata(CONFIG["dataset_root"])

    train_paths, train_labels = records_to_numpy_arrays(train_records)
    val_paths, val_labels = records_to_numpy_arrays(val_records)

    print(f"Training samples: {len(train_paths)}")
    print(f"Validation samples: {len(val_paths)}")
    print(f"Number of classes: {len(action_to_class)}")

    train_dataset = NTUPTDataset(
        train_paths,
        train_labels,
        mean=feature_mean,
        std=feature_std,
        standardize=CONFIG["use_standardization"],
    )
    val_dataset = NTUPTDataset(
        val_paths,
        val_labels,
        mean=feature_mean,
        std=feature_std,
        standardize=CONFIG["use_standardization"],
    )

    init_worker = partial(worker_init_fn, seed=SEED)

    train_loader = build_dataloader(
        dataset=train_dataset,
        config=CONFIG,
        device=device,
        shuffle=True,
        worker_init=init_worker,
    )
    val_loader = build_dataloader(
        dataset=val_dataset,
        config=CONFIG,
        device=device,
        shuffle=False,
        worker_init=init_worker,
    )

    num_classes = len(action_to_class)
    input_size = 25 * 3

    model = BiLSTMClassifier(
        input_size=input_size,
        hidden_size=CONFIG["hidden_size"],
        num_layers=CONFIG["num_layers"],
        num_classes=num_classes,
        bidirectional=CONFIG["bidirectional"],
        dropout=CONFIG["dropout"],
    ).to(device)

    model, history, best_val_acc = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=CONFIG["num_epochs"],
        lr=CONFIG["lr"],
        weight_decay=CONFIG["weight_decay"],
        device=device,
        use_tqdm=CONFIG["use_tqdm"],
    )

    print(f"\nFull training finished. Best validation accuracy: {best_val_acc:.4f}")

    plot_training_history(
        history,
        save_path=str(Path(CONFIG["save_dir"]) / "training_history.png"),
    )

    curve_results = run_learning_curve_experiment(
        train_paths=train_paths,
        train_labels=train_labels,
        val_dataset=val_dataset,
        mean=feature_mean,
        std=feature_std,
        input_size=input_size,
        num_classes=num_classes,
        config=CONFIG,
        device=device,
        worker_init=init_worker,
    )

    plot_learning_curve(
        curve_results,
        save_path=str(Path(CONFIG["save_dir"]) / "learning_curve.png"),
    )

    save_payload = {
        "model_state_dict": model.state_dict(),
        "action_to_class": action_to_class,
        "class_to_action": class_to_action,
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "config": CONFIG,
        "best_val_acc": best_val_acc,
        "curve_results": curve_results,
        "history": history,
    }

    save_path = Path(CONFIG["save_dir"]) / "bilstm_single_person_ntu120_windows.pth"
    torch.save(save_payload, save_path)

    print(f"Model and results saved to: {save_path}")

if __name__ == "__main__":
    mp.freeze_support()
    main()