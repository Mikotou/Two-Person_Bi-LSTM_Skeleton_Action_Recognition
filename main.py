import multiprocessing as mp
from functools import partial
from pathlib import Path

import torch

from config import CONFIG, DEVICE, SEED, ensure_output_dirs, get_protocol_output_dir
from data_utils import (
    load_preprocessed_metadata,
    set_seed,
    stratified_train_val_split,
    worker_init_fn,
)
from dataset import NTUPTDataset, build_dataloader
from engine import train_model
from model import TwoPersonBiLSTMClassifier
from plots import plot_training_history


def main():
    set_seed(SEED)
    ensure_output_dirs(CONFIG)

    device = "cuda:0" if torch.cuda.is_available() else DEVICE
    print("Current device:", device)

    (
        dataset_obj,
        official_train_indices,
        official_test_indices,
        action_to_class,
        class_to_action,
        num_classes,
        protocol,
    ) = load_preprocessed_metadata(CONFIG["dataset_root"])

    output_dir = get_protocol_output_dir(CONFIG["save_dir"], protocol)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_indices, val_indices = stratified_train_val_split(
        dataset_obj=dataset_obj,
        train_indices=official_train_indices,
        val_fraction=CONFIG["val_fraction"],
        seed=CONFIG["val_seed"],
    )

    print(f"Protocol: {protocol}")
    print(f"Official training split samples: {len(official_train_indices)}")
    print(f"Actual training samples: {len(train_indices)}")
    print(f"Validation samples from official training split: {len(val_indices)}")
    print(f"Official test samples: {len(official_test_indices)}")
    print(f"Number of classes: {num_classes}")

    train_dataset = NTUPTDataset(
        dataset_obj=dataset_obj,
        indices=train_indices,
        standardize=CONFIG["use_standardization"],
    )

    val_dataset = NTUPTDataset(
        dataset_obj=dataset_obj,
        indices=val_indices,
        standardize=CONFIG["use_standardization"],
    )

    test_dataset = NTUPTDataset(
        dataset_obj=dataset_obj,
        indices=official_test_indices,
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

    test_loader = build_dataloader(
        dataset=test_dataset,
        config=CONFIG,
        device=device,
        shuffle=False,
        worker_init=init_worker,
    )

    # 每个人每帧：
    # joint feature = 25 * 3 = 75
    # bone feature  = 25 * 3 = 75
    # total input_size = 150
    input_size = 25 * 3 * 2

    model = TwoPersonBiLSTMClassifier(
        input_size=input_size,
        hidden_size=CONFIG["hidden_size"],
        num_layers=CONFIG["num_layers"],
        num_classes=num_classes,
        bidirectional=CONFIG["bidirectional"],
        dropout=CONFIG["dropout"],
        share_person_streams=CONFIG["share_person_streams"],
    ).to(device)

    print(model)

    model, history, best_val_acc, final_test_loss, final_test_acc = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        num_epochs=CONFIG["num_epochs"],
        lr=CONFIG["lr"],
        weight_decay=CONFIG["weight_decay"],
        device=device,
        use_tqdm=CONFIG["use_tqdm"],

        # Learning rate scheduler.
        scheduler_type=CONFIG["scheduler_type"],
        scheduler_monitor=CONFIG["scheduler_monitor"],
        scheduler_factor=CONFIG["scheduler_factor"],
        scheduler_patience=CONFIG["scheduler_patience"],
        scheduler_threshold=CONFIG["scheduler_threshold"],
        scheduler_min_lr=CONFIG["scheduler_min_lr"],

        # Best model selection.
        best_acc_eps=CONFIG["best_acc_eps"],
        best_loss_eps=CONFIG["best_loss_eps"],
    )

    print("\nTraining finished.")
    print(f"Best validation Top-1 accuracy: {best_val_acc:.4f}")
    print(f"Final official test Top-1 accuracy: {final_test_acc:.4f}")

    plot_training_history(
        history,
        save_path=str(output_dir / "training_history.png"),
    )

    save_payload = {
        "model_state_dict": model.state_dict(),
        "action_to_class": action_to_class,
        "class_to_action": class_to_action,
        "num_classes": num_classes,
        "protocol": protocol,
        "config": CONFIG,
        "best_val_acc": best_val_acc,
        "best_val_loss": history.get("best_val_loss"),
        "best_epoch": history.get("best_epoch"),
        "final_official_test_loss": final_test_loss,
        "final_official_test_acc": final_test_acc,
        "history": history,
        "model_name": "TwoPersonBiLSTMClassifier_joint_bone_fusion",
        "input_description": "T x 2 x 25 x 3 -> per-person joint+bone feature -> T x 2 x 150",
    }

    save_path = output_dir / f"two_person_bilstm_{protocol}.pth"
    torch.save(save_payload, save_path)

    print(f"Model and results saved to: {save_path}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
