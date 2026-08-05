from functools import partial

import torch

from config import CONFIG, DEVICE, SEED, ensure_output_dirs, get_protocol_output_dir
from data_utils import (
    load_preprocessed_metadata,
    set_seed,
    stratified_train_val_split,
    worker_init_fn,
)
from dataset import (
    NTUPTDataset,
    build_dataloader,
    compute_stream_standardization_stats,
    preload_all_shards,
)
from engine import train_model
from model import ThreeStreamsSelfAttention_BiLSTM_Classifier
from plots import plot_training_history


def main() -> None:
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

    dataset_obj["shard_cache_size"] = int(CONFIG.get("shard_cache_size", 2))

    feature_shapes = dataset_obj.get("feature_shapes", {})
    joint_channels = int(feature_shapes.get("joint", ["T", 2, 25, 6])[-1])
    bone_channels = int(feature_shapes.get("bone", ["T", 2, 25, 8])[-1])
    interaction_channels = int(feature_shapes.get("interaction", ["T", 51, 8])[-1])

    expected_channels = (6, 8, 8)
    actual_channels = (joint_channels, bone_channels, interaction_channels)
    if actual_channels != expected_channels:
        raise ValueError(
            "This no-acc project expects feature channels "
            f"joint/bone/interaction={expected_channels}, but got {actual_channels}. "
            "Please rerun python data_preprocess.py with this code."
        )

    if CONFIG.get("preload_shards", True):
        print("\nPreload mode: ON")
        print("Use train_num_workers=0 and eval_num_workers=0 to avoid copying large tensors.")
        preload_all_shards(dataset_obj, show_progress=CONFIG.get("use_tqdm", True))

    output_dir = get_protocol_output_dir(CONFIG["save_dir"], protocol)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_indices, val_indices = stratified_train_val_split(
        dataset_obj=dataset_obj,
        train_indices=official_train_indices,
        val_fraction=CONFIG["val_fraction"],
        seed=CONFIG["val_seed"],
    )

    print(f"Protocol: {protocol}")
    print(f"Official train samples: {len(official_train_indices)}")
    print(f"Actual train samples: {len(train_indices)}")
    print(f"Validation samples: {len(val_indices)}")
    print(f"Official test samples: {len(official_test_indices)}")
    print(f"Classes: {num_classes}")
    print(f"Feature channels: joint={joint_channels}, bone={bone_channels}, interaction={interaction_channels}")
    print(f"Global random batches: {not CONFIG.get('use_shard_batch_sampler', False)}")

    standardization_stats = None
    if CONFIG["use_standardization"]:
        standardization_stats = compute_stream_standardization_stats(
            dataset_obj=dataset_obj,
            train_indices=train_indices,
            use_tqdm=CONFIG["use_tqdm"],
        )

    train_dataset = NTUPTDataset(
        dataset_obj=dataset_obj,
        indices=train_indices,
        standardize=CONFIG["use_standardization"],
        standardization_stats=standardization_stats,
    )
    val_dataset = NTUPTDataset(
        dataset_obj=dataset_obj,
        indices=val_indices,
        standardize=CONFIG["use_standardization"],
        standardization_stats=standardization_stats,
    )
    test_dataset = NTUPTDataset(
        dataset_obj=dataset_obj,
        indices=official_test_indices,
        standardize=CONFIG["use_standardization"],
        standardization_stats=standardization_stats,
    )

    init_worker = partial(worker_init_fn, seed=SEED)
    train_cfg = {**CONFIG, "num_workers": int(CONFIG.get("train_num_workers", 0))}
    eval_cfg = {**CONFIG, "num_workers": int(CONFIG.get("eval_num_workers", 0))}

    train_loader = build_dataloader(
        dataset=train_dataset,
        config=train_cfg,
        device=device,
        shuffle=True,
        worker_init=init_worker,
    )
    val_loader = build_dataloader(
        dataset=val_dataset,
        config=eval_cfg,
        device=device,
        shuffle=False,
        worker_init=init_worker,
    )
    test_loader = build_dataloader(
        dataset=test_dataset,
        config=eval_cfg,
        device=device,
        shuffle=False,
        worker_init=init_worker,
    )

    model = ThreeStreamsSelfAttention_BiLSTM_Classifier(
        hidden_size=CONFIG["hidden_size"],
        num_layers=CONFIG["num_layers"],
        num_classes=num_classes,
        bidirectional=CONFIG["bidirectional"],
        dropout=CONFIG["dropout"],
        d_model=CONFIG["d_model"],
        self_attn_nhead=CONFIG["self_attn_nhead"],
        stream_attn_nhead=CONFIG["stream_attn_nhead"],
        joint_in_channels=joint_channels,
        bone_in_channels=bone_channels,
        interaction_in_channels=interaction_channels,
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
        early_stopping_patience=CONFIG["early_stopping_patience"],
        device=device,
        use_tqdm=CONFIG["use_tqdm"],
        scheduler_type=CONFIG["scheduler_type"],
        scheduler_monitor=CONFIG["scheduler_monitor"],
        scheduler_factor=CONFIG["scheduler_factor"],
        scheduler_patience=CONFIG["scheduler_patience"],
        scheduler_threshold=CONFIG["scheduler_threshold"],
        scheduler_min_lr=CONFIG["scheduler_min_lr"],
        best_acc_eps=CONFIG["best_acc_eps"],
        best_loss_eps=CONFIG["best_loss_eps"],
    )

    print("\nTraining finished.")
    print(f"Best validation Top-1: {best_val_acc:.4f}")
    print(f"Final official test Top-1: {final_test_acc:.4f}")

    plot_training_history(history, save_path=str(output_dir / "training_history.png"))

    save_payload = {
        "model_state_dict": model.state_dict(),
        "action_to_class": action_to_class,
        "class_to_action": class_to_action,
        "num_classes": num_classes,
        "protocol": protocol,
        "config": CONFIG,
        "standardization_stats": standardization_stats,
        "best_val_acc": best_val_acc,
        "best_val_loss": history.get("best_val_loss"),
        "best_epoch": history.get("best_epoch"),
        "final_official_test_loss": final_test_loss,
        "final_official_test_acc": final_test_acc,
        "history": history,
        "model_name": "ThreeStreamsSelfAttention_BiLSTM_Classifier",
    }

    save_path = output_dir / f"two_person_bilstm_{protocol}.pth"
    torch.save(save_payload, save_path)
    print(f"Saved to: {save_path}")


if __name__ == "__main__":
    main()
