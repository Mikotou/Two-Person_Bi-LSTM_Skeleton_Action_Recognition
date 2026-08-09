from functools import partial

import torch

from config import CONFIG, DEVICE, SEED, ensure_output_dirs, get_protocol_output_dir
from data_utils import (
    load_preprocessed_metadata,
    protocol_group_train_val_split,
    set_seed,
    worker_init_fn,
)
from dataset import (
    NTUPTDataset,
    build_dataloader,
    compute_stream_standardization_stats,
    preload_all_shards,
)
from engine import train_model
from local_semantic_feature import LOCAL_RELATION_COUNT
from model import DualPathLocalSemanticBiLSTMClassifier
from plots import (
    plot_action_group_accuracy_history,
    plot_normalized_confusion_matrix,
    plot_training_history,
    save_action_group_metrics_csv,
    save_normalized_confusion_matrix_csv,
)
from skeleton_io import NTU120_TWO_PERSON_ACTION_IDS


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

    feature_shapes = dataset_obj["feature_shapes"]
    joint_channels = int(feature_shapes["joint"][-1])
    bone_channels = int(feature_shapes["bone"][-1])
    interaction_tokens = int(feature_shapes["interaction"][-2])
    interaction_channels = int(feature_shapes["interaction"][-1])
    orientation_tokens = int(feature_shapes["orientation"][-2])
    orientation_channels = int(feature_shapes["orientation"][-1])

    expected_channels = (6, 8, 8, 4)
    actual_channels = (
        joint_channels,
        bone_channels,
        interaction_channels,
        orientation_channels,
    )
    expected_tokens = (51, 4)
    actual_tokens = (interaction_tokens, orientation_tokens)
    if actual_channels != expected_channels or actual_tokens != expected_tokens:
        raise ValueError(
            "This V4.1 model expects feature channels "
            f"joint/bone/interaction/orientation={expected_channels}, "
            f"but got {actual_channels}; interaction/orientation tokens "
            f"should be {expected_tokens}, but got {actual_tokens}. "
            "Please rerun python data_preprocess.py with this code."
        )

    if CONFIG.get("preload_shards", True):
        print("\nPreload mode: ON")
        print("Linux fork workers share read-only preloaded blocks by copy-on-write.")
        preload_all_shards(dataset_obj, show_progress=CONFIG.get("use_tqdm", True))

    output_dir = get_protocol_output_dir(CONFIG["save_dir"], protocol)
    output_dir.mkdir(parents=True, exist_ok=True)

    (
        train_indices,
        val_indices,
        val_group_name,
        val_group_ids,
    ) = protocol_group_train_val_split(
        dataset_obj=dataset_obj,
        train_indices=official_train_indices,
        val_fraction=CONFIG["val_fraction"],
        seed=CONFIG["val_seed"],
    )

    print(f"Model version: {CONFIG['model_version']} | data version: {CONFIG['data_version']}")
    print(f"Protocol: {protocol}")
    print(f"Official train samples: {len(official_train_indices)}")
    print(f"Actual train samples: {len(train_indices)}")
    print(f"Validation samples: {len(val_indices)}")
    print(f"Validation {val_group_name} IDs: {val_group_ids}")
    print(f"Official test samples: {len(official_test_indices)}")
    print(f"Classes: {num_classes}")
    print(
        f"Feature channels: joint={joint_channels}, bone={bone_channels}, "
        f"interaction={interaction_channels}, orientation={orientation_channels}"
    )
    print(
        f"Local semantic branch: relations={LOCAL_RELATION_COUNT} | "
        f"d_model={CONFIG['local_d_model']} | "
        f"BiLSTM hidden={CONFIG['local_lstm_hidden_size']} | "
        f"window={CONFIG['local_window_size']}/"
        f"{CONFIG['local_window_stride']}/"
        f"{CONFIG['local_window_samples']}"
    )
    if CONFIG.get("use_length_bucket_sampler", True):
        print("Batch sampler: length-bucket")
    elif CONFIG.get("use_shard_batch_sampler", False):
        print("Batch sampler: shard-local")
    else:
        print("Batch sampler: global random")
    print(
        f"DataLoader workers: train={CONFIG['train_num_workers']} | "
        f"eval={CONFIG['eval_num_workers']} | "
        f"prefetch={CONFIG['prefetch_factor']}"
    )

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
    )
    val_dataset = NTUPTDataset(
        dataset_obj=dataset_obj,
        indices=val_indices,
    )
    test_dataset = NTUPTDataset(
        dataset_obj=dataset_obj,
        indices=official_test_indices,
    )

    init_worker = partial(
        worker_init_fn,
        seed=SEED,
        num_threads=CONFIG.get("dataloader_worker_threads", 1),
    )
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

    model = DualPathLocalSemanticBiLSTMClassifier(
        hidden_size=CONFIG["hidden_size"],
        num_layers=CONFIG["num_layers"],
        num_classes=num_classes,
        bidirectional=CONFIG["bidirectional"],
        dropout=CONFIG["dropout"],
        d_model=CONFIG["d_model"],
        self_attn_nhead=CONFIG["self_attn_nhead"],
        stream_attn_nhead=CONFIG["stream_attn_nhead"],
        local_d_model=CONFIG["local_d_model"],
        local_attn_nhead=CONFIG["local_attn_nhead"],
        local_ffn_dim=CONFIG["local_ffn_dim"],
        local_lstm_hidden_size=CONFIG["local_lstm_hidden_size"],
        local_lstm_num_layers=CONFIG["local_lstm_num_layers"],
        local_window_size=CONFIG["local_window_size"],
        local_window_stride=CONFIG["local_window_stride"],
        local_window_samples=CONFIG["local_window_samples"],
    ).to(device)

    print(model)
    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    print(f"Trainable parameters: {trainable_parameters:,}")

    two_person_class_ids = sorted(
        action_to_class[action_id]
        for action_id in NTU120_TWO_PERSON_ACTION_IDS
    )

    (
        model,
        history,
        best_val_acc,
        final_test_loss,
        final_test_acc,
        test_metrics,
    ) = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        num_classes=num_classes,
        two_person_class_ids=two_person_class_ids,
        num_epochs=CONFIG["num_epochs"],
        lr=CONFIG["lr"],
        weight_decay=CONFIG["weight_decay"],
        standardization_stats=standardization_stats,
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
    plot_action_group_accuracy_history(
        history,
        output_dir / "action_group_accuracy_history.png",
    )
    plot_normalized_confusion_matrix(
        test_metrics["normalized_confusion_matrix"],
        class_to_action,
        output_dir / "normalized_confusion_matrix.png",
    )
    save_normalized_confusion_matrix_csv(
        test_metrics["normalized_confusion_matrix"],
        class_to_action,
        output_dir / "normalized_confusion_matrix.csv",
    )
    save_action_group_metrics_csv(
        final_test_acc,
        test_metrics,
        num_classes,
        len(NTU120_TWO_PERSON_ACTION_IDS),
        output_dir / "official_test_group_metrics.csv",
    )

    save_payload = {
        "model_state_dict": model.state_dict(),
        "action_to_class": action_to_class,
        "class_to_action": class_to_action,
        "num_classes": num_classes,
        "protocol": protocol,
        "model_version": CONFIG["model_version"],
        "data_version": CONFIG["data_version"],
        "config": CONFIG,
        "standardization_stats": standardization_stats,
        "best_val_acc": best_val_acc,
        "best_val_loss": history.get("best_val_loss"),
        "best_epoch": history.get("best_epoch"),
        "final_official_test_loss": final_test_loss,
        "final_official_test_acc": final_test_acc,
        "final_official_test_single_person_acc": test_metrics["single_person_acc"],
        "final_official_test_two_person_acc": test_metrics["two_person_acc"],
        "final_official_test_single_person_samples": test_metrics["single_person_samples"],
        "final_official_test_two_person_samples": test_metrics["two_person_samples"],
        "official_test_confusion_matrix": test_metrics["confusion_matrix"],
        "two_person_action_ids": sorted(NTU120_TWO_PERSON_ACTION_IDS),
        "history": history,
        "model_name": "DualPathLocalSemanticBiLSTMClassifier",
    }

    save_path = output_dir / f"dual_path_local_semantic_{protocol}.pth"
    torch.save(save_payload, save_path)
    print(f"Saved to: {save_path}")


if __name__ == "__main__":
    main()
