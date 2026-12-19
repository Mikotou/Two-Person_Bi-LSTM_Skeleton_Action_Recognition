import gc
from functools import partial
from statistics import mean, pstdev
from typing import Any

import torch
from torch.utils.data import DataLoader

from config import CONFIG, DEVICE, SEED, get_protocol_output_dir
from data_utils import (
    load_preprocessed_metadata,
    protocol_group_kfold_splits,
    set_seed,
    worker_init_fn,
)
from dataset import (
    NTUPTDataset,
    build_dataloader,
    compute_stream_standardization_stats,
    preload_all_shards,
)
from engine import (
    build_final_training_plan,
    build_group_accuracy_rows,
    evaluate_model,
    fit_validation_fold,
    train_full_dataset,
)
from local_semantic_feature import LOCAL_RELATION_COUNT
from model import DualPathLocalSemanticBiLSTMClassifier
from plots import (
    plot_action_group_accuracy_history,
    plot_cross_validation_summary,
    plot_normalized_confusion_matrix,
    plot_training_history,
    save_action_group_metrics_csv,
    save_dict_rows_csv,
    save_lr_schedule_csv,
    save_normalized_confusion_matrix_csv,
)
from skeleton_io import NTU120_TWO_PERSON_ACTION_IDS


def build_model(num_classes: int, device: str) -> DualPathLocalSemanticBiLSTMClassifier:
    return DualPathLocalSemanticBiLSTMClassifier(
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
        local_temporal_kernels=CONFIG["local_temporal_kernels"],
    ).to(device)


def build_loader(
    dataset_obj: dict[str, Any],
    indices: list[int],
    device: str,
    shuffle: bool,
    worker_init: Any,
) -> DataLoader:
    dataset = NTUPTDataset(dataset_obj=dataset_obj, indices=indices)
    worker_key = "train_num_workers" if shuffle else "eval_num_workers"
    loader_config = {**CONFIG, "num_workers": int(CONFIG.get(worker_key, 0))}
    return build_dataloader(
        dataset=dataset,
        config=loader_config,
        device=device,
        shuffle=shuffle,
        worker_init=worker_init,
    )


def validate_dataset_schema(dataset_obj: dict[str, Any]) -> None:
    if dataset_obj["protocol"] != CONFIG["protocol"]:
        raise ValueError(
            f"Expected {CONFIG['protocol']} data, got {dataset_obj['protocol']}. "
            "Check PROTOCOL and PREPROCESS_ROOT in config.py."
        )
    feature_shapes = dataset_obj["feature_shapes"]
    actual = (
        int(feature_shapes["joint"][-1]),
        int(feature_shapes["bone"][-1]),
        int(feature_shapes["interaction"][-2]),
        int(feature_shapes["interaction"][-1]),
        int(feature_shapes["orientation"][-2]),
        int(feature_shapes["orientation"][-1]),
    )
    expected = (6, 8, 51, 8, 4, 4)
    if actual != expected:
        raise ValueError(
            f"Expected joint/bone/interaction/orientation dimensions {expected}, "
            f"but got {actual}. Run python data_preprocess.py again."
        )
    if dataset_obj.get("data_version") != CONFIG["data_version"]:
        raise ValueError(
            f"Expected data version {CONFIG['data_version']}, "
            f"got {dataset_obj.get('data_version')}."
        )
    if dataset_obj.get("joint_coordinate_system") != "sequence_body_canonical":
        raise ValueError(
            "Expected joints in sequence-level body coordinates. "
            "Run python data_preprocess.py again."
        )


def main() -> None:
    set_seed(SEED)
    device = "cuda:0" if torch.cuda.is_available() and torch.cuda.device_count() else DEVICE
    print("Current device:", device)

    dataset_obj = load_preprocessed_metadata(CONFIG["dataset_root"])
    official_train_indices = dataset_obj["train_indices"]
    official_test_indices = dataset_obj["test_indices"]
    action_to_class = dataset_obj["action_to_class"]
    class_to_action = dataset_obj["class_to_action"]
    num_classes = dataset_obj["num_classes"]
    protocol = dataset_obj["protocol"]
    validate_dataset_schema(dataset_obj)
    if len(official_train_indices) == 0 or len(official_test_indices) == 0:
        raise ValueError("Both the training and test splits must contain samples.")
    dataset_obj["shard_cache_size"] = int(CONFIG.get("shard_cache_size", 2))
    if CONFIG.get("preload_shards", True):
        preload_all_shards(dataset_obj, show_progress=CONFIG.get("use_tqdm", True))

    output_dir = get_protocol_output_dir(CONFIG["save_dir"], protocol)
    output_dir.mkdir(parents=True, exist_ok=True)
    folds, group_name = protocol_group_kfold_splits(
        dataset_obj=dataset_obj,
        train_indices=official_train_indices,
        num_folds=CONFIG["cross_validation_folds"],
        seed=CONFIG["val_seed"],
        search_candidates=CONFIG["fold_search_candidates"],
    )
    two_person_class_ids = sorted(
        action_to_class[action_id]
        for action_id in NTU120_TWO_PERSON_ACTION_IDS
    )
    init_worker = partial(
        worker_init_fn,
        seed=SEED,
        num_threads=CONFIG.get("dataloader_worker_threads", 1),
    )

    print(f"Model/data version: {CONFIG['model_version']}/{CONFIG['data_version']}")
    print(f"Protocol: {protocol} | fold group: {group_name}")
    print(
        f"Official train/test samples: "
        f"{len(official_train_indices)}/{len(official_test_indices)}"
    )
    print(
        f"Local relations: {LOCAL_RELATION_COUNT} | "
        f"interaction rotation augmentation: "
        f"yaw +/-{CONFIG['interaction_yaw_augmentation_degrees']} deg, "
        f"pitch +/-{CONFIG['interaction_pitch_augmentation_degrees']} deg"
    )

    fold_histories: list[dict[str, Any]] = []
    fold_records: list[dict[str, Any]] = []
    fold_summaries: list[dict[str, Any]] = []
    group_key = "sample_setup_ids" if group_name == "setup" else "sample_subject_ids"
    group_metadata = dataset_obj[group_key]

    for fold in folds:
        fold_idx = fold["fold"]
        fold_dir = output_dir / f"fold_{fold_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"\nFold {fold_idx}/{len(folds)} | "
            f"validation {group_name} IDs: {fold['val_group_ids']} | "
            f"train/validation samples: "
            f"{len(fold['train_indices'])}/{len(fold['val_indices'])}"
        )
        fold_stats = None
        if CONFIG["use_standardization"]:
            fold_stats = compute_stream_standardization_stats(
                dataset_obj,
                fold["train_indices"],
                use_tqdm=CONFIG["use_tqdm"],
            )
        train_loader = build_loader(
            dataset_obj,
            fold["train_indices"],
            device,
            shuffle=True,
            worker_init=init_worker,
        )
        val_loader = build_loader(
            dataset_obj,
            fold["val_indices"],
            device,
            shuffle=False,
            worker_init=init_worker,
        )
        set_seed(SEED)
        model = build_model(num_classes, device)
        if fold_idx == 1:
            trainable_parameters = sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            )
            print(f"Trainable parameters: {trainable_parameters:,}")

        history = fit_validation_fold(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            num_classes=num_classes,
            two_person_class_ids=two_person_class_ids,
            num_epochs=CONFIG["num_epochs"],
            lr=CONFIG["lr"],
            weight_decay=CONFIG["weight_decay"],
            standardization_stats=fold_stats,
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
            interaction_yaw_degrees=CONFIG[
                "interaction_yaw_augmentation_degrees"
            ],
            interaction_pitch_degrees=CONFIG[
                "interaction_pitch_augmentation_degrees"
            ],
            fold_name=f"fold_{fold_idx}",
        )
        val_loss, val_acc, val_metrics, val_result = evaluate_model(
            model,
            val_loader,
            num_classes,
            two_person_class_ids,
            fold_stats,
            device,
            CONFIG["use_tqdm"],
            phase=f"fold_{fold_idx}_best_validation",
        )
        sample_indices = val_result["sample_indices"]
        targets = val_result["targets"]
        predictions = val_result["predictions"]
        if sample_indices is None or targets is None or predictions is None:
            raise RuntimeError("Fold validation metadata was not collected.")
        group_rows = build_group_accuracy_rows(
            sample_indices,
            targets,
            predictions,
            group_metadata,
            group_name,
        )
        summary = {
            "fold": fold_idx,
            "validation_group": group_name,
            "validation_group_ids": " ".join(map(str, fold["val_group_ids"])),
            "train_samples": len(fold["train_indices"]),
            "validation_samples": len(fold["val_indices"]),
            "best_epoch": int(history["best_epoch"]),
            "stopped_epoch": history["stopped_epoch"] or "",
            "best_val_loss": f"{val_loss:.6f}",
            "best_val_acc": val_acc,
            "best_val_single_person_acc": val_metrics["single_person_acc"],
            "best_val_two_person_acc": val_metrics["two_person_acc"],
        }
        fold_histories.append(history)
        fold_summaries.append(summary)
        fold_records.append({
            "fold": fold_idx,
            "validation_group_ids": fold["val_group_ids"],
            "train_samples": len(fold["train_indices"]),
            "validation_samples": len(fold["val_indices"]),
            "history": history,
            "best_validation_metrics": val_metrics,
            "validation_group_metrics": group_rows,
        })
        plot_training_history(history, fold_dir / "training_history.png")
        plot_action_group_accuracy_history(
            history,
            fold_dir / "action_group_accuracy_history.png",
        )
        save_action_group_metrics_csv(
            val_acc,
            val_metrics,
            num_classes,
            len(NTU120_TWO_PERSON_ACTION_IDS),
            fold_dir / "best_validation_group_metrics.csv",
        )
        save_dict_rows_csv(
            group_rows,
            fold_dir / f"best_validation_{group_name}_accuracy.csv",
        )
        del model, train_loader, val_loader, fold_stats, val_result
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    save_dict_rows_csv(fold_summaries, output_dir / "cross_validation_summary.csv")
    plot_cross_validation_summary(
        fold_summaries,
        output_dir / "cross_validation_summary.png",
    )
    fold_accuracies = [float(row["best_val_acc"]) for row in fold_summaries]
    final_epochs, final_lr_schedule = build_final_training_plan(fold_histories)
    print(
        f"\nCross-validation Top-1: {mean(fold_accuracies):.4f} +/- "
        f"{pstdev(fold_accuracies):.4f}"
    )
    print(
        f"Final full-data training: {final_epochs} epochs | "
        f"fold best epochs={[history['best_epoch'] for history in fold_histories]}"
    )
    save_lr_schedule_csv(
        final_lr_schedule,
        output_dir / "final_learning_rate_schedule.csv",
    )

    final_stats = None
    if CONFIG["use_standardization"]:
        final_stats = compute_stream_standardization_stats(
            dataset_obj,
            official_train_indices,
            use_tqdm=CONFIG["use_tqdm"],
        )
    final_train_loader = build_loader(
        dataset_obj,
        list(official_train_indices),
        device,
        shuffle=True,
        worker_init=init_worker,
    )
    set_seed(SEED)
    final_model = build_model(num_classes, device)
    final_history = train_full_dataset(
        model=final_model,
        train_loader=final_train_loader,
        num_classes=num_classes,
        two_person_class_ids=two_person_class_ids,
        lr_schedule=final_lr_schedule,
        weight_decay=CONFIG["weight_decay"],
        standardization_stats=final_stats,
        device=device,
        use_tqdm=CONFIG["use_tqdm"],
        interaction_yaw_degrees=CONFIG["interaction_yaw_augmentation_degrees"],
        interaction_pitch_degrees=CONFIG[
            "interaction_pitch_augmentation_degrees"
        ],
    )
    del final_train_loader
    gc.collect()

    test_loader = build_loader(
        dataset_obj,
        list(official_test_indices),
        device,
        shuffle=False,
        worker_init=init_worker,
    )
    test_loss, test_acc, test_metrics, test_result = evaluate_model(
        final_model,
        test_loader,
        num_classes,
        two_person_class_ids,
        final_stats,
        device,
        CONFIG["use_tqdm"],
        phase="official_test_final",
    )
    final_history["final_test_acc"] = test_acc
    final_history["final_test_single_person_acc"] = test_metrics[
        "single_person_acc"
    ]
    final_history["final_test_two_person_acc"] = test_metrics["two_person_acc"]
    sample_indices = test_result["sample_indices"]
    targets = test_result["targets"]
    predictions = test_result["predictions"]
    if sample_indices is None or targets is None or predictions is None:
        raise RuntimeError("Official test metadata was not collected.")
    test_setup_rows = build_group_accuracy_rows(
        sample_indices,
        targets,
        predictions,
        dataset_obj["sample_setup_ids"],
        "setup",
    )
    test_subject_rows = build_group_accuracy_rows(
        sample_indices,
        targets,
        predictions,
        dataset_obj["sample_subject_ids"],
        "subject",
    )

    plot_training_history(
        final_history,
        output_dir / "final_training_history.png",
    )
    plot_action_group_accuracy_history(
        final_history,
        output_dir / "final_action_group_accuracy_history.png",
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
        test_acc,
        test_metrics,
        num_classes,
        len(NTU120_TWO_PERSON_ACTION_IDS),
        output_dir / "official_test_group_metrics.csv",
    )
    save_dict_rows_csv(
        test_setup_rows,
        output_dir / "official_test_setup_accuracy.csv",
    )
    save_dict_rows_csv(
        test_subject_rows,
        output_dir / "official_test_subject_accuracy.csv",
    )

    save_payload = {
        "model_state_dict": final_model.state_dict(),
        "action_to_class": action_to_class,
        "class_to_action": class_to_action,
        "num_classes": num_classes,
        "protocol": protocol,
        "model_version": CONFIG["model_version"],
        "data_version": CONFIG["data_version"],
        "config": CONFIG,
        "standardization_stats": final_stats,
        "cross_validation_group": group_name,
        "cross_validation_folds": fold_records,
        "cross_validation_mean_acc": mean(fold_accuracies),
        "cross_validation_std_acc": pstdev(fold_accuracies),
        "final_training_epochs": final_epochs,
        "final_learning_rate_schedule": final_lr_schedule,
        "final_training_history": final_history,
        "final_official_test_loss": test_loss,
        "final_official_test_acc": test_acc,
        "final_official_test_single_person_acc": test_metrics["single_person_acc"],
        "final_official_test_two_person_acc": test_metrics["two_person_acc"],
        "final_official_test_single_person_samples": test_metrics[
            "single_person_samples"
        ],
        "final_official_test_two_person_samples": test_metrics[
            "two_person_samples"
        ],
        "official_test_confusion_matrix": test_metrics["confusion_matrix"],
        "official_test_setup_metrics": test_setup_rows,
        "official_test_subject_metrics": test_subject_rows,
        "two_person_action_ids": sorted(NTU120_TWO_PERSON_ACTION_IDS),
        "model_name": "DualPathLocalSemanticBiLSTMClassifier",
    }
    save_path = output_dir / f"dual_path_local_semantic_{protocol}.pth"
    torch.save(save_payload, save_path)
    print("\nTraining finished.")
    print(f"Final official test loss: {test_loss:.4f}")
    print(f"Final official test Top-1: {test_acc:.4f}")
    print(
        f"Single/two-person Top-1: "
        f"{test_metrics['single_person_acc']:.4f}/"
        f"{test_metrics['two_person_acc']:.4f}"
    )
    print(f"Saved to: {save_path}")


if __name__ == "__main__":
    main()
