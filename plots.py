import csv
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def plot_training_history(
    history: dict[str, Any],
    save_path: str | Path,
) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    has_validation = bool(history.get("val_loss"))
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train")
    if has_validation:
        axes[0].plot(epochs, history["val_loss"], marker="o", label="Validation")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curve")

    axes[1].plot(epochs, history["train_acc"], marker="o", label="Train")
    if has_validation:
        axes[1].plot(epochs, history["val_acc"], marker="o", label="Validation")
    final_test_acc = history.get("final_test_acc")
    if final_test_acc is not None:
        axes[1].axhline(
            final_test_acc,
            linestyle="--",
            label=f"Official Test = {final_test_acc:.4f}",
        )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Top-1 Accuracy")
    axes[1].set_title("Top-1 Accuracy Curve")

    for axis in axes:
        axis.legend()
        axis.grid(True, alpha=0.3)
    figure.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot_action_group_accuracy_history(
    history: dict[str, Any],
    save_path: str | Path,
) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    has_validation = bool(history.get("val_single_person_acc"))
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    group_specs = (
        ("single_person", "Single-person Top-1"),
        ("two_person", "Two-person Top-1"),
    )
    for axis, (key, title) in zip(axes, group_specs):
        axis.plot(
            epochs,
            history[f"train_{key}_acc"],
            marker="o",
            label="Train",
        )
        if has_validation:
            axis.plot(
                epochs,
                history[f"val_{key}_acc"],
                marker="o",
                label="Validation",
            )
        test_value = history.get(f"final_test_{key}_acc")
        if test_value is not None:
            axis.axhline(test_value, linestyle="--", label="Official Test")
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Top-1 Accuracy")
        axis.set_title(title)
        axis.legend()
        axis.grid(True, alpha=0.3)
    figure.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot_cross_validation_summary(
    rows: list[dict[str, Any]],
    save_path: str | Path,
) -> None:
    labels = [f"Fold {row['fold']}" for row in rows]
    overall = [row["best_val_acc"] for row in rows]
    single = [row["best_val_single_person_acc"] for row in rows]
    two = [row["best_val_two_person_acc"] for row in rows]
    positions = np.arange(len(rows))
    width = 0.25
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(positions - width, overall, width, label="Overall")
    axis.bar(positions, single, width, label="Single-person")
    axis.bar(positions + width, two, width, label="Two-person")
    axis.set_xticks(positions, labels)
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("Top-1 Accuracy")
    axis.set_title("Protocol-group Cross-validation")
    axis.legend()
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot_normalized_confusion_matrix(
    matrix: Any,
    class_to_action: dict[int, int],
    save_path: str | Path,
) -> None:
    values = matrix.detach().cpu().numpy() if hasattr(matrix, "detach") else np.asarray(matrix)
    labels = [f"A{class_to_action[class_id]:03d}" for class_id in range(len(values))]
    figure, axis = plt.subplots(figsize=(22, 20))
    image = axis.imshow(values, cmap="Blues", vmin=0.0, vmax=1.0, interpolation="nearest")
    ticks = np.arange(len(labels))
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.set_xticklabels(labels, rotation=90, fontsize=5)
    axis.set_yticklabels(labels, fontsize=5)
    axis.set_xlabel("Predicted action")
    axis.set_ylabel("True action")
    axis.set_title("Row-normalized Official Test Confusion Matrix")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_normalized_confusion_matrix_csv(
    matrix: Any,
    class_to_action: dict[int, int],
    save_path: str | Path,
) -> None:
    values = matrix.detach().cpu().numpy() if hasattr(matrix, "detach") else np.asarray(matrix)
    labels = [f"A{class_to_action[class_id]:03d}" for class_id in range(len(values))]
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["true/pred", *labels])
        for label, row in zip(labels, values):
            writer.writerow([label, *(f"{value:.6f}" for value in row)])


def save_action_group_metrics_csv(
    overall_acc: float,
    metrics: dict[str, Any],
    num_classes: int,
    num_two_person_classes: int,
    save_path: str | Path,
) -> None:
    rows = [
        (
            "overall",
            num_classes,
            metrics["single_person_samples"] + metrics["two_person_samples"],
            overall_acc,
        ),
        (
            "single_person",
            num_classes - num_two_person_classes,
            metrics["single_person_samples"],
            metrics["single_person_acc"],
        ),
        (
            "two_person",
            num_two_person_classes,
            metrics["two_person_samples"],
            metrics["two_person_acc"],
        ),
    ]
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["group", "action_classes", "samples", "top1_accuracy"])
        for group, classes, samples, accuracy in rows:
            writer.writerow([group, classes, samples, f"{accuracy:.6f}"])


def save_dict_rows_csv(
    rows: list[dict[str, Any]],
    save_path: str | Path,
) -> None:
    if not rows:
        raise ValueError("Cannot save an empty CSV.")
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_lr_schedule_csv(
    lr_schedule: list[float],
    save_path: str | Path,
) -> None:
    rows = [
        {"epoch": epoch, "learning_rate": f"{lr:.10g}"}
        for epoch, lr in enumerate(lr_schedule, start=1)
    ]
    save_dict_rows_csv(rows, save_path)
