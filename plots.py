import csv
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def plot_training_history(history: dict[str, Any], save_path: str | Path | None = None) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    plt.plot(epochs, history["val_loss"], marker="o", label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], marker="o", label="Train Top-1")
    plt.plot(epochs, history["val_acc"], marker="o", label="Validation Top-1")

    final_test_acc = history.get("final_test_acc")
    if final_test_acc is not None:
        plt.axhline(
            y=final_test_acc,
            linestyle="--",
            label=f"Final Official Test Top-1 = {final_test_acc:.4f}",
        )

    plt.xlabel("Epoch")
    plt.ylabel("Top-1 Accuracy")
    plt.title("Top-1 Accuracy Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")

    plt.show()


def plot_action_group_accuracy_history(
    history: dict[str, Any],
    save_path: str | Path,
) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_single_person_acc"], marker="o", label="Train")
    axes[0].plot(epochs, history["val_single_person_acc"], marker="o", label="Validation")
    axes[0].axhline(
        history["final_test_single_person_acc"],
        linestyle="--",
        label="Official Test",
    )
    axes[0].set_title("Single-person Top-1")

    axes[1].plot(epochs, history["train_two_person_acc"], marker="o", label="Train")
    axes[1].plot(epochs, history["val_two_person_acc"], marker="o", label="Validation")
    axes[1].axhline(
        history["final_test_two_person_acc"],
        linestyle="--",
        label="Official Test",
    )
    axes[1].set_title("Two-person Top-1")

    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Top-1 Accuracy")
        axis.legend()
        axis.grid(True, alpha=0.3)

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
    single_person_classes = num_classes - num_two_person_classes
    total_samples = metrics["single_person_samples"] + metrics["two_person_samples"]
    rows = [
        ("overall", num_classes, total_samples, overall_acc),
        (
            "single_person",
            single_person_classes,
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
        for group, action_classes, samples, accuracy in rows:
            writer.writerow([group, action_classes, samples, f"{accuracy:.6f}"])
