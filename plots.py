from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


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


def plot_learning_curve(results: Sequence[dict[str, Any]], save_path: str | Path | None = None) -> None:
    x = [r["num_train_samples"] for r in results]
    y = [r["best_val_acc"] for r in results]
    labels = [f'{int(r["fraction"] * 100)}%' for r in results]

    plt.figure(figsize=(7, 5))
    plt.plot(x, y, marker="o")

    for xi, yi, lb in zip(x, y, labels):
        plt.annotate(lb, (xi, yi), textcoords="offset points", xytext=(0, 8), ha="center")

    plt.xlabel("Number of Training Samples")
    plt.ylabel("Best Accuracy")
    plt.title("Accuracy vs. Training Sample Size")
    plt.grid(True, alpha=0.3)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")

    plt.show()
