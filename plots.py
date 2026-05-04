import matplotlib.pyplot as plt


def plot_training_history(history, save_path=None):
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
    plt.plot(epochs, history["train_acc"], marker="o", label="Train Accuracy")
    plt.plot(epochs, history["val_acc"], marker="o", label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()


def plot_learning_curve(results, save_path=None):
    x = [r["num_train_samples"] for r in results]
    y = [r["best_val_acc"] for r in results]
    labels = [f'{int(r["fraction"] * 100)}%' for r in results]

    plt.figure(figsize=(7, 5))
    plt.plot(x, y, marker="o")

    for xi, yi, lb in zip(x, y, labels):
        plt.annotate(lb, (xi, yi), textcoords="offset points", xytext=(0, 8), ha="center")

    plt.xlabel("Number of Training Samples")
    plt.ylabel("Best Validation Accuracy")
    plt.title("Validation Accuracy vs. Training Sample Size")
    plt.grid(True, alpha=0.3)

    if save_path is not None:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")

    plt.show()