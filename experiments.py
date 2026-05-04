import numpy as np

from dataset import NTUPTDataset, build_dataloader
from engine import train_model
from model import BiLSTMClassifier


def stratified_fraction_subset(paths, labels, fraction: float, seed: int = 42):
    rng = np.random.default_rng(seed)
    unique_classes = np.unique(labels)
    selected_indices = []

    for cls in unique_classes:
        cls_indices = np.where(labels == cls)[0]
        n = max(1, int(round(len(cls_indices) * fraction)))
        n = min(n, len(cls_indices))
        chosen = rng.choice(cls_indices, size=n, replace=False)
        selected_indices.extend(chosen.tolist())

    selected_indices = np.array(selected_indices)
    rng.shuffle(selected_indices)
    return paths[selected_indices], labels[selected_indices]


def run_learning_curve_experiment(
    train_paths,
    train_labels,
    val_dataset,
    mean,
    std,
    input_size: int,
    num_classes: int,
    config,
    device: str,
    worker_init,
):
    fractions = config["learning_curve_fractions"]
    results = []

    for frac in fractions:
        subset_paths, subset_labels = stratified_fraction_subset(
            train_paths,
            train_labels,
            frac,
            seed=42,
        )

        print(f"\n========== Learning curve: {frac * 100:.0f}% of training data ==========")
        print(f"Training samples: {len(subset_paths)}")

        subset_dataset = NTUPTDataset(
            subset_paths,
            subset_labels,
            mean=mean,
            std=std,
            standardize=config["use_standardization"],
        )

        subset_loader = build_dataloader(
            dataset=subset_dataset,
            config=config,
            device=device,
            shuffle=True,
            worker_init=worker_init,
        )
        val_loader = build_dataloader(
            dataset=val_dataset,
            config=config,
            device=device,
            shuffle=False,
            worker_init=worker_init,
        )

        model = BiLSTMClassifier(
            input_size=input_size,
            hidden_size=config["hidden_size"],
            num_layers=config["num_layers"],
            num_classes=num_classes,
            bidirectional=config["bidirectional"],
            dropout=config["dropout"],
        ).to(device)

        _, _, best_val_acc = train_model(
            model=model,
            train_loader=subset_loader,
            val_loader=val_loader,
            num_epochs=config["learning_curve_epochs"],
            lr=config["lr"],
            weight_decay=config["weight_decay"],
            device=device,
            use_tqdm=config["use_tqdm"],
        )

        results.append(
            {
                "fraction": frac,
                "num_train_samples": len(subset_paths),
                "best_val_acc": best_val_acc,
            }
        )

        print(
            f"fraction={frac:.1f}, samples={len(subset_paths)}, best_val_acc={best_val_acc:.4f}"
        )

    return results