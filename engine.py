from collections.abc import Sequence
from typing import TypedDict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

TQDM_STYLE = {
    "dynamic_ncols": True,
    "ascii": " \u2501",
    "colour": "green",
    "bar_format": "{desc} {n_fmt}/{total_fmt} {bar:28} {elapsed}<{remaining} {rate_inv_fmt}{postfix}",
}


class ActionGroupAccuracy(TypedDict):
    single_person_acc: float
    two_person_acc: float


class ClassificationMetrics(ActionGroupAccuracy):
    single_person_samples: int
    two_person_samples: int
    confusion_matrix: torch.Tensor
    normalized_confusion_matrix: torch.Tensor


def prepare_standardization_stats(
    stats: dict | None,
    device: str,
) -> dict[str, dict[str, torch.Tensor]] | None:
    if stats is None:
        return None
    return {
        name: {
            "mean": item["mean"].to(device),
            "std": item["std"].to(device).clamp_min(1e-6),
        }
        for name, item in stats.items()
    }


def standardize_batch(
    x: dict[str, torch.Tensor],
    stats: dict[str, dict[str, torch.Tensor]] | None,
) -> dict[str, torch.Tensor]:
    person_valid = x["person_mask"].unsqueeze(-1).unsqueeze(-1)

    if stats is None:
        x["global_joint"] = x["joint"]
        return x

    x["global_joint"] = (
        x["joint"] - stats["joint"]["mean"].view(1, 1, 1, 1, -1)
    ) / stats["joint"]["std"].view(1, 1, 1, 1, -1)
    x["bone"].sub_(stats["bone"]["mean"].view(1, 1, 1, 1, -1))
    x["bone"].div_(stats["bone"]["std"].view(1, 1, 1, 1, -1))
    x["interaction"].sub_(stats["interaction"]["mean"].view(1, 1, 1, -1))
    x["interaction"].div_(stats["interaction"]["std"].view(1, 1, 1, -1))
    x["orientation"].sub_(stats["orientation"]["mean"].view(1, 1, 4, -1))
    x["orientation"].div_(stats["orientation"]["std"].view(1, 1, 4, -1))

    interaction_valid = x["interaction_mask"].unsqueeze(-1).unsqueeze(-1)
    orientation_valid = x["orientation_mask"].unsqueeze(-1)
    x["global_joint"].mul_(person_valid)
    x["bone"].mul_(person_valid)
    x["interaction"].mul_(interaction_valid)
    x["orientation"].mul_(orientation_valid)
    return x


def run_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    device: str = "cpu",
    epoch_idx: int | None = None,
    num_epochs: int | None = None,
    phase: str = "train",
    use_tqdm: bool = True,
    standardization_stats: dict[str, dict[str, torch.Tensor]] | None = None,
    two_person_class_mask: torch.Tensor | None = None,
    collect_predictions: bool = False,
) -> tuple[
    float,
    float,
    ActionGroupAccuracy | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    total_correct = torch.zeros((), dtype=torch.long, device=device)
    single_person_correct = torch.zeros((), dtype=torch.long, device=device)
    two_person_correct = torch.zeros((), dtype=torch.long, device=device)
    single_person_samples = torch.zeros((), dtype=torch.long, device=device)
    two_person_samples = torch.zeros((), dtype=torch.long, device=device)
    total_samples = 0
    all_targets: list[torch.Tensor] = []
    all_predictions: list[torch.Tensor] = []

    iterator = loader

    if use_tqdm:
        epoch_desc = f"{phase} | epoch {epoch_idx:02d}/{num_epochs}" if epoch_idx is not None else phase
        iterator = tqdm(
            loader,
            desc=epoch_desc,
            leave=False,
            unit="batch",
            **TQDM_STYLE,
        )

    for batch_idx, (x, lengths, y) in enumerate(iterator):
        x = {
            key: value.to(device, non_blocking=True)
            for key, value in x.items()
        }
        y = y.to(device, non_blocking=True)
        x = standardize_batch(x, standardization_stats)

        with torch.set_grad_enabled(is_train):
            logits = model(x, lengths)
            loss = criterion(logits, y)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                # Limit the norm of all model gradients to 5.
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

        preds = logits.argmax(dim=1)

        batch_size = y.size(0)
        correct = preds == y
        total_loss.add_(loss.detach().double() * batch_size)
        total_correct.add_(correct.sum().detach())
        total_samples += batch_size

        if two_person_class_mask is not None:
            two_person_mask = two_person_class_mask[y]
            single_person_mask = ~two_person_mask
            single_person_correct.add_(correct[single_person_mask].sum().detach())
            two_person_correct.add_(correct[two_person_mask].sum().detach())
            single_person_samples.add_(single_person_mask.sum().detach())
            two_person_samples.add_(two_person_mask.sum().detach())

        if collect_predictions:
            all_targets.append(y.detach().cpu())
            all_predictions.append(preds.detach().cpu())

        if use_tqdm and total_samples > 0 and (batch_idx + 1) % 10 == 0:
            metrics = torch.stack(
                [
                    total_loss / total_samples,
                    total_correct.double() / total_samples,
                ]
            ).cpu().tolist()

            iterator.set_postfix({
                "loss": f"{metrics[0]:.4f}",
                "top1": f"{metrics[1]:.4f}",
            })

    final_metrics = torch.stack(
        [
            total_loss / total_samples,
            total_correct.double() / total_samples,
        ]
    ).cpu().tolist()
    avg_loss, top1_acc = final_metrics

    group_metrics: ActionGroupAccuracy | None = None
    if two_person_class_mask is not None:
        group_values = torch.stack(
            [
                single_person_correct.double() / single_person_samples.clamp_min(1),
                two_person_correct.double() / two_person_samples.clamp_min(1),
            ]
        ).cpu().tolist()
        group_metrics = {
            "single_person_acc": group_values[0],
            "two_person_acc": group_values[1],
        }

    targets = torch.cat(all_targets) if collect_predictions else None
    predictions = torch.cat(all_predictions) if collect_predictions else None
    return avg_loss, top1_acc, group_metrics, targets, predictions


def build_classification_metrics(
    targets: torch.Tensor,
    predictions: torch.Tensor,
    num_classes: int,
    two_person_class_ids: Sequence[int],
) -> ClassificationMetrics:
    flat_indices = targets.long() * num_classes + predictions.long()
    confusion_matrix = torch.bincount(
        flat_indices,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes)
    normalized_confusion_matrix = confusion_matrix.float()
    normalized_confusion_matrix /= confusion_matrix.sum(dim=1, keepdim=True).clamp_min(1)

    two_person_classes = torch.zeros(num_classes, dtype=torch.bool)
    two_person_classes[list(two_person_class_ids)] = True
    two_person_mask = two_person_classes[targets.long()]
    single_person_mask = ~two_person_mask
    correct = predictions.eq(targets)

    single_person_samples = int(single_person_mask.sum().item())
    two_person_samples = int(two_person_mask.sum().item())
    single_person_acc = float(correct[single_person_mask].float().mean().item())
    two_person_acc = float(correct[two_person_mask].float().mean().item())

    return {
        "single_person_acc": single_person_acc,
        "two_person_acc": two_person_acc,
        "single_person_samples": single_person_samples,
        "two_person_samples": two_person_samples,
        "confusion_matrix": confusion_matrix,
        "normalized_confusion_matrix": normalized_confusion_matrix,
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    num_classes: int,
    two_person_class_ids: Sequence[int],
    num_epochs: int,
    lr: float,
    weight_decay: float,
    standardization_stats: dict | None = None,
    early_stopping_patience: int = 0,
    device: str = "cpu",
    use_tqdm: bool = True,
    scheduler_type: str = "plateau",
    scheduler_monitor: str = "val_loss",
    scheduler_factor: float = 0.5,
    scheduler_patience: int = 3,
    scheduler_threshold: float = 1e-4,
    scheduler_min_lr: float = 1e-6,
    best_acc_eps: float = 1e-6,
    best_loss_eps: float = 1e-6,
) -> tuple[nn.Module, dict[str, object], float, float, float, ClassificationMetrics]:
    """
    Train with train_loader, select the best checkpoint by val_loader,
    and evaluate the official test_loader only once after training.

    Learning rate scheduler:
    ReduceLROnPlateau is used by default and is monitored by validation loss.
    """
    early_stopping_patience = int(early_stopping_patience)
    if early_stopping_patience < 0:
        raise ValueError("early_stopping_patience must be non-negative.")

    criterion = nn.CrossEntropyLoss()
    device_standardization_stats = prepare_standardization_stats(
        standardization_stats,
        device,
    )
    two_person_class_mask = torch.zeros(num_classes, dtype=torch.bool, device=device)
    two_person_class_mask[list(two_person_class_ids)] = True

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    scheduler_type = scheduler_type.lower().strip() if scheduler_type is not None else "none"
    scheduler_monitor = scheduler_monitor.lower().strip()

    scheduler = None

    if scheduler_type == "plateau":
        if scheduler_monitor == "val_acc":
            scheduler_mode = "max"
        elif scheduler_monitor == "val_loss":
            scheduler_mode = "min"
        else:
            raise ValueError(
                f"Unsupported scheduler_monitor: {scheduler_monitor}. "
                "Use 'val_loss' or 'val_acc'."
            )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=scheduler_mode,
            factor=scheduler_factor,
            patience=scheduler_patience,
            threshold=scheduler_threshold,
            min_lr=scheduler_min_lr,
        )

    elif scheduler_type in ("none", "off", ""):
        scheduler = None

    else:
        raise ValueError(
            f"Unsupported scheduler_type: {scheduler_type}. "
            "Current implementation supports only 'plateau' or 'none'."
        )

    history = {
        "train_loss": [],
        "train_acc": [],
        "train_single_person_acc": [],
        "train_two_person_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_single_person_acc": [],
        "val_two_person_acc": [],
        "lr": [],
        "best_epoch": None,
        "best_val_acc": None,
        "best_val_loss": None,
        "stopped_epoch": None,
        "final_test_loss": None,
        "final_test_acc": None,
        "final_test_single_person_acc": None,
        "final_test_two_person_acc": None,
    }

    best_state = None
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0

    epoch_range = range(1, num_epochs + 1)

    if use_tqdm:
        progress_bar = tqdm(epoch_range, desc="training", unit="epoch", **TQDM_STYLE)
    else:
        progress_bar = epoch_range

    for epoch in progress_bar:
        train_loss, train_acc, train_group_metrics, _, _ = run_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch_idx=epoch,
            num_epochs=num_epochs,
            phase="train",
            use_tqdm=use_tqdm,
            standardization_stats=device_standardization_stats,
            two_person_class_mask=two_person_class_mask,
        )

        val_loss, val_acc, val_group_metrics, _, _ = run_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            optimizer=None,
            device=device,
            epoch_idx=epoch,
            num_epochs=num_epochs,
            phase="validation",
            use_tqdm=use_tqdm,
            standardization_stats=device_standardization_stats,
            two_person_class_mask=two_person_class_mask,
        )
        if train_group_metrics is None or val_group_metrics is None:
            raise RuntimeError("Action group metrics were not collected.")

        # Step the learning rate scheduler after validation.
        if scheduler is not None:
            metric = val_loss if scheduler_monitor == "val_loss" else val_acc
            scheduler.step(metric)

        current_lr = float(optimizer.param_groups[0]["lr"])

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["train_single_person_acc"].append(train_group_metrics["single_person_acc"])
        history["train_two_person_acc"].append(train_group_metrics["two_person_acc"])
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_single_person_acc"].append(val_group_metrics["single_person_acc"])
        history["val_two_person_acc"].append(val_group_metrics["two_person_acc"])
        history["lr"].append(current_lr)

        # If validation accuracy is almost equal, lower validation loss is better.
        is_better = (
            val_acc > best_val_acc + best_acc_eps
            or (
                abs(val_acc - best_val_acc) <= best_acc_eps
                and val_loss < best_val_loss - best_loss_eps
            )
        )

        if is_better:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        early_stop_status = (
            f"{epochs_without_improvement}/{early_stopping_patience}"
            if early_stopping_patience > 0
            else "off"
        )

        if use_tqdm:
            progress_bar.set_postfix({
                "lr": f"{current_lr:.2e}",
                "train_loss": f"{train_loss:.4f}",
                "train_top1": f"{train_acc:.4f}",
                "val_loss": f"{val_loss:.4f}",
                "val_top1": f"{val_acc:.4f}",
                "best_val_top1": f"{best_val_acc:.4f}",
                "best_val_loss": f"{best_val_loss:.4f}",
                "early_stop": early_stop_status,
            })

        epoch_message = (
            f"Epoch [{epoch:02d}/{num_epochs}] | "
            f"lr={current_lr:.2e} | "
            f"train_loss={train_loss:.4f} train_top1={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_top1={val_acc:.4f} | "
            f"train_single/two={train_group_metrics['single_person_acc']:.4f}/"
            f"{train_group_metrics['two_person_acc']:.4f} | "
            f"val_single/two={val_group_metrics['single_person_acc']:.4f}/"
            f"{val_group_metrics['two_person_acc']:.4f} | "
            f"best_val_top1={best_val_acc:.4f} best_val_loss={best_val_loss:.4f} | "
            f"early_stop={early_stop_status}"
        )
        if use_tqdm:
            tqdm.write(epoch_message)
        else:
            print(epoch_message)

        should_stop = (
            early_stopping_patience > 0
            and epochs_without_improvement >= early_stopping_patience
        )
        if should_stop:
            history["stopped_epoch"] = epoch
            message = (
                f"Early stopping at epoch {epoch}: validation checkpoint "
                f"did not improve for {early_stopping_patience} consecutive epochs."
            )
            if use_tqdm:
                tqdm.write(message)
            else:
                print(message)
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    history["best_epoch"] = best_epoch
    history["best_val_acc"] = best_val_acc
    history["best_val_loss"] = best_val_loss

    (
        final_test_loss,
        final_test_acc,
        _,
        test_targets,
        test_predictions,
    ) = run_one_epoch(
        model=model,
        loader=test_loader,
        criterion=criterion,
        optimizer=None,
        device=device,
        epoch_idx=None,
        num_epochs=None,
        phase="official_test_final",
        use_tqdm=use_tqdm,
        standardization_stats=device_standardization_stats,
        two_person_class_mask=two_person_class_mask,
        collect_predictions=True,
    )
    if test_targets is None or test_predictions is None:
        raise RuntimeError("Official test predictions were not collected.")

    test_metrics = build_classification_metrics(
        targets=test_targets,
        predictions=test_predictions,
        num_classes=num_classes,
        two_person_class_ids=two_person_class_ids,
    )

    history["final_test_loss"] = final_test_loss
    history["final_test_acc"] = final_test_acc
    history["final_test_single_person_acc"] = test_metrics["single_person_acc"]
    history["final_test_two_person_acc"] = test_metrics["two_person_acc"]

    print(
        f"Best validation Top-1 accuracy: {best_val_acc:.4f} "
        f"with validation loss={best_val_loss:.4f} "
        f"at epoch {best_epoch}"
    )
    print(
        f"Final official test loss={final_test_loss:.4f} "
        f"official_test_top1={final_test_acc:.4f}"
    )
    print(
        f"Single-person Top-1={test_metrics['single_person_acc']:.4f} "
        f"({test_metrics['single_person_samples']} samples) | "
        f"Two-person Top-1={test_metrics['two_person_acc']:.4f} "
        f"({test_metrics['two_person_samples']} samples)"
    )

    return model, history, best_val_acc, final_test_loss, final_test_acc, test_metrics
