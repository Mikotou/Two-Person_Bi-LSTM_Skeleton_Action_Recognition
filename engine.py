from collections.abc import Sequence
from math import pi
from statistics import median
from typing import Any, TypedDict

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


class EpochResult(TypedDict):
    loss: float
    top1_acc: float
    group_metrics: ActionGroupAccuracy | None
    targets: torch.Tensor | None
    predictions: torch.Tensor | None
    sample_indices: torch.Tensor | None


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


def augment_interaction_coordinates(
    x: dict[str, torch.Tensor],
    yaw_degrees: float,
    pitch_degrees: float,
) -> None:
    if yaw_degrees <= 0.0 and pitch_degrees <= 0.0:
        return

    interaction = x["interaction"]
    batch_size = interaction.shape[0]
    yaw = (
        torch.rand(batch_size, device=interaction.device) * 2.0 - 1.0
    ) * yaw_degrees * pi / 180.0
    pitch = (
        torch.rand(batch_size, device=interaction.device) * 2.0 - 1.0
    ) * pitch_degrees * pi / 180.0
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    zero = torch.zeros_like(cy)
    one = torch.ones_like(cy)
    yaw_rotation = torch.stack(
        [cy, zero, sy, zero, one, zero, -sy, zero, cy],
        dim=1,
    ).reshape(batch_size, 3, 3)
    pitch_rotation = torch.stack(
        [one, zero, zero, zero, cp, -sp, zero, sp, cp],
        dim=1,
    ).reshape(batch_size, 3, 3)
    rotation = torch.bmm(yaw_rotation, pitch_rotation).transpose(1, 2)

    for start in (0, 4):
        vectors = interaction[..., start : start + 3]
        rotated = torch.bmm(vectors.reshape(batch_size, -1, 3), rotation)
        interaction[..., start : start + 3] = rotated.reshape_as(vectors)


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
    interaction_yaw_degrees: float = 0.0,
    interaction_pitch_degrees: float = 0.0,
) -> EpochResult:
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
    all_sample_indices: list[torch.Tensor] = []

    iterator = loader
    if use_tqdm:
        epoch_desc = (
            f"{phase} | epoch {epoch_idx:02d}/{num_epochs}"
            if epoch_idx is not None
            else phase
        )
        iterator = tqdm(
            loader,
            desc=epoch_desc,
            leave=False,
            unit="batch",
            **TQDM_STYLE,
        )

    for batch_idx, (x, lengths, y, sample_indices) in enumerate(iterator):
        x = {
            key: value.to(device, non_blocking=True)
            for key, value in x.items()
        }
        y = y.to(device, non_blocking=True)
        if is_train:
            augment_interaction_coordinates(
                x,
                yaw_degrees=interaction_yaw_degrees,
                pitch_degrees=interaction_pitch_degrees,
            )
        x = standardize_batch(x, standardization_stats)

        with torch.set_grad_enabled(is_train):
            logits = model(x, lengths)
            loss = criterion(logits, y)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

        predictions = logits.argmax(dim=1)
        batch_size = y.size(0)
        correct = predictions == y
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
            all_predictions.append(predictions.detach().cpu())
            all_sample_indices.append(sample_indices)

        if use_tqdm and total_samples > 0 and (batch_idx + 1) % 10 == 0:
            loss_value, acc_value = torch.stack([
                total_loss / total_samples,
                total_correct.double() / total_samples,
            ]).cpu().tolist()
            iterator.set_postfix({
                "loss": f"{loss_value:.4f}",
                "top1": f"{acc_value:.4f}",
            })

    if total_samples == 0:
        raise ValueError(f"The {phase} loader contains no samples.")
    avg_loss, top1_acc = torch.stack([
        total_loss / total_samples,
        total_correct.double() / total_samples,
    ]).cpu().tolist()

    group_metrics: ActionGroupAccuracy | None = None
    if two_person_class_mask is not None:
        group_values = torch.stack([
            single_person_correct.double() / single_person_samples.clamp_min(1),
            two_person_correct.double() / two_person_samples.clamp_min(1),
        ]).cpu().tolist()
        group_metrics = {
            "single_person_acc": group_values[0],
            "two_person_acc": group_values[1],
        }

    return {
        "loss": avg_loss,
        "top1_acc": top1_acc,
        "group_metrics": group_metrics,
        "targets": torch.cat(all_targets) if collect_predictions else None,
        "predictions": torch.cat(all_predictions) if collect_predictions else None,
        "sample_indices": torch.cat(all_sample_indices) if collect_predictions else None,
    }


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
    normalized = confusion_matrix.float()
    normalized /= confusion_matrix.sum(dim=1, keepdim=True).clamp_min(1)

    two_person_classes = torch.zeros(num_classes, dtype=torch.bool)
    two_person_classes[list(two_person_class_ids)] = True
    two_person_mask = two_person_classes[targets.long()]
    single_person_mask = ~two_person_mask
    correct = predictions.eq(targets)
    single_person_samples = int(single_person_mask.sum().item())
    two_person_samples = int(two_person_mask.sum().item())

    return {
        "single_person_acc": float(
            correct[single_person_mask].float().mean().item()
        ),
        "two_person_acc": float(
            correct[two_person_mask].float().mean().item()
        ),
        "single_person_samples": single_person_samples,
        "two_person_samples": two_person_samples,
        "confusion_matrix": confusion_matrix,
        "normalized_confusion_matrix": normalized,
    }


def build_group_accuracy_rows(
    sample_indices: torch.Tensor,
    targets: torch.Tensor,
    predictions: torch.Tensor,
    group_values: Sequence[int] | torch.Tensor,
    group_name: str,
) -> list[dict[str, int | float | str]]:
    metadata = torch.as_tensor(group_values, dtype=torch.long)
    groups = metadata.index_select(0, sample_indices.long())
    rows = []
    for group_id in torch.unique(groups, sorted=True):
        mask = groups == group_id
        rows.append({
            "group": group_name,
            "group_id": int(group_id.item()),
            "samples": int(mask.sum().item()),
            "top1_accuracy": float(
                predictions[mask].eq(targets[mask]).float().mean().item()
            ),
        })
    return rows


def _two_person_class_mask(
    num_classes: int,
    two_person_class_ids: Sequence[int],
    device: str,
) -> torch.Tensor:
    mask = torch.zeros(num_classes, dtype=torch.bool, device=device)
    mask[list(two_person_class_ids)] = True
    return mask


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str,
    scheduler_monitor: str,
    scheduler_factor: float,
    scheduler_patience: int,
    scheduler_threshold: float,
    scheduler_min_lr: float,
) -> torch.optim.lr_scheduler.ReduceLROnPlateau | None:
    scheduler_type = scheduler_type.lower().strip()
    scheduler_monitor = scheduler_monitor.lower().strip()
    if scheduler_type in ("none", "off", ""):
        return None
    if scheduler_type != "plateau":
        raise ValueError("scheduler_type must be 'plateau' or 'none'.")
    if scheduler_monitor not in ("val_loss", "val_acc"):
        raise ValueError("scheduler_monitor must be 'val_loss' or 'val_acc'.")
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min" if scheduler_monitor == "val_loss" else "max",
        factor=scheduler_factor,
        patience=scheduler_patience,
        threshold=scheduler_threshold,
        min_lr=scheduler_min_lr,
    )


def fit_validation_fold(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_classes: int,
    two_person_class_ids: Sequence[int],
    num_epochs: int,
    lr: float,
    weight_decay: float,
    standardization_stats: dict | None,
    early_stopping_patience: int,
    device: str,
    use_tqdm: bool,
    scheduler_type: str,
    scheduler_monitor: str,
    scheduler_factor: float,
    scheduler_patience: int,
    scheduler_threshold: float,
    scheduler_min_lr: float,
    best_acc_eps: float,
    best_loss_eps: float,
    interaction_yaw_degrees: float,
    interaction_pitch_degrees: float,
    fold_name: str,
) -> dict[str, Any]:
    if early_stopping_patience < 0:
        raise ValueError("early_stopping_patience must be non-negative.")
    criterion = nn.CrossEntropyLoss()
    stats = prepare_standardization_stats(standardization_stats, device)
    class_mask = _two_person_class_mask(
        num_classes,
        two_person_class_ids,
        device,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = _build_scheduler(
        optimizer,
        scheduler_type,
        scheduler_monitor,
        scheduler_factor,
        scheduler_patience,
        scheduler_threshold,
        scheduler_min_lr,
    )
    history: dict[str, Any] = {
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
        "stopped_epoch": None,
    }
    best_state = None
    best_val_acc = -1.0
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    epoch_range = range(1, num_epochs + 1)
    progress = (
        tqdm(epoch_range, desc=fold_name, unit="epoch", **TQDM_STYLE)
        if use_tqdm
        else epoch_range
    )

    for epoch in progress:
        lr_used = float(optimizer.param_groups[0]["lr"])
        train_result = run_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer=optimizer,
            device=device,
            epoch_idx=epoch,
            num_epochs=num_epochs,
            phase=f"{fold_name}_train",
            use_tqdm=use_tqdm,
            standardization_stats=stats,
            two_person_class_mask=class_mask,
            interaction_yaw_degrees=interaction_yaw_degrees,
            interaction_pitch_degrees=interaction_pitch_degrees,
        )
        val_result = run_one_epoch(
            model,
            val_loader,
            criterion,
            device=device,
            epoch_idx=epoch,
            num_epochs=num_epochs,
            phase=f"{fold_name}_validation",
            use_tqdm=use_tqdm,
            standardization_stats=stats,
            two_person_class_mask=class_mask,
        )
        train_group = train_result["group_metrics"]
        val_group = val_result["group_metrics"]
        if train_group is None or val_group is None:
            raise RuntimeError("Action group metrics were not collected.")

        history["train_loss"].append(train_result["loss"])
        history["train_acc"].append(train_result["top1_acc"])
        history["train_single_person_acc"].append(train_group["single_person_acc"])
        history["train_two_person_acc"].append(train_group["two_person_acc"])
        history["val_loss"].append(val_result["loss"])
        history["val_acc"].append(val_result["top1_acc"])
        history["val_single_person_acc"].append(val_group["single_person_acc"])
        history["val_two_person_acc"].append(val_group["two_person_acc"])
        history["lr"].append(lr_used)

        is_better = (
            val_result["top1_acc"] > best_val_acc + best_acc_eps
            or (
                abs(val_result["top1_acc"] - best_val_acc) <= best_acc_eps
                and val_result["loss"] < best_val_loss - best_loss_eps
            )
        )
        if is_better:
            best_val_acc = val_result["top1_acc"]
            best_val_loss = val_result["loss"]
            history["best_epoch"] = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if scheduler is not None:
            scheduler_value = (
                val_result["loss"]
                if scheduler_monitor == "val_loss"
                else val_result["top1_acc"]
            )
            scheduler.step(scheduler_value)

        status = (
            f"{epochs_without_improvement}/{early_stopping_patience}"
            if early_stopping_patience > 0
            else "off"
        )
        message = (
            f"{fold_name} [{epoch:02d}/{num_epochs}] | lr={lr_used:.2e} | "
            f"train_loss={train_result['loss']:.4f} "
            f"train_top1={train_result['top1_acc']:.4f} | "
            f"val_loss={val_result['loss']:.4f} "
            f"val_top1={val_result['top1_acc']:.4f} | "
            f"early_stop={status}"
        )
        if use_tqdm:
            tqdm.write(message)
        else:
            print(message)

        if (
            early_stopping_patience > 0
            and epochs_without_improvement >= early_stopping_patience
        ):
            history["stopped_epoch"] = epoch
            break

    if best_state is None:
        raise RuntimeError(f"{fold_name} did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    return history


def build_final_training_plan(
    fold_histories: Sequence[dict[str, Any]],
) -> tuple[int, list[float]]:
    if not fold_histories:
        raise ValueError("At least one fold history is required.")
    best_epochs = [int(history["best_epoch"]) for history in fold_histories]
    final_epochs = max(1, int(median(best_epochs) + 0.5))
    lr_schedule = []
    for epoch_idx in range(final_epochs):
        epoch_lrs = [
            float(history["lr"][epoch_idx])
            for history in fold_histories
            if epoch_idx < len(history["lr"])
        ]
        if not epoch_lrs:
            raise RuntimeError(f"No fold learning rate exists for epoch {epoch_idx + 1}.")
        lr_schedule.append(float(median(epoch_lrs)))
    return final_epochs, lr_schedule


def train_full_dataset(
    model: nn.Module,
    train_loader: DataLoader,
    num_classes: int,
    two_person_class_ids: Sequence[int],
    lr_schedule: Sequence[float],
    weight_decay: float,
    standardization_stats: dict | None,
    device: str,
    use_tqdm: bool,
    interaction_yaw_degrees: float,
    interaction_pitch_degrees: float,
) -> dict[str, Any]:
    if not lr_schedule:
        raise ValueError("The final learning-rate schedule cannot be empty.")
    criterion = nn.CrossEntropyLoss()
    stats = prepare_standardization_stats(standardization_stats, device)
    class_mask = _two_person_class_mask(
        num_classes,
        two_person_class_ids,
        device,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(lr_schedule[0]),
        weight_decay=weight_decay,
    )
    history: dict[str, Any] = {
        "train_loss": [],
        "train_acc": [],
        "train_single_person_acc": [],
        "train_two_person_acc": [],
        "lr": [],
    }
    epoch_range = range(1, len(lr_schedule) + 1)
    progress = (
        tqdm(epoch_range, desc="final_full_train", unit="epoch", **TQDM_STYLE)
        if use_tqdm
        else epoch_range
    )
    for epoch in progress:
        lr_used = float(lr_schedule[epoch - 1])
        for group in optimizer.param_groups:
            group["lr"] = lr_used
        result = run_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer=optimizer,
            device=device,
            epoch_idx=epoch,
            num_epochs=len(lr_schedule),
            phase="final_full_train",
            use_tqdm=use_tqdm,
            standardization_stats=stats,
            two_person_class_mask=class_mask,
            interaction_yaw_degrees=interaction_yaw_degrees,
            interaction_pitch_degrees=interaction_pitch_degrees,
        )
        group_metrics = result["group_metrics"]
        if group_metrics is None:
            raise RuntimeError("Action group metrics were not collected.")
        history["train_loss"].append(result["loss"])
        history["train_acc"].append(result["top1_acc"])
        history["train_single_person_acc"].append(
            group_metrics["single_person_acc"]
        )
        history["train_two_person_acc"].append(
            group_metrics["two_person_acc"]
        )
        history["lr"].append(lr_used)
        message = (
            f"Final full train [{epoch:02d}/{len(lr_schedule)}] | "
            f"lr={lr_used:.2e} loss={result['loss']:.4f} "
            f"top1={result['top1_acc']:.4f}"
        )
        if use_tqdm:
            tqdm.write(message)
        else:
            print(message)
    return history


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    num_classes: int,
    two_person_class_ids: Sequence[int],
    standardization_stats: dict | None,
    device: str,
    use_tqdm: bool,
    phase: str,
) -> tuple[float, float, ClassificationMetrics, EpochResult]:
    criterion = nn.CrossEntropyLoss()
    stats = prepare_standardization_stats(standardization_stats, device)
    result = run_one_epoch(
        model,
        loader,
        criterion,
        device=device,
        phase=phase,
        use_tqdm=use_tqdm,
        standardization_stats=stats,
        collect_predictions=True,
    )
    targets = result["targets"]
    predictions = result["predictions"]
    if targets is None or predictions is None:
        raise RuntimeError(f"Predictions were not collected for {phase}.")
    metrics = build_classification_metrics(
        targets,
        predictions,
        num_classes,
        two_person_class_ids,
    )
    return result["loss"], result["top1_acc"], metrics, result
