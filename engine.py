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
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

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
        if isinstance(x, dict):
            x = {
                key: value.to(device, non_blocking=True)
                for key, value in x.items()
            }
        else:
            x = x.to(device, non_blocking=True)

        lengths = lengths.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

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
        total_loss += loss.detach().item() * batch_size
        total_correct += (preds == y).sum().detach().item()
        total_samples += batch_size

        if use_tqdm and total_samples > 0 and batch_idx % 10 == 0:
            avg_loss_so_far = total_loss / total_samples
            avg_acc_so_far = total_correct / total_samples

            iterator.set_postfix({
                "loss": f"{avg_loss_so_far:.4f}",
                "top1": f"{avg_acc_so_far:.4f}",
            })

    avg_loss = total_loss / total_samples
    top1_acc = total_correct / total_samples

    return avg_loss, top1_acc


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    num_epochs: int,
    lr: float,
    weight_decay: float,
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
) -> tuple[nn.Module, dict[str, object], float, float, float]:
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
        "val_loss": [],
        "val_acc": [],
        "lr": [],
        "best_epoch": None,
        "best_val_acc": None,
        "best_val_loss": None,
        "stopped_epoch": None,
        "final_test_loss": None,
        "final_test_acc": None,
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
        train_loss, train_acc = run_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch_idx=epoch,
            num_epochs=num_epochs,
            phase="train",
            use_tqdm=use_tqdm,
        )

        val_loss, val_acc = run_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            optimizer=None,
            device=device,
            epoch_idx=epoch,
            num_epochs=num_epochs,
            phase="validation",
            use_tqdm=use_tqdm,
        )

        # Step the learning rate scheduler after validation.
        if scheduler is not None:
            metric = val_loss if scheduler_monitor == "val_loss" else val_acc
            scheduler.step(metric)

        current_lr = float(optimizer.param_groups[0]["lr"])

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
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

    final_test_loss, final_test_acc = run_one_epoch(
        model=model,
        loader=test_loader,
        criterion=criterion,
        optimizer=None,
        device=device,
        epoch_idx=None,
        num_epochs=None,
        phase="official_test_final",
        use_tqdm=use_tqdm,
    )

    history["final_test_loss"] = final_test_loss
    history["final_test_acc"] = final_test_acc

    print(
        f"Best validation Top-1 accuracy: {best_val_acc:.4f} "
        f"with validation loss={best_val_loss:.4f} "
        f"at epoch {best_epoch}"
    )
    print(
        f"Final official test loss={final_test_loss:.4f} "
        f"official_test_top1={final_test_acc:.4f}"
    )

    return model, history, best_val_acc, final_test_loss, final_test_acc
