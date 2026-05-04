from typing import Optional

import torch
import torch.nn as nn
from tqdm.auto import tqdm


def run_one_epoch(
    model,
    loader,
    criterion,
    optimizer=None,
    device: str = "cpu",
    epoch_idx: Optional[int] = None,
    num_epochs: Optional[int] = None,
    phase: str = "train",
    use_tqdm: bool = True,
):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    iterator = loader
    if use_tqdm:
        iterator = tqdm(
            loader,
            desc=f"{phase} | epoch {epoch_idx}/{num_epochs}" if epoch_idx is not None else phase,
            leave=False,
        )

    for x, lengths, y in iterator:
        x = x.to(device)
        lengths = lengths.to(device)
        y = y.to(device)

        with torch.set_grad_enabled(is_train):
            logits = model(x, lengths)
            loss = criterion(logits, y)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        preds = logits.argmax(dim=1)
        total_loss += loss.item() * y.size(0)
        total_correct += (preds == y).sum().item()
        total_samples += y.size(0)

        if use_tqdm and total_samples > 0:
            avg_loss_so_far = total_loss / total_samples
            avg_acc_so_far = total_correct / total_samples
            iterator.set_postfix({
                "loss": f"{avg_loss_so_far:.4f}",
                "acc": f"{avg_acc_so_far:.4f}",
            })

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc


def train_model(
    model,
    train_loader,
    val_loader,
    num_epochs: int,
    lr: float,
    weight_decay: float,
    device: str = "cpu",
    use_tqdm: bool = True,
):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_state = None
    best_val_acc = -1.0

    epoch_range = range(1, num_epochs + 1)

    if use_tqdm:
        progress_bar = tqdm(epoch_range, desc="Full training progress")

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
                phase="val",
                use_tqdm=use_tqdm,
            )

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            progress_bar.set_postfix({
                "train_loss": f"{train_loss:.4f}",
                "train_acc": f"{train_acc:.4f}",
                "val_loss": f"{val_loss:.4f}",
                "val_acc": f"{val_acc:.4f}",
                "best_val_acc": f"{best_val_acc:.4f}",
            })

            print(
                f"Epoch [{epoch:02d}/{num_epochs}] | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            )

    else:
        for epoch in epoch_range:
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
                phase="val",
                use_tqdm=use_tqdm,
            )

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            print(
                f"Epoch [{epoch:02d}/{num_epochs}] | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history, best_val_acc