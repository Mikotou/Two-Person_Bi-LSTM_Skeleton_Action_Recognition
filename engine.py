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

    for batch_idx, (x, lengths, y) in enumerate(iterator):
        x = x.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.set_grad_enabled(is_train):
            logits = model(x, lengths)
            loss = criterion(logits, y)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                #Gradient clipping: The gradient norm of the entire model is limited to no more than 5.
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
    model,
    train_loader,
    val_loader,
    test_loader,
    num_epochs: int,
    lr: float,
    weight_decay: float,
    device: str = "cpu",
    use_tqdm: bool = True,
):
    """
    Train with train_loader, select the best checkpoint by val_loader,
    and evaluate the official test_loader only once after training.
    """
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "final_test_loss": None,
        "final_test_acc": None,
    }

    best_state = None #Model parameter dictionary
    best_val_acc = -1.0
    best_epoch = -1 #Record which epoch the best model appeared in.

    epoch_range = range(1, num_epochs + 1)

    if use_tqdm:
        progress_bar = tqdm(epoch_range, desc="Full training progress")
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

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        if use_tqdm:
            progress_bar.set_postfix({
                "train_loss": f"{train_loss:.4f}",
                "train_top1": f"{train_acc:.4f}",
                "val_loss": f"{val_loss:.4f}",
                "val_top1": f"{val_acc:.4f}",
                "best_val_top1": f"{best_val_acc:.4f}",
            })

        print(
            f"Epoch [{epoch:02d}/{num_epochs}] | "
            f"train_loss={train_loss:.4f} train_top1={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_top1={val_acc:.4f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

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
        f"at epoch {best_epoch}"
    )
    print(
        f"Final official test loss={final_test_loss:.4f} "
        f"official_test_top1={final_test_acc:.4f}"
    )

    return model, history, best_val_acc, final_test_loss, final_test_acc
