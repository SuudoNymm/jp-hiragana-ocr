"""Two-stage training loop with early stopping and checkpointing."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader

from models.transfer_model import TransferModel

logger = logging.getLogger(__name__)


def _create_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str,
    t_max: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Create a learning-rate scheduler from configuration.
    """
    if scheduler_name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=t_max)
    if scheduler_name == "step":
        step_size = max(1, t_max // 3)
        return StepLR(optimizer, step_size=step_size, gamma=0.1)
    raise ValueError(f"Unknown scheduler '{scheduler_name}'. Valid options: cosine, step")


def _compute_topk_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    topk: tuple[int, ...] = (1, 5),
) -> dict[int, float]:
    """Compute top-k accuracy for the given logits and targets.
    """
    max_k = max(topk)
    batch_size = targets.size(0)
    _, pred = logits.topk(max_k, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))

    results: dict[int, float] = {}
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0)
        results[k] = 100.0 * correct_k.item() / batch_size
    return results


def _run_epoch(
    model: TransferModel,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float | None, float | None]:
    """Run one training or validation epoch.
    """
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    num_batches = 0
    top1_correct = 0
    top5_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if is_train:
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item()
            num_batches += 1

            batch_size = labels.size(0)
            topk = _compute_topk_accuracy(logits, labels, topk=(1, 5))
            top1_correct += topk[1] * batch_size / 100.0
            top5_correct += topk[5] * batch_size / 100.0
            total_samples += batch_size

    mean_loss = total_loss / max(num_batches, 1)
    if is_train:
        return mean_loss, None, None

    top1 = 100.0 * top1_correct / max(total_samples, 1)
    top5 = 100.0 * top5_correct / max(total_samples, 1)
    return mean_loss, top1, top5


def _train_stage(
    model: TransferModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: dict,
    device: torch.device,
    label_map: dict,
    romaji_map: dict,
    num_epochs: int,
    learning_rate: float,
    stage_name: str,
    history: dict,
    best_val_acc: float,
    checkpoint_path: Path,
) -> tuple[float, dict]:
    """Run one training stage with early stopping and checkpointing.
    """
    training_cfg = config["training"]
    weight_decay = training_cfg["weight_decay"]
    label_smoothing = training_cfg["label_smoothing"]
    patience = training_cfg["early_stopping_patience"]
    scheduler_name = training_cfg["scheduler"]

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = _create_scheduler(optimizer, scheduler_name, num_epochs)

    epochs_without_improvement = 0
    interrupted = False

    try:
        for epoch in range(1, num_epochs + 1):
            train_loss, _, _ = _run_epoch(
                model, train_loader, criterion, device, optimizer=optimizer
            )
            val_loss, val_top1, val_top5 = _run_epoch(
                model, val_loader, criterion, device
            )
            scheduler.step()

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_acc_top1"].append(val_top1)
            history["val_acc_top5"].append(val_top5)

            logger.info(
                "[%s] Epoch %d/%d — train_loss: %.4f, val_loss: %.4f, "
                "val_top1: %.2f%%, val_top5: %.2f%%",
                stage_name,
                epoch,
                num_epochs,
                train_loss,
                val_loss,
                val_top1,
                val_top5,
            )

            if val_top1 > best_val_acc:
                best_val_acc = val_top1
                epochs_without_improvement = 0
                checkpoint = {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "val_accuracy": val_top1,
                    "num_classes": model.num_classes,
                    "backbone": model.backbone_name,
                    "label_map": label_map,
                    "romaji_map": romaji_map,
                }
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(checkpoint, checkpoint_path)
                logger.info("Saved best checkpoint (val_top1: %.2f%%) to %s", val_top1, checkpoint_path)
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    logger.info(
                        "[%s] Early stopping after %d epochs without improvement.",
                        stage_name,
                        patience,
                    )
                    break
    except KeyboardInterrupt:
        interrupted = True
        interrupt_path = checkpoint_path.parent / "interrupted_checkpoint.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": len(history["train_loss"]),
                "val_accuracy": best_val_acc,
                "num_classes": model.num_classes,
                "backbone": model.backbone_name,
                "label_map": label_map,
                "romaji_map": romaji_map,
            },
            interrupt_path,
        )
        logger.info("Training interrupted; saved checkpoint to %s", interrupt_path)
        raise

    if interrupted:
        logger.info("[%s] Stage ended due to keyboard interrupt.", stage_name)

    return best_val_acc, history


def run_training(
    model: TransferModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: dict,
    device: torch.device,
    label_map: dict,
    romaji_map: dict,
) -> dict:
    """Execute two-stage transfer-learning training with checkpointing.
    """
    model.to(device)
    training_cfg = config["training"]
    checkpoint_path = Path(config["paths"]["checkpoint_dir"]) / "best_model.pt"

    history: dict = {
        "train_loss": [],
        "val_loss": [],
        "val_acc_top1": [],
        "val_acc_top5": [],
        "stage_boundary": 0,
    }
    best_val_acc = -1.0

    logger.info("=== Stage 1: Head-only training ===")
    model.freeze_backbone()
    best_val_acc, history = _train_stage(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        label_map=label_map,
        romaji_map=romaji_map,
        num_epochs=training_cfg["stage1_epochs"],
        learning_rate=training_cfg["stage1_lr"],
        stage_name="Stage 1",
        history=history,
        best_val_acc=best_val_acc,
        checkpoint_path=checkpoint_path,
    )
    history["stage_boundary"] = len(history["train_loss"])

    logger.info("=== Stage 2: Full fine-tuning ===")
    model.unfreeze_backbone()
    best_val_acc, history = _train_stage(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        label_map=label_map,
        romaji_map=romaji_map,
        num_epochs=training_cfg["stage2_epochs"],
        learning_rate=training_cfg["stage2_lr"],
        stage_name="Stage 2",
        history=history,
        best_val_acc=best_val_acc,
        checkpoint_path=checkpoint_path,
    )

    logger.info("Training complete. Best validation top-1 accuracy: %.2f%%", best_val_acc)
    return history
