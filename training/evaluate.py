"""Test-set evaluation with full classification metrics."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, top_k_accuracy_score
from torch.utils.data import DataLoader

from models.transfer_model import TransferModel

logger = logging.getLogger(__name__)


def _index_to_hiragana(label_map: dict) -> dict[int, str]:

    return {idx: char for char, idx in label_map.items()}


def run_evaluation(
    model: TransferModel,
    test_loader: DataLoader,
    label_map: dict,
    romaji_map: dict,
    config: dict,
    device: torch.device,
) -> dict:
    """Evaluate the best checkpoint on the held-out test set.
    """
    checkpoint_path = Path(config["paths"]["checkpoint_dir"]) / "best_model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    label_map = checkpoint.get("label_map", label_map)
    romaji_map = {int(k): v for k, v in checkpoint.get("romaji_map", romaji_map).items()}
    index_to_hiragana = _index_to_hiragana(label_map)

    all_logits: list[np.ndarray] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            all_logits.append(logits.cpu().numpy())
            all_labels.extend(labels.numpy().tolist())

    logits_array = np.concatenate(all_logits, axis=0)
    labels_array = np.array(all_labels)
    num_classes = config["dataset"]["num_classes"]
    class_labels = list(range(num_classes))

    probs = torch.softmax(torch.tensor(logits_array), dim=1).numpy()
    preds = logits_array.argmax(axis=1)

    top1_acc = 100.0 * (preds == labels_array).mean()
    top5_acc = 100.0 * top_k_accuracy_score(
        labels_array, probs, k=5, labels=class_labels
    )

    target_names = [romaji_map[i] for i in class_labels]
    report_dict = classification_report(
        labels_array,
        preds,
        labels=class_labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(labels_array, preds, labels=class_labels)

    per_class_acc = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
    sorted_indices = np.argsort(per_class_acc)[::-1]

    logger.info("=== Test Set Results ===")
    logger.info("Top-1 accuracy: %.2f%%", top1_acc)
    logger.info("Top-5 accuracy: %.2f%%", top5_acc)
    logger.info("Macro precision: %.4f", report_dict["macro avg"]["precision"])
    logger.info("Macro recall: %.4f", report_dict["macro avg"]["recall"])
    logger.info("Macro F1: %.4f", report_dict["macro avg"]["f1-score"])
    logger.info("Weighted precision: %.4f", report_dict["weighted avg"]["precision"])
    logger.info("Weighted recall: %.4f", report_dict["weighted avg"]["recall"])
    logger.info("Weighted F1: %.4f", report_dict["weighted avg"]["f1-score"])

    logger.info("Top 5 best classes:")
    for idx in sorted_indices[:5]:
        logger.info(
            "  %s (%s): %.2f%%",
            index_to_hiragana[idx],
            romaji_map[idx],
            100.0 * per_class_acc[idx],
        )

    logger.info("Top 5 worst classes:")
    for idx in sorted_indices[-5:][::-1]:
        logger.info(
            "  %s (%s): %.2f%%",
            index_to_hiragana[idx],
            romaji_map[idx],
            100.0 * per_class_acc[idx],
        )

    return {
        "top1_accuracy": top1_acc,
        "top5_accuracy": top5_acc,
        "macro_precision": report_dict["macro avg"]["precision"],
        "macro_recall": report_dict["macro avg"]["recall"],
        "macro_f1": report_dict["macro avg"]["f1-score"],
        "weighted_precision": report_dict["weighted avg"]["precision"],
        "weighted_recall": report_dict["weighted avg"]["recall"],
        "weighted_f1": report_dict["weighted avg"]["f1-score"],
        "classification_report": report_dict,
        "confusion_matrix": cm,
        "romaji_map": romaji_map,
        "label_map": label_map,
    }
