

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch

from data.loader import get_dataloaders, load_config
from models.transfer_model import TransferModel
from training.evaluate import run_evaluation
from training.train import run_training
from visualisation.metrics_plot import (
    plot_augmentation_samples,
    plot_confusion_matrix,
    plot_per_class_f1,
    plot_training_curves,
)

logger = logging.getLogger(__name__)


def _detect_device() -> torch.device:
    """Select the best available compute device.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _set_seeds(seed: int) -> None:
    """Set random seeds for reproducibility across libraries.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def _apply_debug_overrides(config: dict) -> dict:
    """Apply reduced settings for fast debug runs.
    """
    config = config.copy()
    config["dataset"] = {**config["dataset"], "batch_size": 8}
    config["training"] = {
        **config["training"],
        "stage1_epochs": 2,
        "stage2_epochs": 2,
    }
    config["_debug_subset_frac"] = 0.10
    return config


def _log_class_distribution(label_map: dict, train_loader) -> None:
    """Logs a summary of class distribution in the training set.
    """
    index_to_hiragana = {idx: char for char, idx in label_map.items()}
    counts: dict[int, int] = {}
    for _, labels in train_loader:
        for label in labels.tolist():
            counts[label] = counts.get(label, 0) + 1

    logger.info("Training set class distribution (%d classes):", len(counts))
    for idx in sorted(counts):
        logger.info("  %s: %d samples", index_to_hiragana.get(idx, idx), counts[idx])


def _print_summary_table(metrics: dict) -> None:
    """Print a final summary table of evaluation metrics.
    """
    rows = [
        ("Top-1 Accuracy", f"{metrics['top1_accuracy']:.2f}%"),
        ("Top-5 Accuracy", f"{metrics['top5_accuracy']:.2f}%"),
        ("Macro Precision", f"{metrics['macro_precision']:.4f}"),
        ("Macro Recall", f"{metrics['macro_recall']:.4f}"),
        ("Macro F1", f"{metrics['macro_f1']:.4f}"),
        ("Weighted Precision", f"{metrics['weighted_precision']:.4f}"),
        ("Weighted Recall", f"{metrics['weighted_recall']:.4f}"),
        ("Weighted F1", f"{metrics['weighted_f1']:.4f}"),
    ]

    width = max(len(name) for name, _ in rows) + 2
    logger.info("=== Final Summary ===")
    for name, value in rows:
        logger.info(f"{name:<{width}} {value}")


def main() -> None:
    """Orchestrate data loading, training, evaluation, and visualisation."""
    parser = argparse.ArgumentParser(description="Hiragana OCR training pipeline.")
    parser.add_argument("--skip_train", action="store_true", help="Skip training stage.")
    parser.add_argument("--skip_eval", action="store_true", help="Skip evaluation stage.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Path to configuration file.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run with reduced epochs, batch size, and dataset fraction.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = load_config(args.config)
    if args.debug:
        config = _apply_debug_overrides(config)
        logger.info(
            "DEBUG MODE ACTIVE — batch_size=8, stage1_epochs=2, stage2_epochs=2, "
            "using 10%% of dataset."
        )

    seed = config["training"]["seed"]
    _set_seeds(seed)

    device = _detect_device()
    logger.info(
        "Device: %s (CUDA available: %s)",
        device,
        torch.cuda.is_available(),
    )

    plots_dir = Path(config["paths"]["plots_dir"])
    plots_dir.mkdir(parents=True, exist_ok=True)
    Path(config["paths"]["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader, label_map, romaji_map, char_ref = get_dataloaders(
        config
    )

    _log_class_distribution(label_map, train_loader)

    plot_augmentation_samples(
        dataset_path=Path(config["dataset"]["path"]),
        config=config,
        save_path=plots_dir / "augmentation_samples.png",
    )
    logger.info("Saved augmentation samples plot.")

    num_classes = config["dataset"]["num_classes"]
    model = TransferModel(num_classes=num_classes, config=config)

    history = None
    if not args.skip_train:
        history = run_training(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config,
            device=device,
            label_map=label_map,
            romaji_map=romaji_map,
        )
        plot_training_curves(history, plots_dir / "training_curves.png")
        logger.info("Saved training curves plot.")

    metrics = None
    if not args.skip_eval:
        metrics = run_evaluation(
            model=model,
            test_loader=test_loader,
            label_map=label_map,
            romaji_map=romaji_map,
            config=config,
            device=device,
        )
        romaji_lookup = {int(k): v for k, v in metrics["romaji_map"].items()}
        class_names = [romaji_lookup[i] for i in range(config["dataset"]["num_classes"])]
        plot_confusion_matrix(
            metrics["confusion_matrix"],
            class_names,
            plots_dir / "confusion_matrix.png",
        )
        plot_per_class_f1(
            metrics["classification_report"],
            plots_dir / "per_class_f1.png",
        )
        logger.info("Saved confusion matrix and per-class F1 plots.")
        _print_summary_table(metrics)

    logger.info("Pipeline finished successfully.")


if __name__ == "__main__":
    main()
