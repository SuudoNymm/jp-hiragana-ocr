"""Training curves, confusion matrix, F1 chart, and augmentation samples."""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import LogNorm
from PIL import Image

from data.loader import IMAGE_EXTENSIONS, _discover_dataset_root, get_train_transforms, preprocess_image
from utils.plot_fonts import configure_matplotlib_fonts, format_class_label

F1_LOW = 0.5
F1_MID = 0.75
COLOR_LOW = "#e74c3c"
COLOR_MID = "#f39c12"
COLOR_HIGH = "#2ecc71"


def plot_training_curves(history: dict, save_path: Path) -> None:
    """Plot training and validation loss with validation accuracy curves.
    """
    epochs = range(1, len(history["train_loss"]) + 1)
    stage_boundary = history["stage_boundary"]

    fig, ax_loss = plt.subplots(figsize=(10, 6))
    ax_acc = ax_loss.twinx()

    ax_loss.plot(epochs, history["train_loss"], label="Train Loss", color="#3498db")
    ax_loss.plot(epochs, history["val_loss"], label="Val Loss", color="#9b59b6")
    ax_acc.plot(epochs, history["val_acc_top1"], label="Val Top-1 Acc", color="#2ecc71")
    ax_acc.plot(epochs, history["val_acc_top5"], label="Val Top-5 Acc", color="#f39c12")

    if stage_boundary > 0:
        ax_loss.axvline(
            stage_boundary,
            color="#95a5a6",
            linestyle="--",
            linewidth=1.5,
            label="Fine-tuning begins",
        )

    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_loss.set_title("Training Curves")

    lines_loss, labels_loss = ax_loss.get_legend_handles_labels()
    lines_acc, labels_acc = ax_acc.get_legend_handles_labels()
    ax_loss.legend(lines_loss + lines_acc, labels_loss + labels_acc, loc="upper right")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], save_path: Path) -> None:
    """Plot a confusion matrix heatmap with optional logarithmic colour scaling.
    """
    off_diagonal = cm.copy()
    np.fill_diagonal(off_diagonal, 0)
    use_log = off_diagonal.max() > 10

    fig, ax = plt.subplots(figsize=(14, 12))
    norm = LogNorm() if use_log else None
    sns.heatmap(
        cm,
        xticklabels=class_names,
        yticklabels=class_names,
        cmap="Blues",
        norm=norm,
        ax=ax,
        cbar_kws={"label": "Count"},
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0, fontsize=7)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_f1(report_dict: dict, save_path: Path) -> None:
    """Plot a horizontal bar chart of per-class F1 scores.
    """
    configure_matplotlib_fonts()
    class_entries = [
        (name, metrics["f1-score"])
        for name, metrics in report_dict.items()
        if name not in {"accuracy", "macro avg", "weighted avg"}
    ]
    class_entries.sort(key=lambda item: item[1])

    names = [entry[0] for entry in class_entries]
    f1_scores = [entry[1] for entry in class_entries]
    labels = [format_class_label(romaji) for romaji in names]

    colors = []
    for score in f1_scores:
        if score < F1_LOW:
            colors.append(COLOR_LOW)
        elif score <= F1_MID:
            colors.append(COLOR_MID)
        else:
            colors.append(COLOR_HIGH)

    macro_f1 = report_dict["macro avg"]["f1-score"]

    fig, ax = plt.subplots(figsize=(10, 14))
    ax.barh(labels, f1_scores, color=colors)
    ax.axvline(macro_f1, color="#7f8c8d", linestyle="--", linewidth=1.5, label="Macro avg")
    ax.set_xlabel("F1 Score")
    ax.set_title("Per-Class F1 Scores")
    ax.set_xlim(0, 1.05)
    ax.legend(loc="lower right")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_augmentation_samples(
    dataset_path: Path,
    config: dict,
    save_path: Path,
    n_augmented: int = 5,
) -> None:
    """Visualise one preprocessed image and several augmented variants.
    """
    configure_matplotlib_fonts()
    image_size = config["dataset"]["image_size"]
    seed = config["training"]["seed"]

    image_paths: list[Path] = []
    dataset_root = _discover_dataset_root(dataset_path)
    for class_dir in dataset_root.iterdir():
        if class_dir.is_dir():
            image_paths.extend(
                p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
            )
    if not image_paths:
        raise FileNotFoundError(f"No images found under {dataset_path}")

    rng = random.Random(seed)
    chosen_path = rng.choice(image_paths)
    processed = preprocess_image(chosen_path, image_size)
    pil_image = Image.fromarray(processed)

    train_transform = get_train_transforms(image_size)
    augmented = [train_transform(pil_image) for _ in range(n_augmented)]

    n_cols = 1 + n_augmented
    fig, axes = plt.subplots(1, n_cols, figsize=(2.5 * n_cols, 3))

    axes[0].imshow(processed, cmap="gray")
    axes[0].set_title("Original")
    axes[0].axis("off")

    for idx, tensor in enumerate(augmented, start=1):
        img = tensor.permute(1, 2, 0).numpy()
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = np.clip(img * std + mean, 0, 1)
        axes[idx].imshow(img)
        axes[idx].set_title(f"Aug {idx}")
        axes[idx].axis("off")

    fig.suptitle(f"Augmentation Samples — {chosen_path.name}")
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
