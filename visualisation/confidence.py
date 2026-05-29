"""Top-5 softmax confidence visualisation with reference character images."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.gridspec import GridSpec

from data.loader import preprocess_image
from utils.image_io import read_grayscale
from utils.plot_fonts import configure_matplotlib_fonts, format_class_label

CONFIDENCE_HIGH = 0.80
CONFIDENCE_MID = 0.50
COLOR_HIGH = "#2ecc71"
COLOR_MID = "#f39c12"
COLOR_LOW = "#e74c3c"


def _confidence_color(probability: float) -> str:
    """Return bar colour based on softmax confidence threshold.
    """
    if probability >= CONFIDENCE_HIGH:
        return COLOR_HIGH
    if probability >= CONFIDENCE_MID:
        return COLOR_MID
    return COLOR_LOW


def plot_top5_confidence(
    image_path: Path,
    logits: torch.Tensor | np.ndarray | list[float],
    label_map: dict[str, int],
    romaji_map: dict[int, str],
    char_reference_images: dict[int, str] | dict[str, str],
    config: dict,
    save_path: Path | None = None,
) -> None:
    """Render a two-panel figure with the input image and top-5 predictions.
    """
    configure_matplotlib_fonts()
    image_size = config["dataset"]["image_size"]

    ref_images: dict[int, str] = {}
    for key, value in char_reference_images.items():
        ref_images[int(key)] = value

    romaji_lookup = {int(k): v for k, v in romaji_map.items()}

    query_processed = preprocess_image(Path(image_path), image_size)
    logits_tensor = logits.detach().float() if isinstance(logits, torch.Tensor) else torch.tensor(logits, dtype=torch.float32)
    probs = torch.softmax(logits_tensor, dim=0)
    top5_probs, top5_indices = probs.topk(5)

    fig = plt.figure(figsize=(12, 8))
    gs = GridSpec(5, 2, figure=fig, width_ratios=[1, 2], wspace=0.3, hspace=0.6)

    ax_input = fig.add_subplot(gs[:, 0])
    ax_input.imshow(query_processed, cmap="gray")
    ax_input.set_title("Input Image")
    ax_input.axis("off")

    for row, (prob, class_idx_tensor) in enumerate(zip(top5_probs, top5_indices)):
        class_idx = int(class_idx_tensor.item())
        probability = float(prob.item())
        romaji = romaji_lookup[class_idx]

        row_gs = gs[row, 1].subgridspec(1, 3, width_ratios=[0.25, 0.35, 0.4], wspace=0.4)
        if row == 0:
            for sub_ax in [
                fig.add_subplot(row_gs[0, 0]),
                fig.add_subplot(row_gs[0, 1]),
                fig.add_subplot(row_gs[0, 2]),
            ]:
                sub_ax.set_facecolor("#eef6ff")

        ax_ref = fig.add_subplot(row_gs[0, 0])
        ref_path = ref_images.get(class_idx)
        if ref_path and Path(ref_path).exists():
            ref_img = read_grayscale(Path(ref_path))
            ax_ref.imshow(ref_img, cmap="gray")
        ax_ref.axis("off")

        ax_label = fig.add_subplot(row_gs[0, 1])
        ax_label.axis("off")
        ax_label.text(
            0.0,
            0.5,
            format_class_label(romaji),
            fontsize=14,
            va="center",
            ha="left",
            transform=ax_label.transAxes,
        )

        ax_bar = fig.add_subplot(row_gs[0, 2])
        ax_bar.set_xlim(0, 1)
        ax_bar.set_ylim(0, 1)
        ax_bar.axis("off")
        bar_color = _confidence_color(probability)
        ax_bar.barh(0.5, probability, height=0.4, color=bar_color, left=0)
        ax_bar.text(
            min(probability + 0.02, 0.95),
            0.5,
            f"{probability * 100:.1f}%",
            va="center",
            ha="left",
            fontsize=11,
        )

    fig.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
