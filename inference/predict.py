"""Single-image hiragana prediction CLI."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import torch
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.loader import get_eval_transforms, load_config, preprocess_image
from models.transfer_model import TransferModel
from visualisation.confidence import plot_top5_confidence

logger = logging.getLogger(__name__)


def _detect_device() -> torch.device:
    """Select the best available compute device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _print_prediction_table(
    probs: torch.Tensor,
    top_k: int,
    label_map: dict[str, int],
    romaji_map: dict[int, str],
) -> None:
    """Print a formatted ranked prediction table to stdout."""
    index_to_hiragana = {idx: char for char, idx in label_map.items()}
    romaji_lookup = {int(k): v for k, v in romaji_map.items()}
    top_probs, top_indices = probs.topk(top_k)

    header = f"{'Rank':>4}  {'Character':>9}  {'Romaji':>6}  {'Confidence':>10}"
    separator = f"{'----':>4}  {'---------':>9}  {'------':>6}  {'----------':>10}"
    print(header)
    print(separator)
    for rank, (prob, idx_tensor) in enumerate(zip(top_probs, top_indices), start=1):
        idx = int(idx_tensor.item())
        hiragana = index_to_hiragana[idx]
        romaji = romaji_lookup[idx]
        confidence = f"{prob.item() * 100:.1f}%"
        print(f"{rank:>4}  {hiragana:>9}  {romaji:>6}  {confidence:>10}")


def main() -> None:
    """Run single-image hiragana prediction from the command line."""
    parser = argparse.ArgumentParser(description="Predict hiragana from a handwritten image.")
    parser.add_argument("--image", type=Path, required=True, help="Path to input image.")
    parser.add_argument("--top_k", type=int, default=5, help="Number of top predictions.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/checkpoints/best_model.pt"),
        help="Path to model checkpoint.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Path to configuration file.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    config = load_config(args.config)
    device = _detect_device()
    logger.info("Using device: %s", device)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    num_classes = checkpoint["num_classes"]
    backbone = checkpoint["backbone"]
    label_map = checkpoint["label_map"]
    romaji_map = checkpoint["romaji_map"]

    model_config = config.copy()
    model_config["model"] = {**config["model"], "backbone": backbone}
    model = TransferModel(num_classes=num_classes, config=model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    ref_path = Path(config["paths"]["char_reference_images"])
    with ref_path.open("r", encoding="utf-8") as handle:
        char_reference_images = json.load(handle)

    image_size = config["dataset"]["image_size"]
    processed = preprocess_image(args.image, image_size)
    pil_image = Image.fromarray(processed)
    transform = get_eval_transforms()
    tensor = transform(pil_image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor).squeeze(0).cpu()

    probs = torch.softmax(logits, dim=0)
    _print_prediction_table(probs, args.top_k, label_map, romaji_map)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plot_path = Path(config["paths"]["plots_dir"]) / f"prediction_{timestamp}.png"
    plot_top5_confidence(
        image_path=args.image,
        logits=logits,
        label_map=label_map,
        romaji_map=romaji_map,
        char_reference_images=char_reference_images,
        config=config,
        save_path=plot_path,
    )
    logger.info("Saved confidence graphic to %s", plot_path)


if __name__ == "__main__":
    main()
