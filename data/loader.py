"""Data loading, preprocessing, and DataLoader construction for hiragana OCR."""

from __future__ import annotations

import json
import logging
import random
import sys
from collections import Counter
from collections.abc import Callable
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from utils.kana_map import FOLDER_NAME_TO_HIRAGANA, HIRAGANA_TO_ROMAJI
from utils.image_io import read_grayscale

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CROP_MARGIN_PX = 10
IMBALANCE_RATIO_THRESHOLD = 3
MIN_TRAIN_SAMPLES_WARNING = 5


def preprocess_image(img_path: Path, image_size: int) -> np.ndarray:
    """Apply grayscale load, Otsu binarisation, crop, pad, and resize preprocessing.

    Args:
        img_path: Path to the source image file.
        image_size: Target square side length in pixels.

    Returns:
        Preprocessed single-channel uint8 numpy array of shape (image_size, image_size).
    """
    img = read_grayscale(img_path)
    if img is None:
        raise ValueError(f"Unable to read image: {img_path}")

    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        logger.warning("No contours found in %s; returning resized original image.", img_path)
        return cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)

    x_min = min(cv2.boundingRect(c)[0] for c in contours)
    y_min = min(cv2.boundingRect(c)[1] for c in contours)
    x_max = max(cv2.boundingRect(c)[0] + cv2.boundingRect(c)[2] for c in contours)
    y_max = max(cv2.boundingRect(c)[1] + cv2.boundingRect(c)[3] for c in contours)

    cropped = binary[y_min:y_max, x_min:x_max]
    height, width = cropped.shape[:2]
    side = max(height, width)
    pad_top = (side - height) // 2
    pad_bottom = side - height - pad_top
    pad_left = (side - width) // 2
    pad_right = side - width - pad_left

    squared = cv2.copyMakeBorder(
        cropped,
        pad_top + CROP_MARGIN_PX,
        pad_bottom + CROP_MARGIN_PX,
        pad_left + CROP_MARGIN_PX,
        pad_right + CROP_MARGIN_PX,
        cv2.BORDER_CONSTANT,
        value=0,
    )

    resized = cv2.resize(squared, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return resized


def get_train_transforms(image_size: int) -> transforms.Compose:
    """Build the training augmentation pipeline.

    Args:
        image_size: Target spatial size for RandomResizedCrop.

    Returns:
        Composed training transforms. RandomHorizontalFlip is intentionally omitted
        because hiragana characters are direction-sensitive.
    """
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.RandomRotation(degrees=15),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), shear=5),
            transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0)),
            transforms.ElasticTransform(alpha=50.0, sigma=5.0),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def get_eval_transforms() -> transforms.Compose:
    """Build validation and test transforms without augmentation.

    Returns:
        Composed evaluation transforms.
    """
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class HiraganaDataset(Dataset):
    """PyTorch dataset that applies preprocessing and transforms to hiragana images."""

    def __init__(
        self,
        samples: list[tuple[Path, int]],
        preprocess_fn: Callable[[Path], np.ndarray],
        transform: transforms.Compose | None = None,
    ) -> None:
        """Initialise the dataset with image paths, labels, and transforms.

        Args:
            samples: List of (image_path, label_index) tuples.
            preprocess_fn: Callable that preprocesses an image path into a numpy array.
            transform: Optional torchvision transform pipeline.
        """
        self.samples = samples
        self.preprocess_fn = preprocess_fn
        self.transform = transform

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Load, preprocess, transform, and return one sample.

        Args:
            index: Sample index.

        Returns:
            Tuple of (image_tensor, label_index).
        """
        img_path, label = self.samples[index]
        processed = self.preprocess_fn(img_path)
        pil_image = Image.fromarray(processed)
        if self.transform is not None:
            pil_image = self.transform(pil_image)
        return pil_image, label


def _resolve_folder_label(folder_name: str) -> str | None:
    """Map a dataset subfolder name to its hiragana character.

    Args:
        folder_name: Subfolder name from the dataset (hiragana or romaji).

    Returns:
        Hiragana character string, or None if the folder name is unrecognised.
    """
    if folder_name in HIRAGANA_TO_ROMAJI:
        return folder_name
    return FOLDER_NAME_TO_HIRAGANA.get(folder_name.lower().strip())


def _discover_dataset_root(dataset_path: Path) -> Path:
    """Find the directory that directly contains per-class subfolders.

    Handles Kaggle archives that add one extra nesting level above class folders.

    Args:
        dataset_path: Configured dataset root path.

    Returns:
        Path to the directory containing class subfolders.
    """
    def count_known_classes(path: Path) -> int:
        return sum(
            1
            for entry in path.iterdir()
            if entry.is_dir() and _resolve_folder_label(entry.name) is not None
        )

    if count_known_classes(dataset_path) >= 10:
        return dataset_path

    best_child: Path | None = None
    best_count = 0
    for child in sorted(dataset_path.iterdir()):
        if not child.is_dir():
            continue
        known = count_known_classes(child)
        if known > best_count:
            best_count = known
            best_child = child

    if best_child is not None and best_count >= 10:
        logger.info("Using nested dataset root: %s", best_child)
        return best_child

    return dataset_path


def _collect_samples(dataset_path: Path) -> tuple[list[tuple[Path, int]], dict[str, int]]:
    """Walk the dataset directory and collect image paths with label indices.

    Args:
        dataset_path: Root directory containing one folder per class (hiragana or romaji).

    Returns:
        Tuple of sample list and hiragana-to-index label map.
    """
    dataset_root = _discover_dataset_root(dataset_path)
    class_dirs = sorted(
        [p for p in dataset_root.iterdir() if p.is_dir()],
        key=lambda p: p.name,
    )

    hiragana_paths: dict[str, list[Path]] = {}
    for class_dir in class_dirs:
        hiragana = _resolve_folder_label(class_dir.name)
        if hiragana is None:
            logger.warning("Unknown class folder '%s'; skipping.", class_dir.name)
            continue

        image_paths = sorted(
            p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not image_paths:
            logger.warning("No images found in folder '%s'; skipping.", class_dir.name)
            continue

        hiragana_paths.setdefault(hiragana, []).extend(image_paths)
        if class_dir.name != hiragana:
            logger.info(
                "Resolved folder '%s' -> %s (%s)",
                class_dir.name,
                hiragana,
                HIRAGANA_TO_ROMAJI[hiragana],
            )

    sorted_hiragana = sorted(hiragana_paths.keys())
    label_map = {hiragana: idx for idx, hiragana in enumerate(sorted_hiragana)}

    samples: list[tuple[Path, int]] = []
    for hiragana in sorted_hiragana:
        label = label_map[hiragana]
        for img_path in hiragana_paths[hiragana]:
            samples.append((img_path, label))

    return samples, label_map


def _split_samples(
    samples: list[tuple[Path, int]],
    train_frac: float,
    val_frac: float,
    seed: int,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Perform a deterministic three-way split of samples.

    Args:
        samples: Full list of (path, label) tuples.
        train_frac: Fraction of samples for training.
        val_frac: Fraction of samples for validation.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of train, validation, and test sample lists.
    """
    rng = random.Random(seed)
    shuffled = samples.copy()
    rng.shuffle(shuffled)

    total = len(shuffled)
    train_size = int(total * train_frac)
    val_size = int(total * val_frac)
    test_size = total - train_size - val_size

    train_samples = shuffled[:train_size]
    val_samples = shuffled[train_size : train_size + val_size]
    test_samples = shuffled[train_size + val_size : train_size + val_size + test_size]
    return train_samples, val_samples, test_samples


def _build_weighted_sampler(train_samples: list[tuple[Path, int]]) -> WeightedRandomSampler | None:
    """Create a WeightedRandomSampler when class imbalance exceeds the threshold.

    Args:
        train_samples: Training subset samples.

    Returns:
        WeightedRandomSampler if imbalance ratio exceeds threshold, else None.
    """
    labels = [label for _, label in train_samples]
    counts = Counter(labels)
    if not counts:
        return None

    max_count = max(counts.values())
    min_count = min(counts.values())
    if min_count == 0 or max_count / min_count <= IMBALANCE_RATIO_THRESHOLD:
        return None

    logger.warning(
        "Class imbalance ratio %.2f exceeds %d; applying WeightedRandomSampler.",
        max_count / min_count,
        IMBALANCE_RATIO_THRESHOLD,
    )
    weights = [1.0 / counts[label] for label in labels]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def get_dataloaders(
    config: dict,
) -> tuple[DataLoader, DataLoader, DataLoader, dict, dict, dict]:
    """Build train, validation, and test DataLoaders with label mappings.

    Args:
        config: Full configuration dictionary loaded from config.yaml.

    Returns:
        Tuple of train_loader, val_loader, test_loader, label_map,
        romaji_map, and char_reference_images.
    """
    dataset_cfg = config["dataset"]
    training_cfg = config["training"]
    paths_cfg = config["paths"]

    dataset_path = Path(dataset_cfg["path"])
    image_size = dataset_cfg["image_size"]
    batch_size = dataset_cfg["batch_size"]
    num_workers = dataset_cfg["num_workers"]
    if sys.platform == "win32" and num_workers > 0:
        logger.info("Windows detected; using num_workers=0 for DataLoader stability.")
        num_workers = 0

    samples, label_map = _collect_samples(dataset_path)
    if not samples:
        raise FileNotFoundError(
            f"No images found under {dataset_path}. Place the Kaggle dataset in data/raw/."
        )

    debug_frac = config.get("_debug_subset_frac")
    if debug_frac is not None:
        total_before = len(samples)
        rng = random.Random(training_cfg["seed"])
        rng.shuffle(samples)
        subset_size = max(1, int(total_before * debug_frac))
        samples = samples[:subset_size]
        logger.info("Debug mode: using %d of %d total samples.", subset_size, total_before)

    romaji_map = {idx: HIRAGANA_TO_ROMAJI[hiragana] for hiragana, idx in label_map.items()}

    char_reference_images: dict[int, str] = {}
    seen_labels: set[int] = set()
    for img_path, label in sorted(samples, key=lambda item: str(item[0])):
        if label not in seen_labels:
            char_reference_images[label] = str(img_path.resolve())
            seen_labels.add(label)

    ref_path = Path(paths_cfg["char_reference_images"])
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    with ref_path.open("w", encoding="utf-8") as handle:
        json.dump({str(k): v for k, v in char_reference_images.items()}, handle, indent=2)
    logger.info("Saved character reference images to %s", ref_path)

    train_samples, val_samples, test_samples = _split_samples(
        samples,
        train_frac=dataset_cfg["train_frac"],
        val_frac=dataset_cfg["val_frac"],
        seed=training_cfg["seed"],
    )

    index_to_hiragana = {idx: hiragana for hiragana, idx in label_map.items()}
    train_label_counts = Counter(label for _, label in train_samples)
    for class_idx, count in train_label_counts.items():
        if count < MIN_TRAIN_SAMPLES_WARNING:
            hiragana = index_to_hiragana.get(class_idx, str(class_idx))
            logger.warning(
                "Class '%s' has only %d training samples (minimum recommended: %d).",
                hiragana,
                count,
                MIN_TRAIN_SAMPLES_WARNING,
            )

    preprocess_fn = partial(preprocess_image, image_size=image_size)

    train_dataset = HiraganaDataset(
        train_samples, preprocess_fn=preprocess_fn, transform=get_train_transforms(image_size)
    )
    val_dataset = HiraganaDataset(
        val_samples, preprocess_fn=preprocess_fn, transform=get_eval_transforms()
    )
    test_dataset = HiraganaDataset(
        test_samples, preprocess_fn=preprocess_fn, transform=get_eval_transforms()
    )

    sampler = _build_weighted_sampler(train_samples)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    logger.info(
        "Dataset split — train: %d, val: %d, test: %d",
        len(train_samples),
        len(val_samples),
        len(test_samples),
    )
    return train_loader, val_loader, test_loader, label_map, romaji_map, char_reference_images


def load_config(config_path: Path) -> dict:
    """Load a YAML configuration file.

    Args:
        config_path: Path to config.yaml.

    Returns:
        Parsed configuration dictionary.
    """
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)
