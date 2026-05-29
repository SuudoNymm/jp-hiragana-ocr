

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_grayscale(img_path: Path) -> np.ndarray | None:
    """Read a grayscale image from disk, supporting Unicode file paths.
    """
    buffer = np.fromfile(str(img_path), dtype=np.uint8)
    return cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)


def write_grayscale(img_path: Path, image: np.ndarray) -> bool:
    """Write a grayscale image to disk, supporting Unicode file paths.
    """
    suffix = img_path.suffix if img_path.suffix else ".png"
    success, encoded = cv2.imencode(suffix, image)
    if not success:
        return False
    encoded.tofile(str(img_path))
    return True
