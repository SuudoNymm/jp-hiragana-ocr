

from __future__ import annotations

import logging
from functools import lru_cache

import matplotlib.pyplot as plt
from matplotlib import font_manager

from utils.kana_map import ROMAJI_TO_HIRAGANA

logger = logging.getLogger(__name__)

_FONT_CANDIDATES = (
    "Yu Gothic",
    "Yu Gothic UI",
    "MS Gothic",
    "Meiryo",
    "Noto Sans CJK JP",
    "Hiragino Sans",
    "AppleGothic",
    "IPAGothic",
    "TakaoGothic",
    "Arial Unicode MS",
)


@lru_cache(maxsize=1)
def _find_cjk_font() -> str | None:
   
    available = {font.name for font in font_manager.fontManager.ttflist}
    for candidate in _FONT_CANDIDATES:
        if candidate in available:
            return candidate

    for font in font_manager.fontManager.ttflist:
        lower = font.name.lower()
        if any(
            keyword in lower
            for keyword in ("gothic", "mincho", "meiryo", "noto sans cjk", "hiragino", "ipa")
        ):
            return font.name

    return None


@lru_cache(maxsize=1)
def supports_hiragana_rendering() -> bool:
    """Check whether a Japanese-capable font is available on this system.
    """
    return _find_cjk_font() is not None


def configure_matplotlib_fonts() -> None:
    """Configure matplotlib to use a Japanese-capable font when available."""
    font_name = _find_cjk_font()
    if font_name is None:
        logger.warning("No Japanese-capable font found; plot labels will use romaji only.")
        return

    plt.rcParams["font.family"] = font_name
    plt.rcParams["axes.unicode_minus"] = False
    logger.debug("Using matplotlib font: %s", font_name)


def format_class_label(romaji: str) -> str:
    """Format a plot label with romaji and hiragana when fonts support it.
    """
    if supports_hiragana_rendering():
        return f"{romaji}  {ROMAJI_TO_HIRAGANA[romaji]}"
    return romaji
