"""Colours and overlays for masks (used by the notebook and the scripts)."""
from __future__ import annotations

import numpy as np

# background, room, wall, door, window
PALETTE = np.array([
    [255, 255, 255],
    [255, 224, 140],
    [40, 40, 40],
    [220, 50, 50],
    [40, 130, 230],
], dtype=np.uint8)


def colorize(mask: np.ndarray) -> np.ndarray:
    """Class mask (H, W) -> RGB image (H, W, 3)."""
    return PALETTE[np.clip(mask, 0, len(PALETTE) - 1)]


def overlay(image: np.ndarray, mask: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Blend the coloured mask over the RGB image; background pixels stay untouched."""
    out = image.astype(np.float32).copy()
    color = colorize(mask).astype(np.float32)
    sel = mask > 0
    out[sel] = (1 - alpha) * out[sel] + alpha * color[sel]
    return out.astype(np.uint8)


def legend_handles():
    import matplotlib.patches as mpatches
    names = ["background", "room", "wall", "door", "window"]
    return [mpatches.Patch(color=PALETTE[i] / 255.0, label=n) for i, n in enumerate(names)]
