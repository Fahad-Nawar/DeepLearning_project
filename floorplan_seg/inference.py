"""Whole-floor prediction with overlapping tiles (constant memory for any plan size)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .data import normalize


def _starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    s = list(range(0, length - tile, stride))
    s.append(length - tile)
    return s


@torch.no_grad()
def predict_probs(model, image: np.ndarray, device="cpu", tile: int = 1024,
                  overlap: int = 128, n_classes: int = 5, amp: bool = False) -> np.ndarray:
    """RGB uint8 image (H, W, 3) -> class probabilities (n_classes, H, W) as float32.

    The image is padded to a multiple of 32 (the network's total stride) and cut into
    ``tile`` x ``tile`` windows; overlapping predictions are averaged.
    """
    model.eval()
    h, w = image.shape[:2]
    ph, pw = (-h) % 32, (-w) % 32
    padded = np.pad(image, ((0, ph), (0, pw), (0, 0)), constant_values=255)
    H, W = padded.shape[:2]
    tile_h, tile_w = min(tile, H), min(tile, W)
    x = normalize(padded).unsqueeze(0).to(device)
    acc = torch.zeros((n_classes, H, W), device=device)
    cnt = torch.zeros((1, H, W), device=device)
    for y0 in _starts(H, tile_h, tile_h - overlap):
        for x0 in _starts(W, tile_w, tile_w - overlap):
            patch = x[:, :, y0:y0 + tile_h, x0:x0 + tile_w]
            with torch.autocast(device_type="cuda", enabled=amp and str(device).startswith("cuda")):
                logits = model(patch)
            acc[:, y0:y0 + tile_h, x0:x0 + tile_w] += F.softmax(logits.float(), dim=1)[0]
            cnt[:, y0:y0 + tile_h, x0:x0 + tile_w] += 1
    probs = (acc / cnt)[:, :h, :w]
    return probs.cpu().numpy()


def predict_mask(model, image, **kw) -> np.ndarray:
    return predict_probs(model, image, **kw).argmax(0).astype(np.uint8)
