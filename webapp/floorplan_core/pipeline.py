"""One floor plan in, segmentation mask + vector layout out (same steps as scripts/predict.py)."""
from __future__ import annotations

import base64
import time

import cv2
import numpy as np

from .inference import OnnxSegmenter
from .labels import CLASSES
from .vectorize import apply_scale, estimate_scale_from_doors, rescale_geometry, vectorize


class PlanNotUnderstood(ValueError):
    """The model found no walls and no rooms: the upload is probably not a floor plan."""


def decode_image(data: bytes) -> np.ndarray:
    """Encoded PNG/JPEG/WebP bytes -> RGB uint8 (H, W, 3). Raises ValueError if unreadable."""
    buf = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("The file could not be read as an image. Use a PNG, JPG or WebP floor plan.")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:                       # transparent background -> white
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        img = (img[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    if img.dtype != np.uint8:
        img = cv2.convertScaleAbs(img, alpha=255.0 / max(1, int(img.max())))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _png_b64(mask: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", mask, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _round(v):
    """Keep 6 significant digits: smaller JSON, no loss for pixels or metres-per-pixel."""
    if isinstance(v, float):
        return float(f"{v:.6g}")
    if isinstance(v, list):
        return [_round(x) for x in v]
    if isinstance(v, dict):
        return {k: _round(x) for k, x in v.items()}
    return v


def analyze(segmenter: OnnxSegmenter, image: np.ndarray, long_side: int = 1200,
            door_width_m: float = 0.9, m_per_px: float | None = None) -> dict:
    """Segment one plan and vectorize it.

    Geometry is returned in pixels of ``image``. The mask is returned at the working
    resolution (``work_size``) as a base64 PNG whose pixel values are class ids.
    """
    t0 = time.perf_counter()
    h, w = image.shape[:2]
    factor = long_side / max(h, w)
    work = cv2.resize(image, (max(1, round(w * factor)), max(1, round(h * factor))),
                      interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC)
    t1 = time.perf_counter()
    mask = segmenter.predict_mask(work)
    t2 = time.perf_counter()
    vec = rescale_geometry(vectorize(mask), 1 / factor)       # back to uploaded-image pixels
    if not vec["walls"] and not vec["rooms"]:
        raise PlanNotUnderstood("The plan could not be interpreted: no walls or rooms were found. "
                                "Check that the image is a floor plan, or change the working resolution.")
    suggested = estimate_scale_from_doors(vec["doors"], door_width_m)
    if m_per_px:
        vec = apply_scale(vec, m_per_px)
    t3 = time.perf_counter()

    counts = np.bincount(mask.ravel(), minlength=len(CLASSES))
    coverage = {c: float(n) / mask.size for c, n in zip(CLASSES, counts)}
    return _round({
        "image_size": [w, h],
        "work_size": [mask.shape[1], mask.shape[0]],
        "mask_png": _png_b64(mask),
        "layout": vec,
        "suggested_m_per_px": suggested,
        "door_width_m": door_width_m,
        "coverage": coverage,
        "counts": {"walls": len(vec["walls"]), "doors": len(vec["doors"]),
                   "windows": len(vec["windows"]), "rooms": len(vec["rooms"])},
        "timing_s": {"resize": t1 - t0, "model": t2 - t1, "vectorize": t3 - t2, "total": t3 - t0},
    })
