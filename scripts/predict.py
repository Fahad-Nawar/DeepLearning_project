"""Analyse one floor plan (PNG, JPG or PDF): segment it and write the vector layout.

Writes <out>/<name>_layout.json (walls, doors, windows, rooms) and <out>/<name>_overlay.png.

Example:
    python scripts/predict.py --checkpoint runs/pretrained/best.pt --input plan.png --out predictions
    python scripts/predict.py --checkpoint runs/pretrained/best.pt --input plan.pdf --m-per-px 0.02

The model was trained on CubiCasa5K pages downscaled so that walls are a few pixels
thick. ``--long-side`` resizes the upload to a comparable resolution; adjust it if walls
come out broken (increase) or merged (decrease).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from floorplan_seg.inference import predict_mask  # noqa: E402
from floorplan_seg.train import load_model, pick_device  # noqa: E402
from floorplan_seg.vectorize import (apply_scale, draw_vector, estimate_scale_from_doors,  # noqa: E402
                                       rescale_geometry, vectorize)
from floorplan_seg.viz import overlay  # noqa: E402


def read_plan(path: Path, pdf_dpi: int = 150) -> np.ndarray:
    if path.suffix.lower() == ".pdf":
        try:
            import fitz  # PyMuPDF
        except ImportError:
            sys.exit("PDF input needs PyMuPDF: pip install pymupdf")
        page = fitz.open(str(path))[0]
        pix = page.get_pixmap(dpi=pdf_dpi)
        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
        return np.ascontiguousarray(img[:, :, :3])
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"The file {path} could not be read as an image.")   # say so; no partial layout
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="predictions")
    ap.add_argument("--long-side", type=int, default=1200)
    ap.add_argument("--m-per-px", type=float, default=None,
                    help="confirmed scale in metres per pixel of the input image")
    ap.add_argument("--door-width-m", type=float, default=0.9)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    src = Path(a.input)
    image = read_plan(src)
    h, w = image.shape[:2]
    factor = a.long_side / max(h, w)
    work = cv2.resize(image, (round(w * factor), round(h * factor)),
                      interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC)

    device = pick_device(a.device)
    model, _ = load_model(a.checkpoint, device)
    mask = predict_mask(model, work, device=device)
    vec = rescale_geometry(vectorize(mask), 1 / factor)           # back to input-image pixels

    if not vec["walls"] and not vec["rooms"]:
        sys.exit("The plan could not be interpreted: no walls or rooms were found.")

    suggested = estimate_scale_from_doors(vec["doors"], a.door_width_m)
    vec["suggested_m_per_px"] = suggested
    if a.m_per_px:
        vec = apply_scale(vec, a.m_per_px)
    vec["note"] = ("Scale confirmed by user." if a.m_per_px else
                   "No scale given: lengths and areas are in pixels. suggested_m_per_px assumes "
                   f"{a.door_width_m} m doors and must be confirmed by the user.")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{src.stem}_layout.json").write_text(json.dumps(vec, indent=2))
    mask_full = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    side = np.concatenate([overlay(image, mask_full), draw_vector(image, vec)], axis=1)
    cv2.imwrite(str(out / f"{src.stem}_overlay.png"), cv2.cvtColor(side, cv2.COLOR_RGB2BGR))
    print(f"{len(vec['walls'])} walls, {len(vec['doors'])} doors, {len(vec['windows'])} windows, "
          f"{len(vec['rooms'])} rooms -> {out}")
    if not a.m_per_px and suggested:
        print(f"suggested scale: {suggested:.4f} m/px (confirm before planning)")
