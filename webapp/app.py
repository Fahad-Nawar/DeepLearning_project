"""FloorPlan Segmentation web app: FastAPI backend + a static single-page interface.

Run locally:   uvicorn app:app --reload        (then open http://127.0.0.1:8000)
On Vercel:     the FastAPI ``app`` below is detected automatically (Root Directory = webapp).
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from floorplan_core.inference import OnnxSegmenter
from floorplan_core.pipeline import PlanNotUnderstood, analyze, decode_image

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "floorplan_unet.onnx"
STATIC = ROOT / "static"

# Vercel rejects request bodies over 4.5 MB, so the page shrinks large images before upload.
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_IMAGE_SIDE = 4096

app = FastAPI(title="FloorPlan Segmentation", version="1.0.0",
              description="U-Net floor-plan segmentation and vectorization (ARTI 402 project).")

_segmenter: OnnxSegmenter | None = None
_lock = threading.Lock()


def get_segmenter() -> OnnxSegmenter:
    """Load the ONNX model once per server process (on the first request)."""
    global _segmenter
    if _segmenter is None:
        with _lock:
            if _segmenter is None:
                if not MODEL_PATH.exists():
                    raise HTTPException(503, "The model file model/floorplan_unet.onnx is missing. "
                                             "Run scripts/export_onnx.py first.")
                _segmenter = OnnxSegmenter(str(MODEL_PATH))
    return _segmenter


def _read_json(name: str) -> dict:
    p = ROOT / "model" / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "model_file": MODEL_PATH.exists(), "model_loaded": _segmenter is not None}


@app.get("/api/model")
def model_info():
    """Model card: architecture, classes, test metrics of the three trained configurations."""
    card = _read_json("model_card.json")
    card["export"] = _read_json("model_source.json")
    return card


@app.post("/api/analyze")
def analyze_plan(
    file: UploadFile = File(..., description="Floor plan image (PNG, JPG or WebP)"),
    long_side: int = Form(1200, ge=256, le=2048, description="Working resolution: long side in pixels"),
    door_width_m: float = Form(0.9, gt=0.3, le=2.0, description="Assumed door width for the scale suggestion"),
    m_per_px: float | None = Form(None, gt=0, le=1.0, description="Confirmed scale, metres per image pixel"),
):
    """Segment a floor plan and return the class mask plus its vector layout."""
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The image is larger than 8 MB. Use a smaller or compressed image.")
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    try:
        image = decode_image(data)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if max(image.shape[:2]) > MAX_IMAGE_SIDE:
        raise HTTPException(413, f"The image is larger than {MAX_IMAGE_SIDE} px on its long side.")
    if min(image.shape[:2]) < 32:
        raise HTTPException(400, "The image is too small to be a floor plan.")
    try:
        result = analyze(get_segmenter(), image, long_side=long_side,
                         door_width_m=door_width_m, m_per_px=m_per_px)
    except PlanNotUnderstood as e:
        raise HTTPException(422, str(e))
    result["filename"] = file.filename
    return JSONResponse(result)


app.mount("/static", StaticFiles(directory=STATIC), name="static")
