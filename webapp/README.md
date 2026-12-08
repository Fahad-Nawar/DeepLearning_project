# FloorPlan Segmentation: web app

A Python web app for the trained U-Net. Upload a floor-plan image and it shows the
segmentation (room, wall, door, window), the vector layout (wall segments, doors, windows and
room polygons), measurements in pixels or metres, and the test metrics of the three trained
networks. The layout can be downloaded as JSON and the current view as a PNG.

* Backend: FastAPI (`app.py`). The model runs on ONNX Runtime, not PyTorch, so it fits
  Vercel's 500 MB limit for Python functions.
* Frontend: one static page (`static/index.html`, `styles.css`, `app.js`), with no build step.
* Model: `model/floorplan_unet.onnx` (49 MB), exported from the `pretrained` checkpoint
  (`best.pt`, epoch 19). It matches PyTorch on 99.999% of pixels.

## Run it on your computer

```powershell
cd webapp
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload
```

Open http://127.0.0.1:8000. The interactive API docs are at http://127.0.0.1:8000/docs.

Tests: `pip install pytest httpx`, then `python -m pytest tests -q`.

## Deploy on Vercel

1. Push the repository to GitHub. `webapp/model/floorplan_unet.onnx` must be included.
2. On vercel.com, choose **Add New → Project** and import the GitHub repository.
3. Set **Root Directory** to `webapp`. This is required: the repository root holds the
   training code, whose `requirements.txt` installs PyTorch and is too large for Vercel.
4. Leave Framework Preset as detected (FastAPI) and click **Deploy**.

Limits to know:

* Vercel accepts requests up to 4.5 MB. The page shrinks images larger than 2048 px or 3.8 MB
  before uploading them, so users don't hit that limit.
* On the Hobby plan a function has 1 vCPU and 2 GB of memory. A plan at 1200 px takes a few
  seconds. The first request after a quiet period also loads the model (cold start).
* `vercel.json` sets a 60 s time limit and keeps `tests/` and `scripts/` out of the bundle.

## Update the model

After training a new checkpoint, export it again from the project folder (this needs PyTorch
plus `pip install onnx onnxscript onnxruntime`):

```powershell
python webapp/scripts/export_onnx.py --checkpoint best.pt
```

The script checks the ONNX model against PyTorch and refuses to write one that disagrees.
Then update the metrics in `model/model_card.json` if they changed.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/analyze` | form fields `file`, `long_side` (256–2048, default 1200), `door_width_m` (default 0.9), `m_per_px` (optional). Returns `mask_png` (base64 PNG, pixel value = class id), `layout` (walls, doors, windows, rooms), `suggested_m_per_px`, `coverage`, `counts`, `timing_s` |
| GET | `/api/model` | model card and test metrics |
| GET | `/api/health` | server and model file check |

Geometry in `layout` is in pixels of the uploaded image. When `m_per_px` is given, metric
lengths (`length_m`, `width_m`) and areas (`area_m2`) are filled in.

## Files

```
app.py                 FastAPI app (entrypoint detected by Vercel)
floorplan_core/        inference + vectorization without PyTorch (ported from floorplan_seg/)
model/                 ONNX model, model card, export record
static/                the interface and three test-set sample plans
scripts/export_onnx.py PyTorch checkpoint -> ONNX
tests/                 API tests
vercel.json            function time limit and bundle exclusions
```
