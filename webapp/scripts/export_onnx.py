"""Export the trained PyTorch checkpoint to ONNX for the web app (run on your computer, not on Vercel).

The web app runs the model with ONNX Runtime, so the server does not need PyTorch
(PyTorch alone is larger than Vercel's 500 MB limit for a Python function).

Large weight tensors are stored as float16 to halve the file (about 49 MB instead of
98 MB, under GitHub's 50 MB warning). Each one is followed by a Cast back to float32,
which ONNX Runtime folds away when it loads the model, so inference still runs in
float32. The script checks the exported model against PyTorch before writing it.

Usage (from the project folder, with PyTorch installed):

    python webapp/scripts/export_onnx.py --checkpoint best.pt
    python webapp/scripts/export_onnx.py --random      # placeholder weights, for testing only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
WEBAPP = HERE.parents[1]
PROJECT = HERE.parents[2]
sys.path.insert(0, str(PROJECT))      # the training package floorplan_seg
sys.path.insert(0, str(WEBAPP))       # the web app's own inference code
for stream in (sys.stdout, sys.stderr):  # the exporter prints emoji; Windows consoles default to cp1252
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

import onnx  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from floorplan_seg import models  # noqa: E402


def _decoder_forward(self, x, skip=None):
    """Same maths as models.DecoderBlock.forward, without the Python branch on tensor shapes.

    Inputs are padded to a multiple of 32, so the upsampled tensor always has the skip
    tensor's size; resizing to that size equals scale_factor=2 for bilinear interpolation.
    """
    if skip is None:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.conv(x)
    x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
    if self.gate is not None:
        skip = self.gate(x, skip)
    return self.conv(torch.cat([x, skip], dim=1))


def build(checkpoint: str | None):
    if checkpoint:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        model = models.ResNetUNet(encoder=cfg.get("encoder", "resnet34"), pretrained=False,
                                  attention=cfg["model"] == "attention")
        model.load_state_dict(ckpt["model"])
        info = {"source": Path(checkpoint).name, "configuration": cfg["model"],
                "encoder": cfg.get("encoder", "resnet34"), "epoch": ckpt.get("epoch"),
                "placeholder": False}
    else:
        torch.manual_seed(0)
        model = models.ResNetUNet(pretrained=False, attention=False)
        info = {"source": "random weights", "configuration": "pretrained", "encoder": "resnet34",
                "epoch": None, "placeholder": True}
    return model.eval(), info


def export(model, path: Path):
    models.DecoderBlock.forward = _decoder_forward
    x = torch.rand(1, 3, 256, 320)
    try:
        h, w = torch.export.Dim("h", min=1, max=128), torch.export.Dim("w", min=1, max=128)
        torch.onnx.export(model, (x,), str(path), dynamo=True, input_names=["image"],
                          output_names=["logits"], opset_version=18,
                          dynamic_shapes={"x": {2: 32 * h, 3: 32 * w}}, external_data=False)
    except Exception as e:  # older exporters: fall back to the TorchScript-based one
        print(f"dynamo export failed ({type(e).__name__}: {e}); using the TorchScript exporter")
        torch.onnx.export(model, (x,), str(path), dynamo=False, input_names=["image"],
                          output_names=["logits"], opset_version=17,
                          dynamic_axes={"image": {2: "h", 3: "w"}, "logits": {2: "h", 3: "w"}})


def store_weights_fp16(path: Path, min_size: int = 4096):
    """Store big float32 initializers as float16 + Cast; small ones (BatchNorm etc.) stay float32."""
    m = onnx.load(str(path), load_external_data=True)
    g = m.graph
    keep, casts = [], []
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= min_size:
            half = numpy_helper.from_array(arr.astype(np.float16), init.name + "__fp16")
            keep.append(half)
            casts.append(helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT,
                                          name=init.name + "__cast"))
        else:
            keep.append(init)
    del g.initializer[:]
    g.initializer.extend(keep)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    onnx.checker.check_model(m)
    onnx.save(m, str(path))
    return len(casts)


def verify(model, path: Path, image: np.ndarray):
    from floorplan_core.inference import OnnxSegmenter, normalize, pad32
    import onnxruntime as ort

    seg = OnnxSegmenter(str(path))
    padded, (h, w) = pad32(image)
    x = normalize(padded)[None]
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    t = time.perf_counter()
    out = seg.session.run(None, {seg.input_name: x})[0]
    dt = time.perf_counter() - t
    agree = float((ref.argmax(1) == out.argmax(1)).mean())
    diff = float(np.abs(ref - out).max())
    print(f"onnxruntime {ort.__version__}: {x.shape[2]}x{x.shape[3]} in {dt:.2f}s, "
          f"argmax agreement with PyTorch {agree:.5f}, max |logit diff| {diff:.4f}")
    return agree


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", help="best.pt written by training")
    src.add_argument("--random", action="store_true", help="placeholder weights (testing only)")
    ap.add_argument("--out", default=str(WEBAPP / "model" / "floorplan_unet.onnx"))
    ap.add_argument("--sample", default=str(WEBAPP / "static" / "samples" / "plan-1.webp"))
    a = ap.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model, info = build(a.checkpoint)
    export(model, out)
    n = store_weights_fp16(out)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {n} weight tensors stored as float16)")

    import cv2
    img = cv2.imread(a.sample, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else \
        np.full((640, 480, 3), 255, np.uint8)
    agree = verify(model, out, img)
    if agree < 0.995:
        sys.exit("The ONNX model disagrees with PyTorch on more than 0.5% of pixels; not using it.")
    info["onnx_vs_pytorch_pixel_agreement"] = round(agree, 5)
    (out.parent / "model_source.json").write_text(json.dumps(info, indent=2))
    print("model_source.json:", info)
