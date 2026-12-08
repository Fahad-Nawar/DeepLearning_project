"""Whole-floor prediction with ONNX Runtime (port of floorplan_seg/inference.py).

The image is padded to a multiple of 32 (the network's total stride) and, when it is
larger than ``tile``, cut into overlapping windows whose softmax outputs are averaged.
"""
from __future__ import annotations

import numpy as np
import onnxruntime as ort

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def normalize(image: np.ndarray) -> np.ndarray:
    """RGB uint8 (H, W, 3) -> normalized float32 (3, H, W)."""
    x = (image.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def pad32(image: np.ndarray):
    """Pad with white to a multiple of 32; return the padded image and the original size."""
    h, w = image.shape[:2]
    padded = np.pad(image, ((0, (-h) % 32), (0, (-w) % 32), (0, 0)), constant_values=255)
    return padded, (h, w)


def _starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    s = list(range(0, length - tile, stride))
    s.append(length - tile)
    return s


def _softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=0, keepdims=True))
    return e / e.sum(axis=0, keepdims=True)


class OnnxSegmenter:
    def __init__(self, model_path: str, threads: int | None = None):
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict_probs(self, image: np.ndarray, tile: int = 1280, overlap: int = 128,
                      n_classes: int = 5) -> np.ndarray:
        """RGB uint8 image (H, W, 3) -> class probabilities (n_classes, H, W) as float32."""
        padded, (h, w) = pad32(image)
        H, W = padded.shape[:2]
        tile_h, tile_w = min(tile, H), min(tile, W)
        x = normalize(padded)
        acc = np.zeros((n_classes, H, W), np.float32)
        cnt = np.zeros((1, H, W), np.float32)
        for y0 in _starts(H, tile_h, tile_h - overlap):
            for x0 in _starts(W, tile_w, tile_w - overlap):
                patch = np.ascontiguousarray(x[None, :, y0:y0 + tile_h, x0:x0 + tile_w])
                logits = self.session.run(None, {self.input_name: patch})[0][0]
                acc[:, y0:y0 + tile_h, x0:x0 + tile_w] += _softmax(logits)
                cnt[:, y0:y0 + tile_h, x0:x0 + tile_w] += 1
        return (acc / cnt)[:, :h, :w]

    def predict_mask(self, image: np.ndarray, **kw) -> np.ndarray:
        return self.predict_probs(image, **kw).argmax(0).astype(np.uint8)
