"""Inference and vectorization for the web app, without PyTorch.

The logic is ported from the training package ``floorplan_seg`` (inference.py,
vectorize.py, metrics.py, viz.py); only the model runner changed, from PyTorch to
ONNX Runtime. Keep the two in step when the training code changes.
"""
