"""Evaluation metrics, including the two performance targets of the project.

* Wall F1 (target >= 0.80). Measured as a boundary-tolerant pixel F1:
  a predicted wall pixel counts as correct if a true wall pixel lies within
  ``tolerance`` pixels, and vice versa for recall. A plain pixel F1 punishes a wall
  drawn one pixel too thick, which does not change the floor plan's structure.
* Room F1 (target >= 0.75). Measured per room: predicted rooms are the
  connected regions of the "room" class (walls, doors and windows separate them); a
  predicted room is a true positive when it overlaps an unmatched true room with
  IoU >= 0.5.

Doors and windows are scored the same way as rooms (per element), with a lower IoU
threshold because they are small.
"""
from __future__ import annotations

import cv2
import numpy as np

from .svg_labels import CLASSES, DOOR, ROOM, WALL, WINDOW


class SegmentationMeter:
    """Accumulates a confusion matrix over many images."""

    def __init__(self, n_classes: int = len(CLASSES)):
        self.n = n_classes
        self.cm = np.zeros((n_classes, n_classes), dtype=np.int64)

    def update(self, pred: np.ndarray, gt: np.ndarray):
        idx = gt.astype(np.int64).ravel() * self.n + pred.astype(np.int64).ravel()
        self.cm += np.bincount(idx, minlength=self.n * self.n).reshape(self.n, self.n)

    def compute(self) -> dict:
        cm = self.cm.astype(np.float64)
        tp = np.diag(cm)
        gt_count, pred_count = cm.sum(1), cm.sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = tp / (gt_count + pred_count - tp)
            precision = tp / pred_count
            recall = tp / gt_count
            f1 = 2 * tp / (gt_count + pred_count)
        return {
            "iou": iou, "precision": precision, "recall": recall, "f1": f1,
            "miou": float(np.nanmean(iou)),
            "pixel_acc": float(tp.sum() / cm.sum()),
        }


def _within(mask: np.ndarray, tolerance: int) -> np.ndarray:
    """Pixels within ``tolerance`` (chessboard distance) of a True pixel of ``mask``."""
    if tolerance <= 0:
        return mask
    k = np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), k) > 0


def boundary_f1(pred: np.ndarray, gt: np.ndarray, tolerance: int = 2) -> dict:
    """Tolerant pixel F1 between two boolean masks; also returns the raw counts."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    n_pred, n_gt = int(pred.sum()), int(gt.sum())
    if n_pred == 0 and n_gt == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp_pred": 0, "n_pred": 0, "tp_gt": 0, "n_gt": 0}
    tp_pred = int((pred & _within(gt, tolerance)).sum())
    tp_gt = int((gt & _within(pred, tolerance)).sum())
    p = tp_pred / n_pred if n_pred else 0.0
    r = tp_gt / n_gt if n_gt else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f1,
            "tp_pred": tp_pred, "n_pred": n_pred, "tp_gt": tp_gt, "n_gt": n_gt}


def components(binary: np.ndarray, min_area: int) -> np.ndarray:
    """Label 4-connected components, dropping those smaller than ``min_area`` pixels."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=4)
    out = np.zeros(binary.shape, np.uint16)
    k = 0
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            k += 1
            out[lab == i] = k
    return out


def room_instances_from_mask(mask: np.ndarray, min_area: int = 100) -> np.ndarray:
    """Predicted rooms: connected regions of the room class."""
    return components(mask == ROOM, min_area)


def instance_f1(pred_inst: np.ndarray, gt_inst: np.ndarray, iou_threshold: float = 0.5,
                min_area: int = 100) -> dict:
    """Greedy one-to-one matching of instances by IoU (highest IoU first)."""
    gt_ids = [i for i in np.unique(gt_inst) if i and (gt_inst == i).sum() >= min_area]
    pred_ids = [i for i in np.unique(pred_inst) if i]
    pairs = []
    if gt_ids and pred_ids:
        # Overlap table via a joint histogram of (pred id, gt id) pairs.
        p = pred_inst.astype(np.int64).ravel()
        g = gt_inst.astype(np.int64).ravel()
        n_p, n_g = int(p.max()) + 1, int(g.max()) + 1
        inter = np.bincount(p * n_g + g, minlength=n_p * n_g).reshape(n_p, n_g)
        area_p, area_g = inter.sum(1), inter.sum(0)
        for pi in pred_ids:
            for gi in gt_ids:
                if inter[pi, gi]:
                    iou = inter[pi, gi] / (area_p[pi] + area_g[gi] - inter[pi, gi])
                    if iou >= iou_threshold:
                        pairs.append((iou, pi, gi))
    pairs.sort(reverse=True)
    used_p, used_g = set(), set()
    for _, pi, gi in pairs:
        if pi not in used_p and gi not in used_g:
            used_p.add(pi)
            used_g.add(gi)
    tp = len(used_p)
    n_pred, n_gt = len(pred_ids), len(gt_ids)
    f1 = 2 * tp / (n_pred + n_gt) if (n_pred + n_gt) else 1.0
    return {"tp": tp, "n_pred": n_pred, "n_gt": n_gt, "f1": f1}


class FloorPlanEvaluator:
    """Collects every metric the report needs over a set of evaluated floors."""

    def __init__(self, wall_tolerance: int = 2, room_min_area: int = 100,
                 opening_min_area: int = 10):
        self.meter = SegmentationMeter()
        self.wall_tol = wall_tolerance
        self.room_min_area = room_min_area
        self.opening_min_area = opening_min_area
        self.wall = dict(tp_pred=0, n_pred=0, tp_gt=0, n_gt=0)
        self.inst = {k: dict(tp=0, n_pred=0, n_gt=0) for k in ("room", "door", "window")}
        self.per_image = []

    def update(self, pred: np.ndarray, gt: np.ndarray, gt_rooms: np.ndarray, name: str = ""):
        self.meter.update(pred, gt)
        w = boundary_f1(pred == WALL, gt == WALL, self.wall_tol)
        for k in self.wall:
            self.wall[k] += w[k]
        rooms = instance_f1(room_instances_from_mask(pred, self.room_min_area), gt_rooms,
                            0.5, self.room_min_area)
        doors = instance_f1(components(pred == DOOR, self.opening_min_area),
                            components(gt == DOOR, self.opening_min_area), 0.3, self.opening_min_area)
        windows = instance_f1(components(pred == WINDOW, self.opening_min_area),
                              components(gt == WINDOW, self.opening_min_area), 0.3, self.opening_min_area)
        for key, r in (("room", rooms), ("door", doors), ("window", windows)):
            for k in ("tp", "n_pred", "n_gt"):
                self.inst[key][k] += r[k]
        self.per_image.append({"sample": name, "wall_f1": w["f1"], "room_f1": rooms["f1"],
                               "door_f1": doors["f1"], "window_f1": windows["f1"]})

    def summary(self) -> dict:
        seg = self.meter.compute()
        w = self.wall
        p = w["tp_pred"] / w["n_pred"] if w["n_pred"] else 0.0
        r = w["tp_gt"] / w["n_gt"] if w["n_gt"] else 0.0
        out = {
            "miou": seg["miou"], "pixel_acc": seg["pixel_acc"],
            "iou": {c: float(v) for c, v in zip(CLASSES, seg["iou"])},
            "pixel_f1": {c: float(v) for c, v in zip(CLASSES, seg["f1"])},
            "wall_precision": p, "wall_recall": r,
            "wall_f1": 2 * p * r / (p + r) if (p + r) else 0.0,
        }
        for key, v in self.inst.items():
            d = v["n_pred"] + v["n_gt"]
            out[f"{key}_f1"] = 2 * v["tp"] / d if d else 1.0
            out[f"{key}_precision"] = v["tp"] / v["n_pred"] if v["n_pred"] else 0.0
            out[f"{key}_recall"] = v["tp"] / v["n_gt"] if v["n_gt"] else 0.0
        out["n_images"] = len(self.per_image)
        return out
