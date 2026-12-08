import numpy as np
import pytest

from floorplan_seg.metrics import (
    SegmentationMeter, boundary_f1, instance_f1, room_instances_from_mask,
)
from floorplan_seg.svg_labels import DOOR, ROOM, WALL


def test_meter_iou_and_f1():
    gt = np.array([[0, 0, 1, 1], [2, 2, 1, 1]])
    pred = np.array([[0, 1, 1, 1], [2, 2, 1, 1]])
    m = SegmentationMeter(n_classes=3)
    m.update(pred, gt)
    r = m.compute()
    assert r["iou"][0] == pytest.approx(0.5)     # 1 correct of {2 gt, 1 pred} -> 1/2
    assert r["iou"][1] == pytest.approx(4 / 5)
    assert r["iou"][2] == pytest.approx(1.0)
    assert r["pixel_acc"] == pytest.approx(7 / 8)
    assert r["f1"][1] == pytest.approx(2 * 4 / (5 + 4))


def test_boundary_f1_tolerance():
    gt = np.zeros((40, 40), bool)
    gt[:, 10:12] = True
    pred = np.zeros((40, 40), bool)
    pred[:, 12:14] = True          # shifted by 2 pixels
    assert boundary_f1(pred, gt, tolerance=0)["f1"] == pytest.approx(0.0)
    assert boundary_f1(pred, gt, tolerance=2)["f1"] == pytest.approx(1.0)


def test_boundary_f1_empty_cases():
    empty = np.zeros((10, 10), bool)
    assert boundary_f1(empty, empty, 2)["f1"] == pytest.approx(1.0)
    some = empty.copy()
    some[5, 5] = True
    assert boundary_f1(some, empty, 2)["f1"] == pytest.approx(0.0)


def test_room_f1_counts_matched_rooms():
    gt_inst = np.zeros((20, 41), np.uint16)
    gt_inst[:, :20] = 1
    gt_inst[:, 21:] = 2
    pred_mask = np.zeros((20, 41), np.uint8)
    pred_mask[:, :20] = ROOM       # left room found, right room missed
    pred_mask[:, 20] = WALL
    pred_inst = room_instances_from_mask(pred_mask, min_area=1)
    r = instance_f1(pred_inst, gt_inst, iou_threshold=0.5, min_area=1)
    assert (r["tp"], r["n_pred"], r["n_gt"]) == (1, 1, 2)
    assert r["f1"] == pytest.approx(2 / 3)


def test_rooms_separated_by_door_are_two_instances():
    mask = np.full((10, 21), ROOM, np.uint8)
    mask[:, 10] = DOOR
    inst = room_instances_from_mask(mask, min_area=1)
    assert inst.max() == 2


def test_small_components_ignored():
    mask = np.zeros((30, 30), np.uint8)
    mask[0:2, 0:2] = ROOM          # 4 px speck
    mask[10:30, 10:30] = ROOM
    inst = room_instances_from_mask(mask, min_area=10)
    assert inst.max() == 1
