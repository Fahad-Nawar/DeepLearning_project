"""Convert a predicted class mask into a vector floor plan (port of floorplan_seg/vectorize.py).

Output (all coordinates in pixels of the mask, lengths also in metres when a scale
is known):

* walls   - straight segments (x1, y1, x2, y2) with a thickness. Walls in floor plans
            are mostly horizontal or vertical, so each wall pixel is given to the
            direction of its longer run and axis-aligned walls are extracted with
            directional morphology; leftover wall pieces (diagonal walls) are fitted
            with a rotated rectangle. Thickness and centre line are medians along the wall.
* doors / windows - rotated rectangles: centre, width along the wall, depth, angle.
* rooms   - polygons with their floor area.

The scale (metres per pixel) comes from the user. ``estimate_scale_from_doors``
only proposes a value for the user to confirm, assuming a typical door width.
"""
from __future__ import annotations

import cv2
import numpy as np

from .labels import DOOR, ROOM, WALL, WINDOW


def components(binary: np.ndarray, min_area: int) -> np.ndarray:
    """Label 4-connected components, dropping those smaller than ``min_area`` pixels
    (from floorplan_seg/metrics.py)."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=4)
    keep = np.zeros(n, np.uint16)
    big = np.nonzero(stats[1:, cv2.CC_STAT_AREA] >= min_area)[0] + 1
    keep[big] = np.arange(1, len(big) + 1)
    return keep[lab]


def room_instances_from_mask(mask: np.ndarray, min_area: int = 100) -> np.ndarray:
    """Predicted rooms: connected regions of the room class."""
    return components(mask == ROOM, min_area)


def _metric(value_px, m_per_px):
    return None if m_per_px is None else float(value_px * m_per_px)


def _run_lengths(m: np.ndarray, horizontal: bool) -> np.ndarray:
    """For every True pixel, the length of the run of True pixels it lies in, along rows
    (horizontal) or columns."""
    a = m if horizontal else m.T
    h, w = a.shape
    p = np.zeros((h, w + 2), np.int8)
    p[:, 1:-1] = a
    d = np.diff(p, axis=1)
    rows, starts = np.nonzero(d == 1)          # row-major order, so the k-th start and the
    _, ends = np.nonzero(d == -1)              # k-th end belong to the same run
    lengths = ends - starts
    within = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    out = np.zeros((h, w), np.int32)
    out[np.repeat(rows, lengths), np.repeat(starts, lengths) + within] = np.repeat(lengths, lengths)
    return out if horizontal else out.T


def _axis_walls(wall: np.ndarray, horizontal: bool, min_len: int, m_per_px):
    k = (1, min_len) if horizontal else (min_len, 1)            # (rows, cols)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k[1], k[0]))
    opened = cv2.morphologyEx(wall.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=4)
    segs = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        length = w if horizontal else h
        across = h if horizontal else w
        if length < min_len or length < across:                 # not elongated in this direction
            continue
        # Width and centre line measured at every position along the wall; the medians ignore
        # where another wall or a stray pixel joins it.
        comp = lab[y:y + h, x:x + w] == i
        axis = 0 if horizontal else 1                           # sum across the wall
        widths = comp.sum(axis=axis)
        pos = np.arange(h)[:, None] if horizontal else np.arange(w)[None, :]
        centres = (comp * pos).sum(axis=axis) / np.maximum(widths, 1)
        along = widths > 0
        thickness = float(np.median(widths[along]))
        c = float(np.median(centres[along])) + (y if horizontal else x)
        if horizontal:
            x1, y1, x2, y2 = float(x), c, float(x + w), c
        else:
            x1, y1, x2, y2 = c, float(y), c, float(y + h)
        segs.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                     "length_px": float(length), "thickness_px": float(thickness),
                     "length_m": _metric(length, m_per_px),
                     "thickness_m": _metric(thickness, m_per_px),
                     "orientation": "horizontal" if horizontal else "vertical"})
    return segs, opened > 0


def _rect(points_mask: np.ndarray):
    ys, xs = np.nonzero(points_mask)
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    (cx, cy), (a, b), angle = cv2.minAreaRect(pts)
    a, b = a + 1, b + 1                     # pixel extents, not centre-to-centre distances
    if a < b:
        a, b, angle = b, a, angle + 90
    return float(cx), float(cy), float(a), float(b), float(angle % 180)


def _walls(mask: np.ndarray, min_len: int, m_per_px):
    wall = mask == WALL
    # Give every wall pixel to the direction of its longer run, so a wall that meets a thick
    # perpendicular wall is not measured together with it.
    h_run, v_run = _run_lengths(wall, True), _run_lengths(wall, False)
    h_segs, h_cov = _axis_walls(wall & (h_run >= v_run), True, min_len, m_per_px)
    v_segs, v_cov = _axis_walls(wall & (v_run > h_run), False, min_len, m_per_px)
    rest = wall & ~h_cov & ~v_cov
    other = []
    rest_inst = components(rest, min_len)
    for i in range(1, int(rest_inst.max()) + 1):
        comp = rest_inst == i
        cx, cy, length, thick, angle = _rect(comp)
        if length < min_len:
            continue
        t = np.deg2rad(angle)
        dx, dy = np.cos(t) * length / 2, np.sin(t) * length / 2
        other.append({"x1": cx - dx, "y1": cy - dy, "x2": cx + dx, "y2": cy + dy,
                      "length_px": length, "thickness_px": thick,
                      "length_m": _metric(length, m_per_px), "thickness_m": _metric(thick, m_per_px),
                      "orientation": "diagonal"})
    return h_segs + v_segs + other


def _openings(mask: np.ndarray, label: int, min_area: int, m_per_px):
    inst = components(mask == label, min_area)
    out = []
    for i in range(1, int(inst.max()) + 1):
        cx, cy, width, depth, angle = _rect(inst == i)
        out.append({"cx": cx, "cy": cy, "width_px": width, "depth_px": depth, "angle_deg": angle,
                    "width_m": _metric(width, m_per_px)})
    return out


def _rooms(mask: np.ndarray, min_area: int, m_per_px):
    inst = room_instances_from_mask(mask, min_area)
    rooms = []
    for i in range(1, int(inst.max()) + 1):
        comp = (inst == i).astype(np.uint8)
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(contours, key=cv2.contourArea)
        poly = cv2.approxPolyDP(c, epsilon=2.0, closed=True).reshape(-1, 2)
        area_px = int(comp.sum())
        rooms.append({"id": i, "polygon": poly.astype(float).tolist(), "area_px": area_px,
                      "area_m2": None if m_per_px is None else float(area_px * m_per_px ** 2)})
    return rooms


def vectorize(mask: np.ndarray, m_per_px: float | None = None, min_wall_len: int = 12,
              room_min_area: int = 100, opening_min_area: int = 10) -> dict:
    return {
        "m_per_px": m_per_px,
        "walls": _walls(mask, min_wall_len, m_per_px),
        "doors": _openings(mask, DOOR, opening_min_area, m_per_px),
        "windows": _openings(mask, WINDOW, opening_min_area, m_per_px),
        "rooms": _rooms(mask, room_min_area, m_per_px),
    }


def estimate_scale_from_doors(doors: list, door_width_m: float = 0.9) -> float | None:
    """Suggest metres-per-pixel from the median detected door width (user must confirm)."""
    widths = [d["width_px"] for d in doors if d["width_px"] > 3]
    if not widths:
        return None
    return door_width_m / float(np.median(widths))


def apply_scale(v: dict, m_per_px: float) -> dict:
    """Fill in metric lengths and areas once the user has confirmed the scale."""
    v = dict(v, m_per_px=m_per_px)
    for w in v["walls"]:
        w["length_m"], w["thickness_m"] = w["length_px"] * m_per_px, w["thickness_px"] * m_per_px
    for d in v["doors"] + v["windows"]:
        d["width_m"] = d["width_px"] * m_per_px
    for r in v["rooms"]:
        r["area_m2"] = r["area_px"] * m_per_px ** 2
    return v


def rescale_geometry(v: dict, factor: float) -> dict:
    """Map pixel geometry by ``factor`` (e.g. back to the uploaded image's resolution)."""
    for w in v["walls"]:
        for k in ("x1", "y1", "x2", "y2", "length_px", "thickness_px"):
            w[k] *= factor
    for d in v["doors"] + v["windows"]:
        for k in ("cx", "cy", "width_px", "depth_px"):
            d[k] *= factor
    for r in v["rooms"]:
        r["polygon"] = [[x * factor, y * factor] for x, y in r["polygon"]]
        r["area_px"] *= factor ** 2
    if v.get("m_per_px"):
        v["m_per_px"] /= factor
    return v


def draw_vector(image: np.ndarray, v: dict) -> np.ndarray:
    """Draw the vector layout over an RGB image (walls black, doors red, windows blue)."""
    out = image.copy()
    rng = np.random.default_rng(0)
    over = out.copy()
    for r in v["rooms"]:
        color = tuple(int(c) for c in rng.integers(150, 255, 3))
        cv2.fillPoly(over, [np.round(np.array(r["polygon"])).astype(np.int32)], color)
    out = cv2.addWeighted(over, 0.45, out, 0.55, 0)
    for w in v["walls"]:
        t = max(1, int(round(w["thickness_px"])))
        cv2.line(out, (int(w["x1"]), int(w["y1"])), (int(w["x2"]), int(w["y2"])), (20, 20, 20), t)
    for d, color in [(x, (220, 40, 40)) for x in v["doors"]] + [(x, (40, 120, 230)) for x in v["windows"]]:
        box = cv2.boxPoints(((d["cx"], d["cy"]), (d["width_px"], d["depth_px"]), d["angle_deg"]))
        cv2.polylines(out, [np.round(box).astype(np.int32)], True, color, 2)
    return out
