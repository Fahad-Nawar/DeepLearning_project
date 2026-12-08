"""Read CubiCasa5K ``model.svg`` annotations and turn them into label masks.

Each house folder holds ``F1_scaled.png`` (and ``F2_scaled.png`` ... for houses
with several floors) plus one ``model.svg``. Each floor is a ``<g class="Floorplan
Floor-N">`` group, and its polygon coordinates are pixel coordinates of
``FN_scaled.png``. All floor groups in the dataset carry no transform or an
identity transform, so coordinates are used as they are.

Label classes used by this project:

    0 background  everything outside the annotated rooms, including outdoor areas
    1 room        indoor floor area (every ``Space`` except outdoor-type spaces)
    2 wall        walls and structural columns
    3 door
    4 window
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from lxml import etree

SVG_NS = "{http://www.w3.org/2000/svg}"

CLASSES = ["background", "room", "wall", "door", "window"]
BACKGROUND, ROOM, WALL, DOOR, WINDOW = range(len(CLASSES))

# Space types that are not indoor rooms.
NON_ROOM_SPACES = {"Outdoor", "CarPort", "OpenToBelow"}


@dataclass
class Room:
    room_type: str
    polygon: np.ndarray  # (N, 2) float array of x, y


@dataclass
class FloorAnnotation:
    index: int                      # floor number N, matching FN_scaled.png
    rooms: list = field(default_factory=list)       # indoor rooms (Room)
    non_rooms: list = field(default_factory=list)   # outdoor-type spaces (Room)
    walls: list = field(default_factory=list)       # (N, 2) arrays
    doors: list = field(default_factory=list)
    windows: list = field(default_factory=list)
    columns: list = field(default_factory=list)     # (N, 2) arrays (circles become polygons)
    railings: list = field(default_factory=list)


def _polygon_points(el) -> np.ndarray:
    nums = [float(v) for v in re.split(r"[\s,]+", el.get("points", "").strip()) if v]
    pts = np.asarray(nums, dtype=np.float64).reshape(-1, 2)
    return pts


def _circle_points(el, n: int = 16) -> np.ndarray:
    cx, cy, r = (float(el.get(k)) for k in ("cx", "cy", "r"))
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], axis=1)


def _first_shape(g) -> np.ndarray | None:
    """The element's own outline: its first direct <polygon> (or <circle>) child."""
    poly = g.find(SVG_NS + "polygon")
    if poly is not None:
        pts = _polygon_points(poly)
        return pts if len(pts) >= 3 else None
    circle = g.find(SVG_NS + "circle")
    if circle is not None:
        return _circle_points(circle)
    return None


def _floor_index(cls: str) -> int | None:
    m = re.search(r"Floor-(\d+)", cls)
    return int(m.group(1)) if m else None


def parse_svg(path: str | Path) -> list[FloorAnnotation]:
    """Return one FloorAnnotation per ``Floorplan Floor-N`` group, ordered by N."""
    tree = etree.parse(str(path))
    floors = []
    for fg in tree.iter(SVG_NS + "g"):
        cls = fg.get("class") or ""
        if not cls.startswith("Floorplan"):
            continue
        floor = FloorAnnotation(index=_floor_index(cls) or len(floors) + 1)
        for g in fg.iter(SVG_NS + "g"):
            parts = (g.get("class") or "").split()
            if not parts:
                continue
            kind = parts[0]
            if kind not in ("Space", "Wall", "Door", "Window", "Column", "Railing"):
                continue
            shape = _first_shape(g)
            if shape is None:
                continue
            if kind == "Space":
                room_type = parts[1] if len(parts) > 1 else "Undefined"
                target = floor.non_rooms if room_type in NON_ROOM_SPACES else floor.rooms
                target.append(Room(room_type, shape))
            elif kind == "Wall":
                floor.walls.append(shape)
            elif kind == "Door":
                floor.doors.append(shape)
            elif kind == "Window":
                floor.windows.append(shape)
            elif kind == "Column":
                floor.columns.append(shape)
            else:
                floor.railings.append(shape)
        floors.append(floor)
    floors.sort(key=lambda f: f.index)
    return floors


def _all_shapes(floor: FloorAnnotation):
    for r in floor.rooms + floor.non_rooms:
        yield r.polygon
    yield from floor.walls
    yield from floor.doors
    yield from floor.windows
    yield from floor.columns
    yield from floor.railings


def annotation_bbox(floor: FloorAnnotation) -> tuple[int, int, int, int]:
    """Integer bounding box (x0, y0, x1, y1) of every annotated element."""
    pts = np.concatenate(list(_all_shapes(floor)), axis=0)
    x0, y0 = np.floor(pts.min(axis=0)).astype(int)
    x1, y1 = np.ceil(pts.max(axis=0)).astype(int)
    return int(x0), int(y0), int(x1), int(y1)


def _to_pixels(poly: np.ndarray, offset, scale) -> np.ndarray:
    pts = (poly + np.asarray(offset, dtype=np.float64)) * scale
    return np.round(pts).astype(np.int32).reshape(-1, 1, 2)


def render_label_mask(floor: FloorAnnotation, height: int, width: int,
                      offset=(0.0, 0.0), scale: float = 1.0) -> np.ndarray:
    """Rasterize one floor into a (height, width) uint8 class mask.

    A point (x, y) of the SVG lands at ((x + offset_x) * scale, (y + offset_y) * scale).
    Drawing order: rooms, then walls and columns, then windows, then doors, so that
    doors and windows cut through the wall they sit in.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    layers = [
        ([r.polygon for r in floor.rooms], ROOM),
        (floor.walls + floor.columns, WALL),
        (floor.windows, WINDOW),
        (floor.doors, DOOR),
    ]
    for polys, label in layers:
        for poly in polys:
            cv2.fillPoly(mask, [_to_pixels(poly, offset, scale)], int(label))
    return mask


def render_room_instances(floor: FloorAnnotation, height: int, width: int,
                          offset=(0.0, 0.0), scale: float = 1.0) -> np.ndarray:
    """uint16 mask: 0 = no room, k = k-th indoor room (1-based, order of floor.rooms).

    Pixels covered by walls, columns, doors or windows are set to 0, matching the
    semantic mask, so room instances never overlap the boundary classes.
    """
    inst = np.zeros((height, width), dtype=np.uint16)
    for k, room in enumerate(floor.rooms, start=1):
        cv2.fillPoly(inst, [_to_pixels(room.polygon, offset, scale)], int(k))
    boundary = np.zeros((height, width), dtype=np.uint8)
    for poly in floor.walls + floor.columns + floor.windows + floor.doors:
        cv2.fillPoly(boundary, [_to_pixels(poly, offset, scale)], 1)
    inst[boundary > 0] = 0
    return inst
