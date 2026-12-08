import numpy as np
import pytest

from floorplan_seg.svg_labels import DOOR, ROOM, WALL, WINDOW
from floorplan_seg.vectorize import estimate_scale_from_doors, vectorize


def make_plan():
    """Two 100x100 rooms side by side, 6 px walls, one door between them, one window."""
    m = np.zeros((120, 220), np.uint8)
    m[10:110, 10:210] = WALL
    m[16:104, 16:107] = ROOM
    m[16:104, 113:204] = ROOM
    m[50:70, 107:113] = DOOR       # 20 px door in the middle wall
    m[10:16, 40:80] = WINDOW       # 40 px window in the top wall
    return m


def test_rooms_become_polygons_with_area():
    v = vectorize(make_plan(), m_per_px=0.05)
    assert len(v["rooms"]) == 2
    areas = sorted(r["area_m2"] for r in v["rooms"])
    assert areas[0] == pytest.approx(88 * 91 * 0.05 ** 2, rel=0.05)
    assert all(len(r["polygon"]) >= 4 for r in v["rooms"])


def test_walls_become_axis_aligned_segments_with_thickness():
    v = vectorize(make_plan(), m_per_px=0.05)
    walls = v["walls"]
    assert len(walls) >= 4
    for w in walls:
        assert w["x1"] == pytest.approx(w["x2"], abs=1) or w["y1"] == pytest.approx(w["y2"], abs=1)
    total = sum(w["length_m"] for w in walls)
    assert total > 0.8 * (2 * 200 + 3 * 100) * 0.05     # outer ring + middle wall
    thick = np.median([w["thickness_m"] for w in walls])
    assert thick == pytest.approx(6 * 0.05, abs=0.1)


def test_wall_meeting_a_thick_wall_keeps_its_own_thickness_and_position():
    # A 6 px wall with a 16 px wall joined below it (a T). The thick wall must not be
    # measured as part of the thin one.
    m = np.full((200, 240), ROOM, np.uint8)
    m[50:56, 20:220] = WALL          # horizontal, 6 px thick, centre row 52.5
    m[56:160, 100:116] = WALL        # vertical, 16 px thick
    walls = vectorize(m)["walls"]
    horiz = [w for w in walls if w["orientation"] == "horizontal"]
    vert = [w for w in walls if w["orientation"] == "vertical"]
    assert len(horiz) == 1 and len(vert) == 1
    assert horiz[0]["thickness_px"] == pytest.approx(6, abs=0.5)
    assert horiz[0]["y1"] == pytest.approx(52.5, abs=1)
    assert horiz[0]["length_px"] == pytest.approx(200, abs=2)
    assert vert[0]["thickness_px"] == pytest.approx(16, abs=0.5)
    assert vert[0]["x1"] == pytest.approx(107.5, abs=1)


def test_openings_and_scale_estimate():
    v = vectorize(make_plan(), m_per_px=None)
    assert len(v["doors"]) == 1 and len(v["windows"]) == 1
    assert v["doors"][0]["width_px"] == pytest.approx(20, abs=2)
    s = estimate_scale_from_doors(v["doors"], door_width_m=0.9)
    assert s == pytest.approx(0.9 / 20, rel=0.1)
    assert v["rooms"][0]["area_m2"] is None          # no scale -> no metric area
