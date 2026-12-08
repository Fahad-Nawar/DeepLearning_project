import numpy as np

from floorplan_seg.svg_labels import (
    BACKGROUND, DOOR, ROOM, WALL, WINDOW,
    annotation_bbox, parse_svg, render_label_mask, render_room_instances,
)

# Two floors. Floor 1: one bedroom (10..90 x 10..90) surrounded by a wall ring,
# a door and a window cut into the walls, an outdoor terrace and a round column.
# Floor 2: a single bath room. Floor 2 sits in a hidden "Floor" group, like CubiCasa5K.
SVG = """<?xml version="1.0"?>
<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200">
<g class="Model v1-1">
 <g class="Floor">
  <g class="Floorplan Floor-1">
   <g class="Space Bedroom"><polygon points="10,10 90,10 90,90 10,90"/>
     <g class="Dimension"><polygon points="0,0 5,5 0,5"/></g></g>
   <g class="Space Outdoor Terrace"><polygon points="120,10 190,10 190,60 120,60"/></g>
   <g class="Wall"><polygon points="0,0 100,0 100,10 0,10"/>
     <g class="Door Swing Beside"><polygon points="40,0 60,0 60,10 40,10"/>
       <g class="Threshold"><polygon points="40,0 60,0 60,10 40,10"/></g></g></g>
   <g class="Wall External"><polygon points="0,90 100,90 100,100 0,100"/>
     <g class="Window Regular"><polygon points="20,90 50,90 50,100 20,100"/></g></g>
   <g class="Wall"><polygon points="0,0 10,0 10,100 0,100"/></g>
   <g class="Wall"><polygon points="90,0 100,0 100,100 90,100"/></g>
   <g class="Column Circle"><circle cx="150" cy="150" r="5"/></g>
   <g class="Railing"><polygon points="120,60 190,60 190,62 120,62"/></g>
  </g>
 </g>
 <g class="Floor" style="display: none;">
  <g class="Floorplan Floor-2">
   <g class="Space Bath"><polygon points="20,20 60,20 60,60 20,60"/></g>
  </g>
 </g>
</g>
</svg>
"""


def write_svg(tmp_path):
    p = tmp_path / "model.svg"
    p.write_text(SVG, encoding="utf-8")
    return p


def test_parse_splits_floors_and_element_types(tmp_path):
    floors = parse_svg(write_svg(tmp_path))
    assert [f.index for f in floors] == [1, 2]
    f1, f2 = floors
    assert [r.room_type for r in f1.rooms] == ["Bedroom"]
    assert [r.room_type for r in f1.non_rooms] == ["Outdoor"]
    assert len(f1.walls) == 4
    assert len(f1.doors) == 1
    assert len(f1.windows) == 1
    assert len(f1.columns) == 1
    assert [r.room_type for r in f2.rooms] == ["Bath"]
    assert f2.walls == []


def test_label_mask_classes_at_known_points(tmp_path):
    f1 = parse_svg(write_svg(tmp_path))[0]
    mask = render_label_mask(f1, height=200, width=200)
    assert mask[50, 50] == ROOM
    assert mask[5, 20] == WALL
    assert mask[5, 50] == DOOR          # door drawn over its wall
    assert mask[95, 35] == WINDOW       # window drawn over its wall
    assert mask[150, 150] == WALL       # columns count as wall
    assert mask[30, 150] == BACKGROUND  # outdoor terrace is not a room
    assert mask[195, 195] == BACKGROUND


def test_offset_and_scale_move_the_drawing(tmp_path):
    f1 = parse_svg(write_svg(tmp_path))[0]
    mask = render_label_mask(f1, height=100, width=100, offset=(0, 0), scale=0.5)
    assert mask[25, 25] == ROOM         # (50, 50) scaled by 0.5
    mask2 = render_label_mask(f1, height=200, width=200, offset=(-10, -10), scale=1.0)
    assert mask2[40, 40] == ROOM        # (50, 50) shifted by -10


def test_room_instances_exclude_walls(tmp_path):
    f1 = parse_svg(write_svg(tmp_path))[0]
    inst = render_room_instances(f1, height=200, width=200)
    assert inst.dtype == np.uint16
    assert inst[50, 50] == 1
    assert inst[5, 20] == 0
    assert set(np.unique(inst)) == {0, 1}


def test_bbox_covers_all_elements(tmp_path):
    f1 = parse_svg(write_svg(tmp_path))[0]
    x0, y0, x1, y1 = annotation_bbox(f1)
    assert (x0, y0) == (0, 0)
    assert x1 == 190 and y1 == 155   # terrace reaches x=190, column reaches y=155
