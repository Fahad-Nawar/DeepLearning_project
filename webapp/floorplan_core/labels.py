"""Class ids and colours, the same as floorplan_seg.svg_labels and floorplan_seg.viz."""
CLASSES = ["background", "room", "wall", "door", "window"]
BACKGROUND, ROOM, WALL, DOOR, WINDOW = range(len(CLASSES))

# RGB, as in the report figures
PALETTE = [
    (255, 255, 255),
    (255, 224, 140),
    (40, 40, 40),
    (220, 50, 50),
    (40, 130, 230),
]
