import csv
import zipfile

import cv2
import numpy as np

from floorplan_seg.prepare import load_sample, pack_prepared, prepare_dataset, read_index
from floorplan_seg.svg_labels import ROOM, WALL, parse_svg

from test_svg_labels import SVG   # pytest puts tests/ on sys.path


def basement_first(svg):
    """SVG whose hidden second floor is a basement drawn before Floor-1, as in some CubiCasa5K houses."""
    start = svg.index(' <g class="Floor" style="display: none;">')
    end = svg.rindex("</g>\n</svg>")
    hidden, rest = svg[start:end], svg[:start] + svg[end:]
    first = rest.index(' <g class="Floor">')
    return rest[:first] + hidden.replace("Floor-2", "Basement-1") + rest[first:]


def make_raw(root, houses=("high_quality/1", "high_quality/2"), svg=SVG):
    """A tiny CubiCasa5K-like folder: every house has the two-floor SVG and noisy page images."""
    rng = np.random.default_rng(0)
    for house in houses:
        d = root / house
        d.mkdir(parents=True)
        (d / "model.svg").write_text(svg, encoding="utf-8")
        for floor in (1, 2):
            page = rng.integers(0, 256, (200, 200, 3), dtype=np.uint8)   # noise: any loss would show
            cv2.imwrite(str(d / f"F{floor}_scaled.png"), page)
    for split in ("train", "val", "test"):
        (root / f"{split}.txt").write_text("".join(f"/{h}/\n" for h in houses), encoding="utf-8")
    return root


def test_prepare_writes_lossless_webp_images(tmp_path):
    raw = make_raw(tmp_path / "raw")
    out = tmp_path / "processed"
    prepare_dataset(raw, out, scale=1.0, margin=0, workers=1)
    rows = read_index(out)
    assert {r["split"] for r in rows} == {"train", "val", "test"} and len(rows) == 12
    r = next(r for r in rows if r["floor"] == "1")
    assert (out / r["split"] / f"{r['sample']}.webp").exists()
    assert not (out / r["split"] / f"{r['sample']}.png").exists()

    image, mask, rooms = load_sample(out, r["split"], r["sample"])
    page = cv2.imread(str(raw / r["house"] / "F1_scaled.png"), cv2.IMREAD_COLOR)
    x0, y0 = int(r["crop_x0"]), int(r["crop_y0"])
    expected = cv2.cvtColor(page[y0:y0 + image.shape[0], x0:x0 + image.shape[1]], cv2.COLOR_BGR2RGB)
    assert np.array_equal(image, expected)                     # WebP kept every pixel
    assert {ROOM, WALL} <= set(np.unique(mask)) and rooms.max() >= 1


def test_basement_without_floor_number_gives_one_row_per_sample(tmp_path):
    # "Floorplan Basement-1" has no Floor-N number and falls back to 1, the number of Floor-1,
    # so both floors are written to the same files. Only the floor on disk may be indexed once.
    svg = basement_first(SVG)
    assert [f.index for f in parse_svg_text(tmp_path, svg)] == [1, 1]
    raw = make_raw(tmp_path / "raw", houses=("high_quality/1",), svg=svg)
    out = tmp_path / "processed"
    prepare_dataset(raw, out, scale=1.0, margin=0, workers=1)
    rows = read_index(out)
    assert len(rows) == 3 and len({(r["split"], r["sample"]) for r in rows}) == 3
    for r in rows:
        _, mask, _ = load_sample(out, r["split"], r["sample"])
        assert r["room_types"] == "Bedroom" and WALL in np.unique(mask)   # Floor-1, written last


def test_read_index_drops_duplicate_rows_of_older_data(tmp_path):
    raw = make_raw(tmp_path / "raw")
    out = tmp_path / "processed"
    prepare_dataset(raw, out, scale=1.0, margin=0, workers=1)
    with open(out / "index.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    stale = dict(rows[0], n_rooms="99")                 # an earlier row for the same file
    with open(out / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([stale] + rows)
    again = read_index(out)
    assert len(again) == len(rows) == 12
    assert next(r for r in again if r["sample"] == rows[0]["sample"]
                and r["split"] == rows[0]["split"])["n_rooms"] == rows[0]["n_rooms"]


def parse_svg_text(tmp_path, svg):
    p = tmp_path / "check.svg"
    p.write_text(svg, encoding="utf-8")
    return parse_svg(p)


def test_pack_prepared_converts_png_images(tmp_path):
    raw = make_raw(tmp_path / "raw")
    src = tmp_path / "processed"
    prepare_dataset(raw, src, scale=1.0, margin=0, workers=1)
    # Simulate data prepared by the older code, which stored images as PNG.
    for webp in src.glob("*/*.webp"):
        cv2.imwrite(str(webp.with_suffix(".png")), cv2.imread(str(webp), cv2.IMREAD_COLOR))
        webp.unlink()
    (src / "class_freq_train.json").write_text("{}")

    zip_path = pack_prepared(src, tmp_path / "drive" / "prepared.zip", workers=1)
    names = zipfile.ZipFile(zip_path).namelist()
    assert "index.csv" in names and "class_freq_train.json" in names
    assert not [n for n in names if n.endswith(".png") and not n.endswith(("_mask.png", "_rooms.png"))]

    restored = tmp_path / "restored"
    zipfile.ZipFile(zip_path).extractall(restored)
    for r in read_index(src):
        a = load_sample(src, r["split"], r["sample"])
        b = load_sample(restored, r["split"], r["sample"])
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
