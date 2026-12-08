"""Turn the raw CubiCasa5K folders into cropped, rescaled training samples.

For every floor image ``FN_scaled.png`` of every house listed in train/val/test.txt:

1. crop the page to the annotated area plus a margin (pages often show neighbouring,
   unannotated apartments, which would otherwise be learned as "background");
2. downscale by ``scale`` so walls stay a few pixels thick but images get smaller;
3. write ``<id>_F<N>.webp`` (image, lossless WebP: a third of the PNG size, same pixels),
   ``<id>_F<N>_mask.png`` (class labels 0..4) and ``<id>_F<N>_rooms.png`` (16-bit room
   instance ids) into ``<out>/<split>/``.

The split is by house, as in the official lists, so floors of one house never end
up in different splits.
"""
from __future__ import annotations

import csv
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .svg_labels import annotation_bbox, parse_svg, render_label_mask, render_room_instances

SPLITS = ("train", "val", "test")
INDEX_FIELDS = ["split", "sample", "house", "floor", "category", "width", "height",
                "crop_x0", "crop_y0", "scale", "n_rooms", "n_walls", "n_doors", "n_windows",
                "room_types"]
WEBP_LOSSLESS = [cv2.IMWRITE_WEBP_QUALITY, 101]   # quality above 100 selects lossless WebP


def read_split(root: Path, split: str) -> list[str]:
    """House folders (relative, e.g. 'high_quality_architectural/6044') of one split."""
    lines = (root / f"{split}.txt").read_text(encoding="utf-8").splitlines()
    return [ln.strip().strip("/") for ln in lines if ln.strip()]


def process_house(root: Path, house: str, split: str, out_dir: Path,
                  scale: float = 0.5, margin: int = 32) -> list[dict]:
    """Write every floor of one house; return one index row per written floor."""
    folder = root / house
    rows = []
    try:
        floors = parse_svg(folder / "model.svg")
    except Exception as exc:  # a broken SVG should not stop the whole run
        print(f"skip {house}: cannot parse SVG ({exc})")
        return rows
    for floor in floors:
        img_path = folder / f"F{floor.index}_scaled.png"
        if not img_path.exists() or not (floor.rooms or floor.walls):
            continue
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        h, w = image.shape[:2]
        bx0, by0, bx1, by1 = annotation_bbox(floor)
        x0, y0 = max(0, bx0 - margin), max(0, by0 - margin)
        x1, y1 = min(w, bx1 + margin), min(h, by1 + margin)
        if x1 - x0 < 16 or y1 - y0 < 16:
            continue
        crop = image[y0:y1, x0:x1]
        out_w = max(1, int(round((x1 - x0) * scale)))
        out_h = max(1, int(round((y1 - y0) * scale)))
        crop = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
        offset = (-x0, -y0)
        mask = render_label_mask(floor, out_h, out_w, offset=offset, scale=scale)
        rooms = render_room_instances(floor, out_h, out_w, offset=offset, scale=scale)

        sample = f"{house.replace('/', '_')}_F{floor.index}"
        split_dir = out_dir / split
        cv2.imwrite(str(split_dir / f"{sample}.webp"), crop, WEBP_LOSSLESS)
        cv2.imwrite(str(split_dir / f"{sample}_mask.png"), mask)
        cv2.imwrite(str(split_dir / f"{sample}_rooms.png"), rooms)
        rows.append({
            "split": split, "sample": sample, "house": house, "floor": floor.index,
            "category": house.split("/")[0], "width": out_w, "height": out_h,
            "crop_x0": x0, "crop_y0": y0, "scale": scale,
            "n_rooms": len(floor.rooms), "n_walls": len(floor.walls),
            "n_doors": len(floor.doors), "n_windows": len(floor.windows),
            "room_types": ";".join(r.room_type for r in floor.rooms),
        })
    # A "Floorplan Basement-1" group has no Floor-N number, falls back to 1 and is written to the
    # same files as Floor-1 (50 floors in CubiCasa5K). Keep one row: the floor written last.
    return list({r["sample"]: r for r in rows}.values())


def _job(args):
    return process_house(*args)


def prepare_dataset(root: str | Path, out_dir: str | Path, scale: float = 0.5,
                    margin: int = 32, workers: int | None = None,
                    limit: int | None = None) -> Path:
    """Process all splits; write ``<out_dir>/index.csv``. ``limit`` caps houses per split."""
    root, out_dir = Path(root), Path(out_dir)
    jobs = []
    for split in SPLITS:
        (out_dir / split).mkdir(parents=True, exist_ok=True)
        houses = read_split(root, split)
        if limit:
            houses = houses[:limit]
        jobs += [(root, h, split, out_dir, scale, margin) for h in houses]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, house_rows in enumerate(pool.map(_job, jobs, chunksize=8), start=1):
            rows += house_rows
            if i % 500 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} houses processed, {len(rows)} floors written")
    index = out_dir / "index.csv"
    with open(index, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return index


def read_index(processed_dir: str | Path) -> list[dict]:
    """One row per (split, sample). Indexes written before the basement fix in ``process_house``
    list some floors twice; the later row describes the files on disk."""
    with open(Path(processed_dir) / "index.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return list({(r["split"], r["sample"]): r for r in rows}.values())


def load_sample(processed_dir: str | Path, split: str, sample: str):
    """Return (RGB image uint8 HxWx3, class mask uint8 HxW, room instances uint16 HxW)."""
    d = Path(processed_dir) / split
    path = d / f"{sample}.webp"
    if not path.exists():
        path = d / f"{sample}.png"          # data prepared before images were stored as WebP
    image = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    mask = cv2.imread(str(d / f"{sample}_mask.png"), cv2.IMREAD_UNCHANGED)
    rooms = cv2.imread(str(d / f"{sample}_rooms.png"), cv2.IMREAD_UNCHANGED)
    return image, mask, rooms.astype(np.uint16)


def _webp_bytes(png_path: str) -> bytes:
    image = cv2.imread(png_path, cv2.IMREAD_COLOR)
    ok, buf = cv2.imencode(".webp", image, WEBP_LOSSLESS)
    if not ok:
        raise RuntimeError(f"cannot encode {png_path} as WebP")
    return buf.tobytes()


def pack_prepared(processed_dir: str | Path, zip_path: str | Path, workers: int | None = None) -> Path:
    """Write the prepared data to one zip for Google Drive, with every image as lossless WebP.

    Images already stored as PNG are converted on the way, so the zip is about a third of
    the size of PNG data; masks, the index and cached class frequencies are copied as they
    are. The files are stored uncompressed (WebP and PNG are compressed already).
    """
    src, zip_path = Path(processed_dir), Path(zip_path)
    rows = read_index(src)
    pngs = []
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_path.with_name(zip_path.name + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for f in sorted(src.glob("*.csv")) + sorted(src.glob("*.json")):
            z.write(f, f.name)
        for r in rows:
            d = src / r["split"]
            for suffix in ("_mask.png", "_rooms.png"):
                z.write(d / f"{r['sample']}{suffix}", f"{r['split']}/{r['sample']}{suffix}")
            webp = d / f"{r['sample']}.webp"
            if webp.exists():
                z.write(webp, f"{r['split']}/{webp.name}")
            else:
                pngs.append((str(d / f"{r['sample']}.png"), f"{r['split']}/{r['sample']}.webp"))
        workers = workers or max(1, (os.cpu_count() or 2) - 1)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, data in enumerate(pool.map(_webp_bytes, [p for p, _ in pngs], chunksize=16), start=1):
                z.writestr(pngs[i - 1][1], data)
                if i % 1000 == 0 or i == len(pngs):
                    print(f"  {i}/{len(pngs)} images converted to WebP")
    tmp.replace(zip_path)
    return zip_path
