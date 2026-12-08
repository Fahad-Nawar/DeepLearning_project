"""Prepare CubiCasa5K for training.

Usage:
    python scripts/prepare_data.py --root <path to cubicasa5k folder with train.txt> --out data/processed
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from floorplan_seg.prepare import prepare_dataset  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="folder that contains train.txt, val.txt, test.txt")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--scale", type=float, default=0.5, help="downscale factor applied to FN_scaled.png")
    ap.add_argument("--margin", type=int, default=32, help="pixels kept around the annotated area")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N houses per split (quick test)")
    a = ap.parse_args()
    t = time.time()
    index = prepare_dataset(a.root, a.out, a.scale, a.margin, a.workers, a.limit)
    print(f"done in {time.time() - t:.0f} s -> {index}")
