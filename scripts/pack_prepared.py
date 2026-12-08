"""Pack prepared data into one compact zip (images as lossless WebP) for Google Drive.

Put the zip in MyDrive/FloorPlan_Segmentation_DL/ and the Colab notebook restores it instead of
downloading CubiCasa5K (5.5 GB) from Zenodo.

    python scripts/pack_prepared.py --data data/processed --out cubicasa5k_prepared.zip
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from floorplan_seg.prepare import pack_prepared  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="cubicasa5k_prepared.zip")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    out = pack_prepared(a.data, a.out, a.workers)
    print(f"wrote {out} ({out.stat().st_size / 1e9:.2f} GB)")
