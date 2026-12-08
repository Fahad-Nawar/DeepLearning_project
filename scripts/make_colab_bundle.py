"""Pack the code and the notebook into colab_bundle.zip for Google Drive (MyDrive/FloorPlan_Segmentation_DL/).

    python scripts/make_colab_bundle.py

Data, checkpoints and results are left out: Colab downloads the data itself.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["floorplan_seg/*.py", "scripts/*.py", "tests/*.py",
           "FloorPlan_Segmentation_DL.ipynb", "README.md", "requirements.txt"]

if __name__ == "__main__":
    out = ROOT / "colab_bundle.zip"
    files = sorted({p for pattern in INCLUDE for p in ROOT.glob(pattern) if p.is_file()})
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(ROOT).as_posix())
    print(f"wrote {out} ({len(files)} files, {out.stat().st_size / 1024:.0f} KB)")
