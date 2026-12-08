"""Evaluate a trained checkpoint on the test split and save metrics and example figures.

Example:
    python scripts/evaluate.py --data data/processed --checkpoint runs/pretrained/best.pt --out results/pretrained
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from floorplan_seg.prepare import load_sample  # noqa: E402
from floorplan_seg.train import evaluate, load_model, pick_device  # noqa: E402
from floorplan_seg.vectorize import draw_vector, vectorize  # noqa: E402
from floorplan_seg.viz import colorize  # noqa: E402


def example_figure(processed_dir, split, samples, preds, path, height=360):
    rows = []
    for s in samples:
        image, gt, _ = load_sample(processed_dir, split, s)
        pred = preds[s]
        vec = draw_vector(np.full_like(image, 255), vectorize(pred))
        tiles = [image, colorize(gt), colorize(pred), vec]
        scale = height / image.shape[0]
        tiles = [cv2.resize(t, (max(1, int(t.shape[1] * scale)), height), interpolation=cv2.INTER_NEAREST)
                 for t in tiles]
        rows.append(np.concatenate([np.pad(t, ((0, 0), (0, 8), (0, 0)), constant_values=255) for t in tiles], 1))
    width = max(r.shape[1] for r in rows)
    grid = np.concatenate([np.pad(r, ((0, 8), (0, width - r.shape[1]), (0, 0)), constant_values=255)
                           for r in rows], 0)
    cv2.imwrite(str(path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--examples", type=int, default=6)
    a = ap.parse_args()

    device = pick_device(a.device)
    model, ckpt = load_model(a.checkpoint, device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary, ev, preds = evaluate(model, a.data, a.split, device, limit=a.limit,
                                  amp=device.startswith("cuda"), keep_predictions=True)
    summary["checkpoint"] = str(a.checkpoint)
    summary["model"] = ckpt["config"]["model"]
    summary["split"] = a.split
    summary["targets_met"] = {"wall F1 >= 0.80": summary["wall_f1"] >= 0.80,
                              "room F1 >= 0.75": summary["room_f1"] >= 0.75}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    with open(out / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ev.per_image[0]))
        w.writeheader()
        w.writerows(ev.per_image)

    ranked = sorted(ev.per_image, key=lambda r: r["wall_f1"] + r["room_f1"])
    n = a.examples
    picks = [ranked[len(ranked) // 2 + i]["sample"] for i in range(-(n // 2), n - n // 2)]  # typical cases
    example_figure(a.data, a.split, picks, preds, out / "examples_typical.png")
    example_figure(a.data, a.split, [r["sample"] for r in ranked[:3]], preds, out / "examples_worst.png")
    print(json.dumps({k: summary[k] for k in ("miou", "wall_f1", "room_f1", "door_f1", "window_f1")}, indent=2))
    print("targets met:", summary["targets_met"])
