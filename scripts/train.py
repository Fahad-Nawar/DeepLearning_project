"""Train one model configuration.

Examples:
    python scripts/train.py --data data/processed --model pretrained --epochs 30 --out runs/pretrained
    python scripts/train.py --data data/processed --model scratch    --epochs 30 --out runs/scratch
    python scripts/train.py --data data/processed --model attention  --epochs 30 --out runs/attention
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from floorplan_seg.train import train  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="pretrained", choices=["scratch", "pretrained", "attention"])
    ap.add_argument("--encoder", default="resnet34", choices=["resnet18", "resnet34", "resnet50"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--encoder-lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit-train", type=int, default=None, help="use only N training floors")
    ap.add_argument("--limit-val", type=int, default=120, help="validation floors checked each epoch")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    train(a.data, a.out, a.model, a.encoder, a.epochs, a.batch_size, a.crop, a.lr, a.encoder_lr,
          workers=a.workers, device=a.device, limit_train=a.limit_train, limit_val=a.limit_val,
          seed=a.seed, amp=not a.no_amp)
