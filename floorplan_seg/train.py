"""Training and evaluation loops."""
from __future__ import annotations

import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import FloorPlanDataset, class_pixel_frequencies, class_weights
from .inference import predict_mask
from .metrics import FloorPlanEvaluator
from .models import DiceCELoss, ResNetUNet, build_model
from .prepare import load_sample, read_index


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(device: str | None = None) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def _worker_init(worker_id):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = random.Random(torch.initial_seed() % 2**32)


def evaluate(model, processed_dir, split="val", device="cpu", limit=None, tile=1024,
             amp=False, keep_predictions=False):
    """Run whole-floor prediction on a split; return (summary dict, evaluator, predictions)."""
    rows = [r for r in read_index(processed_dir) if r["split"] == split]
    if limit:
        rows = rows[:limit]
    ev = FloorPlanEvaluator()
    preds = {}
    for r in rows:
        image, gt, gt_rooms = load_sample(processed_dir, split, r["sample"])
        pred = predict_mask(model, image, device=device, tile=tile, amp=amp)
        ev.update(pred, gt, gt_rooms, r["sample"])
        if keep_predictions:
            preds[r["sample"]] = pred
    return ev.summary(), ev, preds


def selection_score(s: dict) -> float:
    """Model-selection score: mean of the two target metrics, wall F1 and room F1."""
    return (s["wall_f1"] + s["room_f1"]) / 2


def train(processed_dir, out_dir, model_name="pretrained", encoder="resnet34", epochs=30,
          batch_size=8, crop=512, lr=3e-4, encoder_lr=1e-4, weight_decay=1e-4, workers=2,
          device=None, limit_train=None, limit_val=120, seed=42, amp=True, log_every=50,
          resume=True):
    """Train one model configuration; writes checkpoints, history.csv and config.json to out_dir.

    With ``resume`` (default), an interrupted run continues from ``out_dir/last.pt``,
    which matters on Colab, where sessions disconnect.
    """
    seed_everything(seed)
    device = pick_device(device)
    use_amp = amp and device.startswith("cuda")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = dict(model=model_name, encoder=encoder, epochs=epochs, batch_size=batch_size, crop=crop,
                  lr=lr, encoder_lr=encoder_lr, weight_decay=weight_decay, limit_train=limit_train,
                  limit_val=limit_val, seed=seed, device=device, amp=use_amp)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    train_ds = FloorPlanDataset(processed_dir, "train", crop=crop, train=True, limit=limit_train, seed=seed)
    # On Linux (Colab), worker processes are forked, so a dataset class defined in a notebook
    # works too (newer Python versions would otherwise start them with "forkserver").
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers,
                        drop_last=True, pin_memory=device.startswith("cuda"),
                        worker_init_fn=_worker_init if workers else None,
                        persistent_workers=bool(workers),
                        multiprocessing_context="fork" if workers and sys.platform == "linux" else None)
    weights = class_weights(class_pixel_frequencies(processed_dir, "train")).to(device)
    print("class weights:", [round(float(w), 2) for w in weights])

    model = build_model(model_name, encoder=encoder).to(device)
    pretrained = model_name != "scratch"
    groups = [{"params": list(model.encoder_parameters()), "lr": encoder_lr if pretrained else lr},
              {"params": list(model.decoder_parameters()), "lr": lr}]
    opt = torch.optim.AdamW(groups, weight_decay=weight_decay)
    total_steps = epochs * len(loader)
    warmup = min(500, total_steps // 10)

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = DiceCELoss(weight=weights)

    history, best = [], -1.0
    step, start_epoch = 0, 1
    last_path = out_dir / "last.pt"
    if resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        same = all(ck["config"].get(k) == config[k] for k in ("model", "encoder", "epochs", "crop", "batch_size"))
        if same and "optimizer" in ck:
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            scaler.load_state_dict(ck["scaler"])
            history, step = ck["history"], ck["step"]
            best = max((h["val_score"] for h in history), default=-1.0)
            start_epoch = ck["epoch"] + 1
            if start_epoch > epochs:
                print(f"already trained for {epochs} epoch{'s' if epochs != 1 else ''}: nothing to do")
            else:
                print(f"resuming from epoch {start_epoch}")
        else:
            print("last.pt belongs to a different configuration: starting from scratch")
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        t0, running, n = time.time(), 0.0, 0
        for x, y, _ in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            running += loss.item()
            n += 1
            if log_every and n % log_every == 0:
                print(f"  epoch {epoch} step {n}/{len(loader)} loss {running / n:.4f}")
        train_time = time.time() - t0

        t1 = time.time()
        summary, _, _ = evaluate(model, processed_dir, "val", device, limit=limit_val, amp=use_amp)
        score = selection_score(summary)
        row = {"epoch": epoch, "train_loss": running / max(1, n), "val_miou": summary["miou"],
               "val_wall_f1": summary["wall_f1"], "val_room_f1": summary["room_f1"],
               "val_door_f1": summary["door_f1"], "val_window_f1": summary["window_f1"],
               "val_score": score, "lr": sched.get_last_lr()[-1],
               "train_s": round(train_time), "val_s": round(time.time() - t1)}
        history.append(row)
        print(f"epoch {epoch}/{epochs} loss {row['train_loss']:.4f} | val mIoU {summary['miou']:.3f} "
              f"wall F1 {summary['wall_f1']:.3f} room F1 {summary['room_f1']:.3f} "
              f"door F1 {summary['door_f1']:.3f} window F1 {summary['window_f1']:.3f} "
              f"| {row['train_s']}s + {row['val_s']}s")
        ckpt = {"model": model.state_dict(), "config": config, "epoch": epoch, "val": summary}
        if score > best:
            best = score
            torch.save(ckpt, out_dir / "best.pt")
        torch.save(dict(ckpt, optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                        scaler=scaler.state_dict(), history=history, step=step), last_path)
        with open(out_dir / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(history)
    return history


def load_model(checkpoint: str | Path, device: str = "cpu"):
    """Rebuild a trained model from a checkpoint; return (model in eval mode, checkpoint dict)."""
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    # Weights come from the checkpoint, so skip downloading the ImageNet weights.
    model = ResNetUNet(encoder=cfg.get("encoder", "resnet34"), pretrained=False,
                       attention=cfg["model"] == "attention")
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt
