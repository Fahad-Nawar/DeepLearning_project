import csv

import cv2
import numpy as np
import torch

from floorplan_seg.prepare import INDEX_FIELDS
from floorplan_seg.svg_labels import ROOM, WALL
from floorplan_seg.train import load_model, train


def make_processed(tmp_path, n=4, size=96):
    rows = []
    for split in ("train", "val", "test"):
        (tmp_path / split).mkdir(parents=True)
        for i in range(n):
            mask = np.zeros((size, size), np.uint8)
            mask[8:88, 8:88] = WALL
            mask[14:82, 14:82] = ROOM
            rooms = (mask == ROOM).astype(np.uint16)
            image = np.full((size, size, 3), 255, np.uint8)
            image[mask == WALL] = 0
            name = f"s{i}"
            cv2.imwrite(str(tmp_path / split / f"{name}.png"), image)
            cv2.imwrite(str(tmp_path / split / f"{name}_mask.png"), mask)
            cv2.imwrite(str(tmp_path / split / f"{name}_rooms.png"), rooms)
            row = {k: "" for k in INDEX_FIELDS}
            row.update(split=split, sample=name, house=name, floor=1, category="synthetic",
                       width=size, height=size, scale=0.5, n_rooms=1)
            rows.append(row)
    with open(tmp_path / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return tmp_path


KW = dict(model_name="scratch", encoder="resnet18", batch_size=2, crop=64, workers=0,
          limit_val=2, log_every=0, device="cpu")


def test_train_writes_checkpoints_and_resumes(tmp_path, capsys):
    data = make_processed(tmp_path / "data")
    out = tmp_path / "run"
    h1 = train(data, out, epochs=1, **KW)
    assert len(h1) == 1 and (out / "best.pt").exists() and (out / "last.pt").exists()
    assert (out / "history.csv").exists()

    # Re-running a finished run with the same configuration does no more epochs.
    capsys.readouterr()
    h_again = train(data, out, epochs=1, **KW)
    assert "already trained for 1 epoch: nothing to do" in capsys.readouterr().out
    assert h_again == h1

    model, ckpt = load_model(out / "best.pt")
    assert ckpt["config"]["model"] == "scratch" and "optimizer" not in ckpt


def test_train_resumes_an_interrupted_run(tmp_path, capsys):
    data = make_processed(tmp_path / "data")
    out = tmp_path / "run"
    h = train(data, out, epochs=2, **KW)
    # Make last.pt look like the run stopped after epoch 1.
    ck = torch.load(out / "last.pt", weights_only=False)
    ck.update(epoch=1, history=ck["history"][:1])
    torch.save(ck, out / "last.pt")
    capsys.readouterr()
    h_resumed = train(data, out, epochs=2, **KW)
    assert "resuming from epoch 2" in capsys.readouterr().out
    assert [r["epoch"] for r in h_resumed] == [1, 2] and h_resumed[0] == h[0]


def test_train_restarts_when_configuration_changes(tmp_path, capsys):
    data = make_processed(tmp_path / "data")
    out = tmp_path / "run"
    train(data, out, epochs=1, **KW)
    capsys.readouterr()
    h = train(data, out, epochs=2, **KW)   # the schedule depends on epochs, so this is a new run
    assert "different configuration" in capsys.readouterr().out
    assert [r["epoch"] for r in h] == [1, 2]
