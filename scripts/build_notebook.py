"""Generate FloorPlan_Segmentation_DL.ipynb (the course notebook) from the cells below.

Edit the cells here and re-run:
    python scripts/build_notebook.py
"""
import ast
from pathlib import Path

import nbformat as nbf

CELLS = []
PACKAGE = Path(__file__).resolve().parents[1] / "floorplan_seg"
WRITTEN_OUT = {}   # module -> (its top-level names, the names copied into the notebook)


def md(text):
    CELLS.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    CELLS.append(nbf.v4.new_code_cell(text.strip("\n")))


def package_code(module, *names):
    """Source of top-level definitions in floorplan_seg/<module>.py, copied as they are.

    The notebook writes out the dataset, model, loss and training code instead of importing it.
    Copying it from the package when the notebook is built keeps a single version of that code,
    the one the tests and command-line scripts use.
    """
    src = (PACKAGE / f"{module}.py").read_text(encoding="utf-8")
    lines = src.splitlines()
    found = {}
    for node in ast.parse(src).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        else:
            continue
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        while start > 1 and lines[start - 2].lstrip().startswith("#"):   # comment lines above it
            start -= 1
        found[name] = "\n".join(lines[start - 1:node.end_lineno])
    missing = [n for n in names if n not in found]
    if missing:
        raise KeyError(f"floorplan_seg/{module}.py has no top-level {missing}")
    WRITTEN_OUT.setdefault(module, (set(found), set()))[1].update(names)
    out = found[names[0]]
    for prev, name in zip(names, names[1:]):   # constants stay together; definitions get 2 blank lines
        out += ("\n" if prev.isupper() and name.isupper() else "\n\n\n") + found[name]
    return out


md(r"""
# Floor-Plan Segmentation with a Pretrained ResNet-34 U-Net

**ARTI 402 Deep Learning: Course Project**<br>
College of Computer Science and Information Technology, Imam Abdulrahman Bin Faisal University<br>
**Group:** 2

| # | Name | Student ID |
|:-:|---|:-:|
| 1 | Wesam Jaber Mohammed Almalki | 2240005660 |
| 2 | Faris Mohammed Saeed Alshahrani | 2240005572 |
| 3 | Ahmed Mohammed Ibrahim Albouainain | 2240006128 |
| 4 | Fawaz Mohammed Saeed Alshahrani | 2240005571 |
| 5 | Mohammed Talal Hussain Altowairqi | 2240005295 |
| 6 | Fahad Nawar Mohammed Alotaibi | 2240002024 |

---

*Abstract*—Floor plans are usually shared as images, but many applications need their
structure: where the walls, doors, windows and rooms are. This project trains a U-Net whose
ResNet-34 encoder is pretrained on ImageNet (transfer learning) to label every pixel of a
floor-plan image as background, room, wall, door or window, and converts the result into a vector
floor plan. The model is trained on the CubiCasa5K dataset (5,000 annotated plans, 6,116 floors)
and evaluated on 503 held-out test floors with pixel IoU, a boundary-tolerant wall F1 score and an
object-level room F1 score, against targets of 0.80 and 0.75. It exceeds both targets (wall
F1 ≈ 0.95, room F1 ≈ 0.80; Section V-B), and its predictions are turned into walls, doors, windows
and room polygons with areas (Section V-D).

*Index Terms*—CubiCasa5K, floor-plan analysis, semantic segmentation, transfer learning, U-Net.

---

### Running this notebook

1. Upload `colab_bundle.zip` (the project code) to a Google Drive folder named
   `FloorPlan_Segmentation_DL`, so the path is `MyDrive/FloorPlan_Segmentation_DL/colab_bundle.zip`.
   The notebook imports only the data preparation, the metrics, the vectorization and the plotting
   helpers from it. The dataset, model, loss and training code is written out in Sections III and IV.
2. Open this notebook in Colab and pick a GPU runtime (Runtime → Change runtime type → T4 GPU).
3. Data: if `cubicasa5k_prepared.zip` (0.7 GB, made with `scripts/pack_prepared.py`) is in the same
   Drive folder, the notebook restores it in a few minutes. Without it, the first run downloads
   CubiCasa5K (5.5 GB) from Zenodo to the Colab machine, prepares it (about 30 min) and saves
   `cubicasa5k_prepared.zip` to Drive for later sessions.
4. Run all cells. Training takes about 3.7 minutes per epoch on a T4 GPU, so about 75 minutes for
   20 epochs (the training cell prints the time per epoch); keep the tab open. Checkpoints are saved to Drive after every epoch. If
   Colab disconnects, reconnect and run all cells again: a finished model is not trained again and
   an interrupted one resumes where it stopped. When all cells have run, save the notebook
   (File → Save) so the outputs stay in it.
5. The `RUN` name in the configuration cell (Section III-A) names the folders on Drive that hold the
   model and results of this run. Keep it to continue an interrupted run or to reuse a trained
   model; a new name trains from scratch. `RUN = ""` reuses the model that the web application
   runs, with its saved test results.

Set `QUICK = True` in the configuration cell (Section III-A) to check in a few minutes that
everything runs (a handful of floors, one epoch). The numbers from a quick run mean nothing.
""")

md(r"""
## I. Introduction

Deep learning is a branch of machine learning in which neural networks with many layers learn
useful features directly from data instead of relying on hand-written rules. It is the standard
approach in image recognition, speech recognition, machine translation, medical imaging and many
other fields. Public platforms such as Kaggle.com make projects of this kind practical, because
they host datasets and competitions on which models can be trained and compared. The data of this
project, CubiCasa5K, is published by its authors on Zenodo, and the purpose of the project is to
develop and train a deep learning model on it that finds the structure of a floor plan.

A floor plan describes the layout of a building, but it is usually shared as a scanned page, a PDF
or an image. A program that works with the layout, for example to measure room areas, build a 3D
model, guide indoor navigation or plan indoor wireless coverage, needs the plan as geometry
instead: the walls with their position and thickness, the doors and windows in them, and the rooms
as closed polygons. Tracing this by hand is slow, and fixed rules break on the many drawing styles
of real plans, with their text, furniture symbols, dimension lines and hatching.

Deep convolutional networks can learn this task from annotated examples. Zeng et al. [1] recognize
room boundaries and room types with a multi-task network, and Kalervo et al. [2] released
CubiCasa5K, 5,000 floor-plan images with polygon annotations, together with a multi-task baseline.
A common and simpler choice for labelling every pixel is U-Net [3], an encoder–decoder network
whose skip connections carry fine spatial detail to the decoder. This detail matters for thin
structures such as walls.

This project builds such a segmentation model: a U-Net whose encoder is a ResNet-34 [4] pretrained
on ImageNet [5]. Reusing features learned on millions of photographs (transfer learning) lets the
network start from useful edge and texture detectors instead of random weights, so it needs less
data and fewer epochs to learn floor plans. The predictions are then converted into a vector
floor plan. The code is written in PyTorch [6] and runs on a Google Colab GPU.

The notebook follows the structure of the project report. Section II states the goals, Section III
prepares the data, Section IV describes and trains the model, Section V evaluates it, and
Section VI concludes.
""")

md(r"""
## II. Goals and Objectives

**Goal.** Train a deep network that turns a raster floor-plan image into a map of five classes
(background, room, wall, door, window), and convert that map into a vector floor plan.

**Objectives.**

1. Prepare CubiCasa5K for segmentation: draw class masks and room-instance masks from its SVG
   annotations (Section III).
2. Implement a U-Net with an ImageNet-pretrained ResNet-34 encoder in PyTorch, with a loss that
   handles the class imbalance (Section IV).
3. Train it on the training split and keep the epoch that scores best on the validation split
   (Section IV).
4. Evaluate it on the held-out test split against the performance targets (Section V).
5. Convert its predictions into walls, doors, windows and room polygons (Section V-D).

**Performance targets.** Set before training: **wall F1 ≥ 0.80** (2-pixel tolerance) and
**room F1 ≥ 0.75** (rooms matched at IoU ≥ 0.5). Both metrics are defined in Section V-A.
""")

md(r"""
## III. Data Acquisition and Preprocessing

### A. Environment and Configuration

The first cell mounts Google Drive and unpacks the project code; the second sets the experiment
settings.
""")
code(r"""
import json, os, shutil, sys, time, zipfile
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    STORE = Path("/content/drive/MyDrive/FloorPlan_Segmentation_DL")   # code bundle in; checkpoints and results out
    PROJECT = Path("/content/FloorPlan_Segmentation_DL")
    if not (PROJECT / "floorplan_seg").exists():
        bundle = STORE / "colab_bundle.zip"
        if not bundle.exists():
            raise FileNotFoundError(f"Upload colab_bundle.zip to Google Drive so that it is at {bundle}")
        with zipfile.ZipFile(bundle) as z:
            z.extractall(PROJECT)
    WORK = Path("/content")                           # fast local disk for the dataset
else:
    PROJECT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "floorplan_seg").is_dir())
    STORE = PROJECT
    WORK = PROJECT / "data"
sys.path.insert(0, str(PROJECT))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

print("Colab:", IN_COLAB, "| project:", PROJECT)
print("PyTorch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
""")

code(r"""
QUICK = False   # True: a few houses and one epoch, only to check that the notebook runs

ENCODER = "resnet34"
MODEL = "pretrained"        # U-Net with an ImageNet-pretrained encoder (Section IV-B)
RUN = "pretrained_only"     # name of this training run: its model and results go to folders with this name.
                            # A new name trains from scratch; keep the name to continue an interrupted run.
                            # "" reuses the model that the web application runs (folders "resnet34").
EPOCHS = 20
BATCH_SIZE = 8
CROP = 512                  # training patch size, in pixels of the half-resolution plans
LIMIT_VAL = 120             # validation floors scored after each epoch (model selection)
SEED = 42
WORKERS = 2 if IN_COLAB else 0
LIMIT_TRAIN = None          # training floors; None = all
TEST_LIMIT = None           # test floors; None = all

if QUICK:
    ENCODER, EPOCHS, BATCH_SIZE, CROP = "resnet18", 1, 4, 256
    LIMIT_TRAIN, LIMIT_VAL, TEST_LIMIT = 16, 6, 12

TAG = "quick" if QUICK else "_".join(part for part in (ENCODER, RUN) if part)
DATA = WORK / "processed"
RUNS = STORE / "runs" / TAG
RESULTS = STORE / "results" / TAG
FIGS = RESULTS / "figures"          # figures for the report
FIGS.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEVICE == "cuda"

def fully_trained():
    history = RUNS / MODEL / "history.csv"
    return history.exists() and len(pd.read_csv(history)) >= EPOCHS

if DEVICE == "cpu" and not QUICK:
    if fully_trained():
        print("No GPU, but the model is already trained: this run uses the saved checkpoint.")
    else:
        print("WARNING: no GPU. Full training on a CPU takes days: use a Colab GPU runtime or set QUICK = True.")
""")

md(r"""
### B. Dataset

CubiCasa5K [2] contains 5,000 floor-plan images of Finnish homes, collected from real estate
listings and annotated with polygons. The images come in three styles: `colorful`,
`high_quality` and `high_quality_architectural`. Each house folder holds the plan image
(`F1_scaled.png`, and `F2_...` for upper floors) and `model.svg`, whose polygons mark spaces
(rooms), walls, doors, windows, columns and railings. The data is downloaded from Zenodo [7] and is
licensed for non-commercial use only (CC BY-NC-SA 4.0).

### C. From SVG Annotations to Label Masks

`floorplan_seg/prepare.py` turns every floor into three files:

* the plan image, cropped to the annotated area plus a 32-pixel margin (some pages also show
  unannotated neighbouring flats), downscaled by 0.5 and stored as lossless WebP (a third of the
  PNG size, identical pixels);
* a class mask with 5 classes: **0 background, 1 room, 2 wall, 3 door, 4 window**. Polygons are
  drawn in the order rooms → walls and columns → windows → doors, so openings cut through walls.
  Outdoor areas, car ports and "open to below" spaces are not rooms;
* a room-instance mask (one id per annotated room), used to score rooms as objects (room F1,
  Section V-A).

Houses with several floors give one sample per floor. The official train/val/test lists split by
house, so floors of one house never appear in two splits.
""")

code(r"""
from floorplan_seg.prepare import load_sample, pack_prepared, prepare_dataset, read_index

ZENODO_URL = "https://zenodo.org/records/2613548/files/cubicasa5k.zip?download=1"
PREPARED_ZIP = STORE / "cubicasa5k_prepared.zip"     # compact prepared data on Drive (0.7 GB)

def find_raw():
    for p in [WORK / "cubicasa5k", PROJECT.parent / "cubicasa5k" / "cubicasa5k", PROJECT.parent / "cubicasa5k"]:
        if (p / "train.txt").exists():
            return p
    return None

if (DATA / "index.csv").exists():
    print("prepared data found:", DATA)
elif PREPARED_ZIP.exists():
    print("restoring the prepared data from Drive ...")
    t0 = time.time()
    partial = DATA.with_name(DATA.name + "_partial")   # renamed only when complete
    with zipfile.ZipFile(PREPARED_ZIP) as z:
        z.extractall(partial)
    if DATA.exists():
        shutil.rmtree(DATA)          # an earlier, interrupted preparation
    partial.rename(DATA)
    print(f"restored in {(time.time() - t0) / 60:.1f} min")
else:
    raw = find_raw()
    if raw is None:
        assert IN_COLAB, "CubiCasa5K not found: download it from Zenodo and unzip it next to the project folder"
        zip_path = WORK / "cubicasa5k.zip"
        print("downloading CubiCasa5K (5.5 GB) from Zenodo ...")
        !curl -L -C - --retry 5 --progress-bar -o "{zip_path}" "{ZENODO_URL}"
        with zipfile.ZipFile(zip_path) as z:   # unpack only what is used (skip F*_original.png, 2.8 GB)
            z.extractall(WORK, members=[n for n in z.namelist() if n.endswith((".txt", "_scaled.png", ".svg"))])
        zip_path.unlink()
        raw = find_raw()
    t0 = time.time()
    prepare_dataset(raw, DATA, workers=os.cpu_count())
    print(f"prepared in {(time.time() - t0) / 60:.1f} min")
    if IN_COLAB:
        print("saving a compact copy to Drive for later sessions ...")
        pack_prepared(DATA, PREPARED_ZIP, workers=os.cpu_count())

index = pd.DataFrame(read_index(DATA))
for c in ["floor", "width", "height", "n_rooms", "n_walls", "n_doors", "n_windows"]:
    index[c] = pd.to_numeric(index[c])
print(len(index), "floors")
""")

md(r"""
### D. Dataset Statistics

**TABLE I.** Size of each split (floors, annotated objects, median image size in pixels)
""")

code(r"""
splits = ["train", "val", "test"]
overview = index.groupby("split").agg(
    houses=("house", "nunique"), floors=("sample", "size"), rooms=("n_rooms", "sum"),
    doors=("n_doors", "sum"), windows=("n_windows", "sum"),
    median_width_px=("width", "median"), median_height_px=("height", "median")).reindex(splits)
display(overview)
""")

md(r"""
**TABLE II.** Floors of each image style in each split
""")

code(r"""
display(pd.crosstab(index["category"], index["split"]).reindex(columns=splits))
floors_per_house = index.groupby("house").size()
print(f"{(floors_per_house > 1).sum()} houses have more than one floor "
      f"({floors_per_house[floors_per_house > 1].sum()} floors); each floor is a separate sample.")
""")

md(r"""
### E. Examples
""")

code(r"""
from floorplan_seg.viz import PALETTE, colorize, legend_handles, overlay

def show_examples(samples, split="train", save=None):
    fig, axes = plt.subplots(len(samples), 3, figsize=(15, 5 * len(samples)), squeeze=False)
    for row, s in zip(axes, samples):
        image, mask, rooms = load_sample(DATA, split, s)
        row[0].imshow(image); row[0].set_title(s, fontsize=9)
        row[1].imshow(overlay(image, mask)); row[1].set_title("class mask")
        row[2].imshow(np.ma.masked_equal(rooms, 0), cmap="tab20", interpolation="nearest")
        row[2].set_title(f"room instances ({len(np.unique(rooms)) - 1})")
        for a in row:
            a.axis("off")
    fig.legend(handles=legend_handles(), loc="lower center", ncol=5)
    plt.tight_layout()
    if save:
        fig.savefig(FIGS / save, dpi=120)
    plt.show()

rng = np.random.default_rng(SEED)
train_samples = index.loc[index.split == "train", "sample"].to_numpy()
show_examples(rng.choice(train_samples, size=min(3, len(train_samples)), replace=False), save="data_examples.png")
""")

md(r"""
**Fig. 1.** Three training floors: the plan image (left), the class mask drawn from the SVG
annotation over the plan (middle), and the room-instance mask (right).

### F. Class Imbalance

Walls, doors and windows cover few pixels, so each class gets a cross-entropy weight by
median-frequency balancing, $w_c = \mathrm{median}(f) / f_c$, clipped to [0.1, 10], where $f_c$ is
the fraction of training pixels of class $c$.
""")

code("""
from floorplan_seg.svg_labels import CLASSES


""" + package_code("data", "class_pixel_frequencies", "class_weights"))

code(r"""
freq = class_pixel_frequencies(DATA, "train")
weights = class_weights(freq).numpy()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].bar(CLASSES, freq * 100, color=PALETTE / 255, edgecolor="black")
ax[0].set_yscale("log"); ax[0].set_ylabel("% of training pixels (log)"); ax[0].set_title("Class imbalance")
ax[1].bar(CLASSES, weights, color=PALETTE / 255, edgecolor="black")
ax[1].set_title("Cross-entropy weights (median-frequency balancing)")
plt.tight_layout(); fig.savefig(FIGS / "class_balance.png", dpi=150); plt.show()
""")

md(r"""
**Fig. 2.** Share of training pixels per class (left, log scale) and the resulting loss weights
(right).

**TABLE III.** Pixel share and loss weight of each class
""")

code(r"""
display(pd.DataFrame({"pixel %": freq * 100, "loss weight": weights}, index=CLASSES).round(3))
""")

md(r"""
### G. Training Input Pipeline

The code below feeds the network. A prepared floor is read back, padded if it is smaller than
`CROP`, cut to a random `CROP`×`CROP` patch and augmented with changes that keep a floor plan a
valid floor plan: 90-degree rotations, flips, grayscale, contrast and brightness, slight blur.
Images are normalized with the ImageNet mean and standard deviation that the pretrained encoder
expects. Validation and test floors are not cropped or augmented.
""")

code("""
import random
from torch.utils.data import Dataset


""" + package_code("data", "IMAGENET_MEAN", "IMAGENET_STD", "normalize", "_pad_to", "augment"))

code(package_code("data", "FloorPlanDataset"))

code(r"""
ds = FloorPlanDataset(DATA, "train", crop=CROP, train=True, seed=SEED)
fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for k in range(4):
    x, y, name = ds[0]
    axes[0, k].imshow((x.permute(1, 2, 0).numpy() * IMAGENET_STD + IMAGENET_MEAN).clip(0, 1))
    axes[1, k].imshow(colorize(y.numpy()))
    axes[0, k].axis("off"); axes[1, k].axis("off")
fig.suptitle(f"four augmented {CROP}x{CROP} crops of {name}")
plt.tight_layout(); fig.savefig(FIGS / "augmentation.png", dpi=120); plt.show()
""")

md(r"""
**Fig. 3.** Four random crops of the same training floor after augmentation (top) and their
label masks (bottom): what the network sees during training.
""")
md(r"""
## IV. Model Development and Training

### A. Architecture

**U-Net with a pretrained ResNet encoder.** The encoder is a torchvision ResNet-34 [4], initialized
with its ImageNet [5] weights, that extracts features at 1/2, 1/4, 1/8, 1/16 and 1/32 of the input
resolution. The decoder [3] upsamples step by step and concatenates the encoder feature map of the
same resolution (skip connection), then a 1×1 convolution gives 5 class scores per pixel. The skip
connections carry the fine detail that thin walls, doors and windows need.

The project's model code also has an optional gate on each skip connection (`AttentionGate`). It is
switched off in this project (`attention=False`), so the skip feature maps pass unchanged.
""")

code("""
import torch.nn as nn
import torch.nn.functional as F
import torchvision


""" + package_code("models", "conv_bn_relu", "AttentionGate", "DecoderBlock"))

code(package_code("models", "ResNetUNet"))

md(r"""
### B. Model Setting

`build_model` builds the network from a named setting. This project uses `pretrained`: ImageNet
weights in the encoder and no gates on the skip connections (`MODEL` in Section III-A).
""")

code(package_code("models", "CONFIGS", "build_model"))

md(r"""
**TABLE IV.** Number of parameters of the model (millions)
""")

code(r"""
cfg = CONFIGS[MODEL]
m = ResNetUNet(encoder=ENCODER, pretrained=False, attention=cfg["attention"])   # weights not needed to count
enc = sum(p.numel() for p in m.encoder_parameters())
total = sum(p.numel() for p in m.parameters())
display(pd.DataFrame([{"model": MODEL, "encoder": ENCODER, "encoder init": "ImageNet" if cfg["pretrained"] else "random",
                       "encoder params (M)": enc / 1e6, "decoder params (M)": (total - enc) / 1e6,
                       "total params (M)": total / 1e6}]).set_index("model").round(2))
with torch.no_grad():
    x = torch.randn(1, 3, CROP, CROP)
    print("input", tuple(x.shape), "-> output", tuple(m.eval()(x).shape))
""")

md(r"""
### C. Loss Function

Walls, doors and windows are thin and rare (Fig. 2), so the loss is weighted cross-entropy plus
soft Dice [8] over the four foreground classes:

$$\mathcal{L} = \mathrm{CE}_w(\hat y, y) + \frac{1}{4}\sum_{c=1}^{4}\left(1 - \frac{2\sum \hat y_c y_c + 1}{\sum \hat y_c + \sum y_c + 1}\right)$$
""")

code(package_code("models", "DiceCELoss"))

md(r"""
### D. Whole-Floor Prediction

Validation and test floors are predicted whole, in overlapping 1024×1024 tiles whose softmax
outputs are averaged, so plans of any size fit in GPU memory.
""")

code(package_code("inference", "_starts", "predict_probs", "predict_mask"))

md(r"""
### E. Validation and Model Selection

After each epoch the model predicts 120 validation floors. The metrics (wall F1 and room F1,
defined in Section V-A) come from `floorplan_seg/metrics.py`. The epoch with the best mean of wall
F1 and room F1 is kept.
""")

code("""
from floorplan_seg.metrics import FloorPlanEvaluator


""" + package_code("train", "evaluate", "selection_score"))

md(r"""
### F. Training Procedure

AdamW [9] with weight decay 10⁻⁴; the learning rate is 3·10⁻⁴ for the new decoder and a lower
10⁻⁴ for the pretrained encoder, so that its ImageNet features are adjusted rather than
overwritten, with linear warm-up and then cosine decay to 0. Mixed precision (float16 autocast with gradient scaling) runs on the GPU. After
every epoch the loop validates, appends a row to `history.csv`, saves `best.pt` when the score
improves, and saves `last.pt` with the optimizer, scheduler and scaler state, so a run that Colab
interrupts resumes where it stopped.
""")

code("""
import csv
import math
from torch.utils.data import DataLoader


""" + package_code("train", "seed_everything", "pick_device", "_worker_init"))

code(package_code("train", "train"))

code(package_code("train", "load_model"))

md(r"""
### G. Training the Model

The model is trained for `EPOCHS` epochs (Section III-A). Checkpoints go to `RUNS/pretrained/` (`best.pt`, `last.pt`,
`history.csv`, `config.json`). If the model in that folder has already been trained for all
epochs, the next cell only says so, and the rest of the notebook uses the saved checkpoint and
training history; an interrupted run resumes where it stopped.
""")

code(r"""
if fully_trained():
    print(f"{MODEL}: already trained for {EPOCHS} epoch{'s' if EPOCHS != 1 else ''} in {RUNS / MODEL}; "
          "the saved checkpoint is used")
else:
    if DEVICE == "cpu" and not QUICK:
        raise RuntimeError("No GPU: training would take days. Choose Runtime > Change runtime type > T4 GPU, "
                           "then run all cells again (nothing trained so far is lost).")
    t0 = time.time()
    train(DATA, RUNS / MODEL, model_name=MODEL, encoder=ENCODER, epochs=EPOCHS, batch_size=BATCH_SIZE,
          crop=CROP, limit_train=LIMIT_TRAIN, limit_val=LIMIT_VAL, seed=SEED, workers=WORKERS, device=DEVICE,
          log_every=0 if QUICK else 200)
    print(f"{MODEL}: {(time.time() - t0) / 60:.1f} min in this session")
""")

code(r"""
h = pd.read_csv(RUNS / MODEL / "history.csv")
best = h.loc[h["val_score"].idxmax()]
fig, axes = plt.subplots(1, 4, figsize=(19, 3.8))
panels = [("train_loss", "training loss"), ("val_miou", "val mIoU"),
          ("val_wall_f1", "val wall F1 (target 0.80)"), ("val_room_f1", "val room F1 (target 0.75)")]
for ax, (col, title) in zip(axes, panels):
    ax.plot(h["epoch"], h[col], marker="o", ms=3, c="#B86E00")
    ax.axvline(best["epoch"], ls=":", c="gray", lw=1)
    ax.set_title(title); ax.set_xlabel("epoch")
axes[2].axhline(0.80, ls="--", c="gray", lw=1)
axes[3].axhline(0.75, ls="--", c="gray", lw=1)
plt.tight_layout(); fig.savefig(FIGS / "training_curves.png", dpi=150); plt.show()
""")

md(r"""
**Fig. 4.** Training loss and validation scores after every epoch. Dashed lines: the targets;
dotted line: the epoch kept (best validation score).

**TABLE V.** Training summary (val score = mean of validation wall F1 and room F1)
""")

code(r"""
display(pd.DataFrame([{"model": MODEL, "epochs": len(h), "best epoch (val)": int(best["epoch"]),
                       "best val score": best["val_score"], "val wall F1": best["val_wall_f1"],
                       "val room F1": best["val_room_f1"], "final train loss": h["train_loss"].iloc[-1],
                       "training time (min)": (h["train_s"] + h["val_s"]).sum() / 60,
                       "median s per epoch": h["train_s"].median()}]).set_index("model").round(3))
""")
md(r"""
## V. Evaluation and Analysis

### A. Metrics

All test floors, never seen during training or model selection, are predicted whole. The metrics
are computed in `floorplan_seg/metrics.py`:

* **mIoU** and per-class IoU over all pixels.
* **Wall F1** (target ≥ 0.80). Pixel precision and recall of the wall class with a 2-pixel
  tolerance: a predicted wall pixel is correct if a true wall pixel lies within 2 px, and a true
  wall pixel is found if a predicted one lies within 2 px. Counts are pooled over all test floors.
* **Room F1** (target ≥ 0.75). Rooms are the connected regions of the room class (walls, doors and
  windows separate them). Each predicted room is matched one-to-one to an annotated room when their
  IoU ≥ 0.5.
* **Door and window F1.** Connected components matched at IoU ≥ 0.3, because they are small.

### B. Test Results
""")

code(r"""
n_test = int((index["split"] == "test").sum())
if TEST_LIMIT:
    n_test = min(n_test, TEST_LIMIT)

ckpt = RUNS / MODEL / "best.pt"
out = RESULTS / MODEL
out.mkdir(parents=True, exist_ok=True)
mfile, pfile = out / "metrics.json", out / "per_image.csv"
model, ck = load_model(ckpt, DEVICE)
# Saved results are reused only if they are newer than the checkpoint and cover every test floor.
if (mfile.exists() and pfile.exists() and mfile.stat().st_mtime > ckpt.stat().st_mtime
        and json.loads(mfile.read_text()).get("n_images") == n_test):
    s, per_image = json.loads(mfile.read_text()), pd.read_csv(pfile)
    print(f"{MODEL}: loaded the saved test results ({s['n_images']} test floors)")
else:
    t0 = time.time()
    s, ev, _ = evaluate(model, DATA, "test", DEVICE, limit=TEST_LIMIT, amp=AMP)
    s["best_epoch"] = ck["epoch"]
    mfile.write_text(json.dumps(s, indent=2))
    per_image = pd.DataFrame(ev.per_image)
    per_image.to_csv(pfile, index=False)
    print(f"{MODEL}: {s['n_images']} test floors in {time.time() - t0:.0f} s")
""")

md(r"""
**TABLE VI.** Results on the test split (scores pooled over all test floors)
""")

code(r"""
table = pd.DataFrame([{"model": MODEL, "best epoch": s["best_epoch"], "mIoU": s["miou"],
                       **{f"IoU {c}": s["iou"][c] for c in ["room", "wall", "door", "window"]},
                       "wall F1": s["wall_f1"], "room F1": s["room_f1"],
                       "door F1": s["door_f1"], "window F1": s["window_f1"]}]).set_index("model")
table.to_csv(RESULTS / "test_results.csv")
display(table.round(3))
for metric, key, target in [("wall F1", "wall_f1", 0.80), ("room F1", "room_f1", 0.75)]:
    print(f"{metric} {s[key]:.3f} (target {target:.2f}): {'met' if s[key] >= target else 'NOT met'}")

classes = ["room", "wall", "door", "window"]
iou = [s["iou"][c] for c in classes]
f1 = [s[f"{c}_f1"] for c in classes]
x = np.arange(len(classes))
fig, ax = plt.subplots(figsize=(9, 4))
bars = [ax.bar(x - 0.2, iou, 0.38, color="#E8C48A", label="pixel IoU"),
        ax.bar(x + 0.2, f1, 0.38, color="#B86E00", label="F1 (wall: 2-px tolerance; others: objects)")]
for b in bars:
    ax.bar_label(b, fmt="%.2f", fontsize=8, padding=2)
for c, target in [("wall", 0.80), ("room", 0.75)]:   # target of each scored class, over its F1 bar
    i = classes.index(c)
    ax.hlines(target, i + 0.01, i + 0.39, colors="black", linestyles="--", lw=1.2)
    ax.annotate(f"target {target:.2f}", (i + 0.2, target), xytext=(0, -11), textcoords="offset points",
                ha="center", fontsize=7)
ax.set_xticks(x, classes); ax.set_ylim(0, 1.22); ax.set_yticks(np.arange(0, 1.01, 0.2)); ax.set_ylabel("score")
ax.legend(loc="upper center", ncol=2, fontsize=8, frameon=False); ax.set_title(f"Test split ({s['n_images']} floors), mIoU {s['miou']:.3f}")
plt.tight_layout(); fig.savefig(FIGS / "test_scores.png", dpi=150); plt.show()
""")

md(r"""
**Fig. 5.** Test scores of each class. Dashed lines: the wall F1 target (0.80) and the room F1
target (0.75).

### C. Qualitative Results

Columns: plan, ground truth, prediction, and the vector layout built from the prediction
(Section V-D). Floors are ranked by the sum of their wall F1 and room F1.
""")

code(r"""
from floorplan_seg.vectorize import draw_vector, vectorize

def predict(model, image):
    return predict_mask(model, image, device=DEVICE, amp=AMP)

def show_predictions(samples, model, title, save=None):
    scores = per_image.set_index("sample")
    fig, axes = plt.subplots(len(samples), 4, figsize=(19, 4.8 * len(samples)), squeeze=False)
    for row, s in zip(axes, samples):
        image, gt, _ = load_sample(DATA, "test", s)
        pred = predict(model, image)
        r = scores.loc[s]
        panels = [(image, s), (colorize(gt), "ground truth"),
                  (colorize(pred), f"prediction: wall F1 {r.wall_f1:.2f}, room F1 {r.room_f1:.2f}"),
                  (draw_vector(np.full_like(image, 255), vectorize(pred)), "vector layout")]
        for a, (p, t) in zip(row, panels):
            a.imshow(p); a.set_title(t, fontsize=9); a.axis("off")
    fig.suptitle(title)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=5)
    plt.tight_layout()
    if save:
        fig.savefig(FIGS / save, dpi=120)
    plt.show()

ranked = per_image.assign(score=lambda d: d.wall_f1 + d.room_f1).sort_values("score")
mid = len(ranked) // 2
show_predictions(ranked["sample"].iloc[max(0, mid - 1): mid + 2].tolist(), model,
                 "typical test floors", save="typical_predictions.png")
show_predictions(ranked["sample"].iloc[:2].tolist(), model,
                 "hardest test floors", save="hardest_predictions.png")
""")

md(r"""
**Fig. 6.** Typical test floors: the three floors around the median score.

**Fig. 7.** The two hardest test floors.

### D. From Pixels to a Vector Floor Plan

Most uses of a floor plan need geometry, not pixels. `floorplan_seg/vectorize.py` converts a
predicted mask into:

* **walls**: straight segments with a thickness. Walls in floor plans are mostly horizontal or
  vertical, so each wall pixel is given to the direction of its longer run (where two walls
  meet, each is measured on its own), and the walls are extracted with directional
  morphological opening. Thickness and centre line are medians along each wall. Leftover
  pieces (diagonal walls) are fitted with rotated rectangles;
* **doors and windows**: rotated rectangles (centre, width along the wall, depth, angle);
* **rooms**: polygons with their floor area.

Plans rarely state their scale in a machine-readable way, so the code proposes metres per pixel
from the median detected door width (0.9 m assumed). The user should confirm or correct this
value.

The example is the median test floor (the middle row of Fig. 6).

**TABLE VII.** Elements found in the example floor, from the prediction and from the ground truth
""")

code(r"""
from floorplan_seg.vectorize import apply_scale, estimate_scale_from_doors

sample = ranked["sample"].iloc[mid]
image, gt, _ = load_sample(DATA, "test", sample)
print("example floor:", sample)
pred = predict(model, image)
vec_pred, vec_gt = vectorize(pred), vectorize(gt)
display(pd.DataFrame({k: {"from prediction": len(vec_pred[k]), "from ground-truth mask": len(vec_gt[k])}
                      for k in ["walls", "doors", "windows", "rooms"]}))
""")

md(r"""
**TABLE VIII.** Largest rooms of the predicted layout, with the suggested scale
""")

code(r"""
m_per_px = estimate_scale_from_doors(vec_pred["doors"])
if m_per_px:
    vec_m = apply_scale(vec_pred, m_per_px)
    print(f"suggested scale: {m_per_px:.4f} m per pixel (to be confirmed by the user)")
    walls = pd.DataFrame(vec_m["walls"])
    if len(walls):
        print(f"total wall length {walls.length_m.sum():.1f} m, median wall thickness {walls.thickness_m.median():.2f} m")
    rooms = pd.DataFrame(vec_m["rooms"])
    if len(rooms):
        print(f"total room area {rooms.area_m2.sum():.1f} m2")
        display(rooms[["id", "area_px", "area_m2"]].sort_values("area_m2", ascending=False).head(10).round(2))
else:
    print("no doors detected: the user has to enter the scale")
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 7))
axes[0].imshow(image); axes[0].set_title("input plan")
axes[1].imshow(draw_vector(image, vec_pred)); axes[1].set_title("vector layout")
for a in axes:
    a.axis("off")
plt.tight_layout(); fig.savefig(FIGS / "vector_layout.png", dpi=120); plt.show()
""")

md(r"""
**Fig. 8.** The example floor (left) and the vector layout built from its prediction (right): walls,
doors in red, windows in blue, and room polygons.

The layout is saved as JSON. The first item of each list:
""")

code(r"""
excerpt = {k: vec_pred[k][:1] for k in ["walls", "doors", "windows"]}
excerpt["rooms"] = [dict(vec_pred["rooms"][0], polygon=vec_pred["rooms"][0]["polygon"][:4])] if vec_pred["rooms"] else []
print(json.dumps(excerpt, indent=1))
""")

md(r"""
### E. Error Analysis by Plan Type

Scores per image style and per plan size show where the model is weakest. These are means of
per-floor scores, not the pooled scores of Table VI.

**TABLE IX.** Mean per-floor scores by image style
""")

code(r"""
pi = per_image.merge(index[["sample", "category", "n_rooms", "floor"]], on="sample")
display(pi.groupby("category").agg(floors=("sample", "size"), wall_f1=("wall_f1", "mean"),
                                   room_f1=("room_f1", "mean"), door_f1=("door_f1", "mean"),
                                   window_f1=("window_f1", "mean")).round(3))
""")

md(r"""
**TABLE X.** Mean per-floor scores by number of annotated rooms
""")

code(r"""
pi["annotated rooms"] = pd.cut(pi["n_rooms"], [0, 4, 8, 12, 1000], labels=["1-4", "5-8", "9-12", "13+"])
display(pi.groupby("annotated rooms", observed=True).agg(floors=("sample", "size"), wall_f1=("wall_f1", "mean"),
                                                        room_f1=("room_f1", "mean")).round(3))
""")

md(r"""
### F. Discussion

*To be written by the group in its own words from the results above. Questions to answer:*

1. **Training.** How fast did the validation scores rise, and when did they level off (Fig. 4)?
   Is there a sign of overfitting? How does the pretrained encoder help a model trained on about
   5,000 floors?
2. **Targets.** Does the model reach wall F1 ≥ 0.80 and room F1 ≥ 0.75 (Table VI)? Which target
   is closer to failing?
3. **Hardest classes.** Which class is hardest and why (size, class imbalance, confusion between
   doors and windows, annotation style)?
4. **Failure cases.** What do the hardest floors (Fig. 7, Tables IX and X) have in common?
5. **Vector layout.** How close are the counts of walls, doors, windows and rooms to the ground
   truth (Table VII)?
""")
md(r"""
## VI. Conclusion and Future Work

### A. Conclusion

*To be written by the group in its own words: summarize what the model achieves with the numbers
of Tables V and VI, and state whether the performance targets were met.*

### B. Limitations

* **Domain shift.** CubiCasa5K contains Finnish residential plans. Plans from other countries and
  other building types (offices, campuses) follow other drawing conventions, so the scores here
  hold for CubiCasa5K only. A few annotated plans of the target kind are needed to test that.
* **Scale.** The data has no metric scale. The door-width rule only proposes a scale, and an error
  in scale grows quadratically in room areas, so the user must confirm it.
* **One training run.** The model was trained once with one seed; another seed may give slightly
  different scores.
* **Basement floors.** 50 floors drawn as `Floorplan Basement-1` share the page and the floor
  number of Floor-1, so they are left out.

### C. Future Work

* Train with several seeds to measure run-to-run variation.
* Annotate a small set of local plans to measure the domain shift and fine-tune on them.
* Train longer or at full resolution, which may help thin walls and small doors and windows.
* Predict room types as a second task, as in [2].
* Link the floors of multi-floor houses (Table II) for building-level analysis.

### D. Ethics and Data License

* **License.** CubiCasa5K is licensed for non-commercial use only (CC BY-NC-SA 4.0 on Zenodo). Models trained on it
  can be used for this course and for research, not in a commercial product, and the images are
  not redistributed.
* **Privacy.** A floor plan shows the layout of someone's home or workplace. Uploaded plans should
  be stored securely and only for as long as the user needs them.
""")

md(r"""
## Appendix: Analysing a New Floor Plan

Set `UPLOAD = True` and run the cell in Colab to analyse a PNG or JPG plan. The plan is resized so
its long side is 1,200 pixels, similar to the training plans. For PDF plans use
`scripts/predict.py`, which also writes the layout as JSON.
""")

code(r"""
UPLOAD = False

if UPLOAD and IN_COLAB:
    from google.colab import files
    for fname, raw_bytes in files.upload().items():
        img = cv2.cvtColor(cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        f = 1200 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
        mask = predict(model, img)
        v = vectorize(mask)
        if not v["walls"] and not v["rooms"]:
            print(f"{fname}: the plan could not be interpreted (no walls or rooms found)")
            continue
        s = estimate_scale_from_doors(v["doors"])
        print(f"{fname}: {len(v['walls'])} walls, {len(v['doors'])} doors, {len(v['windows'])} windows, "
              f"{len(v['rooms'])} rooms; suggested scale {s if s is None else round(s, 4)} m/px")
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        axes[0].imshow(overlay(img, mask)); axes[1].imshow(draw_vector(img, v))
        for a in axes:
            a.axis("off")
        plt.tight_layout(); plt.show()
""")

md(r"""
## References

[1] Z. Zeng, X. Li, Y. K. Yu, and C.-W. Fu, "Deep floor plan recognition using a multi-task network
with room-boundary-guided attention," in *Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV)*, 2019,
pp. 9096–9104.

[2] A. Kalervo, J. Ylioinas, M. Häikiö, A. Karhu, and J. Kannala, "CubiCasa5K: A dataset and an
improved multi-task model for floorplan image analysis," in *Proc. Scandinavian Conf. Image
Analysis (SCIA)*, Lecture Notes in Computer Science, vol. 11482. Cham, Switzerland: Springer, 2019,
pp. 28–40.

[3] O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional networks for biomedical image
segmentation," in *Proc. Medical Image Computing and Computer-Assisted Intervention (MICCAI)*,
Lecture Notes in Computer Science, vol. 9351. Cham, Switzerland: Springer, 2015, pp. 234–241.

[4] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in
*Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 770–778.

[5] J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, "ImageNet: A large-scale
hierarchical image database," in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*,
2009, pp. 248–255.

[6] A. Paszke *et al.*, "PyTorch: An imperative style, high-performance deep learning library," in
*Advances in Neural Information Processing Systems (NeurIPS)*, vol. 32, 2019, pp. 8024–8035.

[7] A. Kalervo, J. Ylioinas, M. Häikiö, A. Karhu, and J. Kannala, "CubiCasa5K dataset," Zenodo,
2019. [Online]. Available: https://doi.org/10.5281/zenodo.2613548

[8] F. Milletari, N. Navab, and S.-A. Ahmadi, "V-Net: Fully convolutional neural networks for
volumetric medical image segmentation," in *Proc. Int. Conf. 3D Vision (3DV)*, 2016, pp. 565–571.

[9] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. Int. Conf.
Learning Representations (ICLR)*, 2019.
""")


def build(path: Path):
    nb = nbf.v4.new_notebook()
    nb.cells = CELLS
    nb.metadata = {
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
    }
    nbf.validate(nb)
    nbf.write(nb, path)
    return path


if __name__ == "__main__":
    for module, (defined, written) in WRITTEN_OUT.items():
        if defined - written:   # the notebook must show every part of the code it writes out
            raise SystemExit(f"floorplan_seg/{module}.py: not in the notebook: {sorted(defined - written)}")
    out = build(Path(__file__).resolve().parents[1] / "FloorPlan_Segmentation_DL.ipynb")
    print("wrote", out, f"({len(CELLS)} cells)")
