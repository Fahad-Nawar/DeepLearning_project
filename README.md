# FloorPlan_Segmentation_DL: floor-plan segmentation with U-Net (ARTI 402 Deep Learning project)

This project trains U-Net models that turn a raster floor plan into walls, doors, windows and
rooms, and converts the prediction into a vector floor plan (wall segments, openings and room
polygons).

Team: Wesam Jaber Mohammed Almalki, Faris Mohammed Saeed Alshahrani, Ahmed Mohammed Ibrahim
Albouainain, Fawaz Mohammed Saeed Alshahrani, Mohammed Talal Hussain Altowairqi, Fahad Nawar
Mohammed Alotaibi.

The experiment compares three configurations of the same network on CubiCasa5K:

| configuration | encoder initialization | attention gates | course topic |
|---|---|---|---|
| `scratch` | random | no | CNNs (baseline) |
| `pretrained` | ImageNet | no | transfer learning |
| `attention` | ImageNet | yes | attention mechanisms |

Performance targets, set before training:

| target | metric |
|---|---|
| wall F1 ≥ 0.80 | `metrics.boundary_f1` (2-pixel tolerance) |
| room F1 ≥ 0.75 | `metrics.instance_f1` (rooms matched at IoU ≥ 0.5) |

The notebook follows the outline of the course report (IEEE style): Abstract and Index Terms,
I. Introduction, II. Goals and Objectives, III. Data Acquisition and Preprocessing, IV. Model
Development and Training, V. Evaluation and Analysis, VI. Conclusion and Future Work, References.
Figures and tables are numbered with IEEE captions (Fig. 1, TABLE I).

## Run it on Google Colab (recommended)

Training needs a GPU. On a CPU one epoch of the full data takes hours.

1. On this computer, build the bundle:
   ```
   python scripts/make_colab_bundle.py
   ```
2. In Google Drive, create the folder `MyDrive/FloorPlan_Segmentation_DL/` and upload `colab_bundle.zip` into it.
   Optionally also upload `cubicasa5k_prepared.zip` (0.7 GB, see "Data size" below): then Colab
   downloads nothing from Zenodo.
3. Upload `FloorPlan_Segmentation_DL.ipynb` to Colab (File → Upload notebook) and choose
   Runtime → Change runtime type → T4 GPU.
4. Run all cells (Runtime → Run all) and allow access to Drive when asked.
   * If `cubicasa5k_prepared.zip` is in the Drive folder, the data is restored in a few minutes.
     Otherwise the first run downloads CubiCasa5K (5.5 GB) from Zenodo to the Colab machine
     (over Google's connection, not yours), prepares it in about 30 minutes, and saves
     `cubicasa5k_prepared.zip` to Drive so later sessions restore it.
   * Each configuration trains for 20 epochs. The log prints the time per epoch, so you can see
     the total early.
   * Checkpoints are written to Drive after every epoch. If Colab disconnects or the GPU quota
     runs out, open the notebook again and run all cells. Finished models are skipped and the
     interrupted one resumes.
5. Results are saved to `MyDrive/FloorPlan_Segmentation_DL/results/resnet34_final/` (the folder name
   is the encoder plus the `RUN` name in the configuration cell; models go to `runs/resnet34_final/`).
   Change `RUN` to train again from scratch; keep it to continue an interrupted run:
   * `comparison.csv`: test metrics of each configuration and whether the two targets are met;
   * `paired_tests.csv`: floor-by-floor comparisons with bootstrap intervals and Wilcoxon p-values;
   * `figures/`: data, augmentation, training curves, test comparison, predictions, attention
     maps and the vector layout, for the report and the slides;
   * `<configuration>/metrics.json` and `per_image.csv`.

Drive needs about 2 GB free: the prepared data (0.7 GB), plus three checkpoints of about 100 MB
and three resume files of about 300 MB.

To check the notebook quickly before the long run, set `QUICK = True` in the configuration cell.
It uses a handful of floors and one epoch, and finishes in a few minutes; its numbers mean nothing.

### Data size

The Zenodo archive is 5.5 GB, but half of it is full-resolution page images
(`F*_original.png`, 2.8 GB) that this project never uses. After preparation (crop, half
resolution, images stored as lossless WebP) the whole dataset is 0.7 GB with identical pixels.
To pack data you already prepared on this computer:

```
python scripts/pack_prepared.py --data data/processed --out cubicasa5k_prepared.zip
```

## Run it locally

```
pip install -r requirements.txt
python scripts/prepare_data.py --root ../cubicasa5k/cubicasa5k --out data/processed
python scripts/train.py --data data/processed --out runs/pretrained --model pretrained
python scripts/evaluate.py --data data/processed --checkpoint runs/pretrained/best.pt --out results/pretrained
python scripts/predict.py --checkpoint runs/pretrained/best.pt --input my_plan.png --out predictions
python -m pytest -q tests
```

`scripts/predict.py` accepts PNG, JPG and PDF (PDF needs `pymupdf`). It writes
`<name>_layout.json` and `<name>_overlay.png`. Pass `--m-per-px` once the scale is known.

## Project structure

```
floorplan_seg/
  svg_labels.py   parse CubiCasa5K SVG annotations, draw class and room-instance masks
  prepare.py      crop, downscale and write every floor (WebP images); index.csv; pack for Drive
  data.py         PyTorch dataset, augmentation, class weights
  models.py       ResNet U-Net, attention gates, Dice + cross-entropy loss
  train.py        training loop with resume, validation, checkpoint loading
  inference.py    tiled whole-floor prediction
  metrics.py      IoU, wall boundary F1, room instance F1, door/window F1
  vectorize.py    mask -> walls, doors, windows, room polygons; scale suggestion
  viz.py          colours and overlays
scripts/          prepare_data, pack_prepared, train, evaluate, predict, build_notebook, make_colab_bundle
tests/            unit tests (pytest), including a small training and resume run
FloorPlan_Segmentation_DL.ipynb   the course notebook (generated by scripts/build_notebook.py)
```

The notebook writes out the dataset, augmentation, model, loss, tiled prediction and training
code in its own cells instead of importing it. `scripts/build_notebook.py` copies that code from
`data.py`, `models.py`, `inference.py` and `train.py` when it builds the notebook, so the notebook,
the tests and the command-line scripts run the same code. The notebook still imports data
preparation, metrics, vectorization and plotting helpers from `colab_bundle.zip`.

To change the notebook, edit `scripts/build_notebook.py` (or the package code it copies), run it
again, and rebuild the bundle.

## Method in short

* **Labels.** SVG polygons are drawn as rooms → walls and columns → windows → doors. Outdoor
  areas, car ports and "open to below" spaces count as background. Each floor is cropped to its
  annotated area plus a 32-pixel margin and downscaled by 0.5.
* **Splits.** The official CubiCasa5K train, val and test lists (by house): 5,122, 491 and 503
  floors. The 50 basement floors (SVG group `Floorplan Basement-1`) have no floor number, share
  the page image of Floor-1, and are not used.
* **Training.** 512 × 512 random crops with rotations, flips, grayscale, contrast and blur.
  The loss is weighted cross-entropy plus soft Dice. AdamW uses a lower learning rate for a
  pretrained encoder, with warm-up then cosine decay and mixed precision. The kept epoch is the
  one with the best mean of wall F1 and room F1 on 120 validation floors.
* **Evaluation.** Whole test floors are predicted in overlapping 1024-pixel tiles.

## Limitations

* CubiCasa5K contains Finnish homes. Plans from other countries and building types follow other
  drawing conventions, so the test score holds for CubiCasa5K only.
* There is no metric scale in the data. The door-width rule (0.9 m) only proposes a scale, and
  the user must confirm it.
* Each configuration is trained once with one seed.

## Data license and citation

CubiCasa5K is released for non-commercial use: CC BY-NC 4.0 in the GitHub repository, and
CC BY-NC-SA 4.0 on the Zenodo record. Models trained on it may be used for coursework and
research, but not in a commercial product. Do not redistribute the images.

> A. Kalervo, J. Ylioinas, M. Häikiö, A. Karhu, and J. Kannala, "CubiCasa5K: A dataset and an
> improved multi-task model for floorplan image analysis," in *Proc. Scandinavian Conf. Image
> Analysis (SCIA)*, LNCS, vol. 11482, Springer, 2019, pp. 28–40, arXiv:1904.01920.
> Data: https://doi.org/10.5281/zenodo.2613548 (also mirrored on Kaggle:
> https://www.kaggle.com/datasets/qmarva/cubicasa5k)
#   D e e p L e a r n i n g _ p r o j e c t -  
 