# Model 3A v1: 12-class obstacle detector trained on GuideCaneOD

First conventional supervised baseline for 3A. Only GuideCaneOD is used. ROD is not merged: its labels are
`present_only`, so plain training would teach its unlabelled people and cars as background, and the agreed plan
defers per-class loss masking. ROD and its audit stay available for a later supplementary experiment.

## 1. Classes (ontology `hazards_3a` v1, `configs/datasets/ontology.yaml`)

| id | class | GuideCaneOD source class | notes |
|---|---|---|---|
| 0 | person | person | riders labelled as person as well as the two-wheeler |
| 1 | two_wheeler | bike_moto | bicycles, motorbikes, e-trikes |
| 2 | vehicle | vehicle | cars, vans, buses, trucks |
| 3 | dog | dog | |
| 4 | pole | pole | all pole types (sign, signal, lamp, utility) |
| 5 | bollard | short_post | bollards, chained posts, a few sign stands |
| 6 | cone_barrel | roadblock | see below |
| 7 | barrier | barrier | pedestrian railings and fences |
| 8 | stairs | stairs | whole outdoor flights |
| 9 | trash_bin | trash_bin | |
| 10 | fire_hydrant | hydrant | |
| 11 | tree | tree | trunks and whole trees |

**`roadblock` → `cone_barrel` is compatible, but the name is narrower than the data.** In 48 sampled crops, about
half are traffic cones, most of the rest are flexible delineator posts (red/white or yellow/black), and 1–2 are
barrels or water barriers. All are portable traffic devices that block or channel a path, so one class is
sound. The definition in `ontology.yaml` now says so. Delineator posts look like bollards, so expect
`cone_barrel` ↔ `bollard` confusion. A rename such as `traffic_device` is cosmetic and can wait for the team.

**Excluded GuideCaneOD classes** (boxes dropped, 24,548 in total): `blind_road` 12,321 (tactile paving: guidance,
not an obstacle), `crosswalk` 5,712 (Model 1), `red_light` 1,902 and `green_light` 1,623 (Model 2), `sign` 2,990
(the pole carrying it is labelled). Consequence: GuideCaneOD is exhaustive for its 17 classes, so these objects now
count as background. That is correct for a 3A detector, but the model is trained *not* to fire on tactile paving,
crosswalks, lights and signs. Objects outside the 17 classes (benches, curbs, fallen objects, potholes, boxes on the
ground) were never labelled and are background too: **3A v1 cannot report them, and a missed detection is not
evidence of a free path.** The five ROD-only candidates (bench, chair, plant pot, electrical box, bicycle rack)
are excluded.

## 2. Prepared dataset (`<data root>/prepared/hazards_3a/yolo_v1`)

Built by `data/preparation/prepare_hazards_3a.py` from the Phase 2A audit. All 15,237 images are hard links to
the originals; labels are rewritten. Verification re-read every prepared label: 15,237 images, 112,174 boxes,
**0 problems** (pairing, class ids 0–11, coordinates in [0, 1], hard link to the original). The official split is
kept (GuideCaneOD's group-based split; no cross-split pixel duplicates in Phase 2A). 1 exact duplicate box removed.
`data.yaml` sha256 `39911a55…`, `manifest_images.csv` sha256 `0270eb24…`.

| split | images | negatives (no target box) | boxes |
|---|---|---|---|
| train | 10,684 | 305 | 77,147 |
| val | 2,259 | 177 | 17,386 |
| test | 2,294 | 82 | 17,641 |

| class | train boxes | val | test | train images | median short side at 640 px |
|---|---|---|---|---|---|
| vehicle | 16,035 | 3,510 | 3,441 | 5,256 | 33.0 |
| pole | 14,922 | 3,174 | 3,169 | 5,512 | 13.5 |
| person | 14,667 | 3,132 | 3,179 | 4,436 | 22.5 |
| tree | 9,774 | 2,210 | 2,285 | 4,010 | 17.5 |
| two_wheeler | 5,521 | 1,395 | 1,268 | 2,159 | 31.4 |
| cone_barrel | 5,502 | 1,267 | 1,845 | 1,719 | 16.6 |
| bollard | 3,555 | 1,236 | 936 | 1,144 | 8.2 |
| barrier | 2,912 | 622 | 619 | 1,294 | 45.7 |
| trash_bin | 1,992 | 422 | 422 | 1,530 | 40.9 |
| fire_hydrant | 952 | 202 | 197 | 916 | 43.0 |
| dog | 715 | 116 | 179 | 615 | 121.2 |
| stairs | 600 | 100 | 101 | 508 | 78.7 |

Imbalance: vehicle / stairs = 26.7× in train boxes. Val bollards are concentrated: 1,236 boxes in 85 images.
Files: `prepared_stats.json`, `class_mapping.csv` (source class → target, boxes per split).

**Evaluation limitation.** GuideCaneOD's release does not ship its split-group manifest (45 metadata files listed
in its checksums are absent). Pixel deduplication found no cross-split copies, but that does not prove scene-level
independence, and the Phase 2B cross-dataset check shows it fails in part. GuideCaneOD contains 1,078 PTL photos
(745 train / 62 val / 271 test). PTL's file names give the shot order, and 28 of those val images and 73 of those
test images have a train shot of the same crossing within 2 frames. `guidecane_ptl_overlap.csv` lists them (column
`train_shot_within_2`); report final val/test scores with and without them. Other GuideCaneOD sources have no
revealing names, so treat val/test scores as optimistic for unseen streets.

## 3. Training run `3a_guidecane_v1`

```powershell
python models/hazards/obstacles/train_3a.py      # all defaults below
```

COCO yolov8n start (sha256 `f59b3d83…`), imgsz 640, epochs 100, patience 15, batch 32, AMP, `cache=ram`,
8 workers, seed 42, `deterministic=True`, checkpoint every 5 epochs, device 0. Ultralytics 8.4.220 chose the
optimizer automatically (`optimizer=auto` → MuSGD, lr0 0.01, momentum 0.9); other hyperparameters are
Ultralytics defaults (mosaic 1.0 closed for the last 10 epochs, fliplr 0.5, HSV and scale augmentation).
Model selection uses val only; the test split was not evaluated. Smoke test: `results/hazards/train_3a_smoke/`.

Ran 2026-11-29 11:28–12:20 in tmux session `m3a_train`; weights in `artifacts/runs/hazards/3a_guidecane_v1/weights/`
(`best.pt`, `last.pt`, `epoch{0,5,10,…}.pt`), log `artifacts/runs/hazards/3a_guidecane_v1.log`.

## 4. Results (validation split only)

100 epochs completed in 0.87 h (median 29.5 s per epoch, including validation; early stopping did not trigger).
Peak GPU memory 6.9 GB (nvidia-smi); system RAM never fell below 40 GB free (94 GB total, CPU audit running
alongside). Best checkpoint: epoch 90, `best.pt` sha256 `a751b7d2…` (`weights.yaml`).

| val mAP50 by epoch | 10 | 25 | 50 | 75 | 90 (best) | 100 |
|---|---|---|---|---|---|---|
| mAP50 | 0.469 | 0.559 | 0.608 | 0.617 | 0.627 | 0.621 |
| mAP50-95 | 0.252 | 0.316 | 0.360 | 0.371 | 0.375 | 0.372 |

`best.pt` re-validated with `val_3a.py` (`metrics_val.json`, `metrics_val_clean.json`):

| | images | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| val | 2,259 | 0.720 | 0.572 | 0.628 | 0.376 |
| val without the 28 PTL images next to a train shot | 2,231 | 0.719 | 0.570 | 0.627 | 0.375 |

| class | AP50 | AP50-95 | | class | AP50 | AP50-95 |
|---|---|---|---|---|---|---|
| person | 0.673 | 0.403 | | bollard | 0.716 | 0.399 |
| two_wheeler | 0.569 | 0.305 | | cone_barrel | 0.687 | 0.385 |
| vehicle | 0.712 | 0.460 | | barrier | 0.603 | 0.348 |
| dog | 0.559 | 0.392 | | stairs | 0.560 | 0.291 |
| pole | 0.610 | 0.351 | | trash_bin | 0.604 | 0.427 |
| fire_hydrant | 0.625 | 0.430 | | tree | 0.619 | 0.326 |

Reading the numbers:

- mAP50 is the mean over classes of the area under the precision–recall curve when a detection counts only if
  its box overlaps a labelled box with $	ext{IoU} \ge 0.5$; mAP50-95 averages that over IoU thresholds
  0.50, 0.55, …, 0.95, so it also rewards tight boxes.
- Removing the PTL-adjacent images changes mAP50-95 by 0.001: those 28 images do not inflate the val score. That
  does not clear the rest of the split (section 2).
- Recall (0.57) is the weak side. Objects are small (bollards 8 px, poles 13 px median at 640), so a larger input
  size or tiling is the first thing to try. Stairs (508 training images) and two-wheelers are weakest.
- Accuracy kept rising slowly until epoch 90; a longer schedule would add little.
- No test-split number is reported. The test split is kept for the final evaluation (`val_3a.py --split test`,
  once, with and without `guidecane_ptl_overlap.csv`).

Not done yet: comparing person / vehicle / two-wheeler / dog / hydrant against the frozen COCO yolov8n on the same
val images (to check that fine-tuning did not lose COCO behaviour), and a decision on replacing the runtime's COCO
weights (shared runtime: needs team agreement).

Files: `results.csv` (per-epoch metrics), `run_info.json`, `weights.yaml`, `metrics_val*.json`,
`prepared_stats.json`, `class_mapping.csv`, `guidecane_ptl_overlap.csv`.
