# Model 2 v2: signals + APS pushbutton, masked YOLOv8n 640 (more data)

Same model and trainer as v1 (`results/signals/yolov8n_640_masked`): COCO-pretrained YOLOv8n, 640 px,
per-source class-loss masking, fliplr 0. Only the data changed. Trained 2026-11-29 on the desktop GPU.
Early stopping at epoch 126; best epoch 96 (val mAP50 0.476 on the v2 validation set, not comparable to v1's).

## What was added

| Source | Train / val / test images | Maps to | Notes |
|---|---|---|---|
| UCI "Pedestrian Signals" v10 (Roboflow, CC BY 4.0) | 1287 / 230 / 51 | ped_go, ped_stop (US) | Train split is Roboflow-augmented; copies grouped by source stem. 276 train/val images whose group touches test dropped. |
| imagelable-a "pedestrian traffic lights" v16 (Roboflow, CC BY 4.0) | 1526 / 277 / 332 | ped_go, ped_stop, **ped_countdown** | ~3150 images are PTL photos. 802 copies of PTL val/test photos excluded (leak group or original file name). Video frames grouped by minute. |
| "Combined Proj" v2 (Roboflow, CC BY 4.0) | 143 / 48 / 29 | aps_button only | Only images with >= 1 "6 button" box; pole-mounted buttons, small and distant. |

Training images: 2728 (v1) -> 5684 (v2). Mappings and crop-sheet checks: `configs/datasets/ontology.yaml`.
The imagelable-a `yellow` class is the lit amber countdown panel (figure lamp dark), so `ped_countdown` now
has boxes (127 train). Full counts: `data/manifests/prepared/traffic_signals/stats_v2.json`.

## Results: v2 vs v1, both evaluated on the v2 view

Per-source mAP50 (each source scored only on the classes it annotates):

| Test set | v1 | v2 |
|---|---|---|
| Roboflow ped-light (test) | 0.791 (go 0.843 / stop 0.739) | 0.792 (go 0.825 / stop 0.760) |
| Baseline pushbutton crops (test) | 0.692 | 0.705 |
| TLoNY (val, NYC dashcam, tiny boxes) | 0.149 | 0.183 |
| UCI US signals (test, 51 images) | 0.373 | **1.000** |
| imagelable-a (test) | 0.045 | **0.896** (go 0.945 / stop 0.883 / countdown 0.860) |
| Combined Proj pole buttons (test, 29 images) | 0.000 | **0.636** |

PTL image-level GO/STOP decision (conf 0.40; no PTL labels are used for training, but imagelable-a's boxed
copies of PTL *train* photos are):

| | v1 | v2 |
|---|---|---|
| Accuracy on lit signals (all 609) | 12.8 % | **95.5 %** |
| Reject ("unknown") rate | 87.2 % | **4.1 %** |
| Accuracy when it answers | 100 % | 99.6 % |
| Unsafe GO (truth stop -> said go), all | 1/280* | 1/280 |
| Unsafe GO, clean subset (no near-duplicate in PTL train) | 1/241* | **0/241** |

*v1's 1 unsafe GO on this view is a `none` image (no lit signal) answered GO; v1's earlier report of 0/226
counted red images only. v2's single unsafe GO is one red image outside the clean subset.

## Caveats

- **PTL gain is partly domain match.** imagelable-a trains on other photos from the same PTL collection
  (same cities, cameras, signal designs). The clean subset still scores 95.3 %, but expect lower accuracy on
  unseen cities. US signals now have UCI + TLoNY, intl signals have Roboflow ped-light + imagelable-a.
- **UCI test = 1.000 on 51 images** is too good to take at face value: the set is small, and Roboflow's
  augmentation makes near-copies; grouping removes copies with the same source stem only.
- **Combined Proj test is 29 images**; the button AP has a wide confidence interval.
- TLoNY (night/dashcam, tiny boxes) remains weak; this is the US vehicle-light and far-range case.
- ped_go means the signal shows GO. It is not evidence that crossing is safe.

## Files

`eval_metrics.json` (v2), `eval_metrics_v1_on_v2view.json` (v1 on the same lists), `args.yaml`, `results.csv`,
plots. Weights: see `weights.yaml` (binary not tracked). Reproduce: `scripts/windows/run_signals_v2.bat`.
