# Model 2 v1: YOLOv8n, 640 px, 9 classes, per-source class-loss masking

Trained 2026-11-29 on an RTX 5060 Ti: `python models/signals/train.py` (COCO-pretrained `yolov8n.pt`,
`imgsz=640, batch=32, epochs=150, patience=30, fliplr=0`; exact arguments in `args.yaml`). Early-stopped at
epoch 75, best epoch 45, 16 min. 3.1 M parameters, 8.6 GFLOPs, 0.8 ms/image inference on the GPU.
Weights: `weights.yaml`.

Data: `prepared/signals_aps_v1` (`models/signals/build_dataset.py`) = Daniel's `traffic_signals/yolo_v1`
(stats identical to `data/manifests/`) + baseline pushbutton crops as `aps_button`.

## 1. Box metrics per source (`evaluate.py`)

Only the classes a source labels are scored, because an unlabelled class has no ground truth there.
AP50 is the area under the precision–recall curve when a detection counts as correct at IoU $\ge 0.5$;
precision $P = \frac{TP}{TP+FP}$, recall $R = \frac{TP}{TP+FN}$ (confidence threshold chosen by Ultralytics).

| Source (split) | Class | P | R | AP50 |
|---|---|---|---|---|
| Roboflow ped-light (test, 119 images) | ped_go | 0.878 | 0.754 | **0.843** |
| | ped_stop | 0.859 | 0.655 | **0.739** |
| Pushbutton crops (test, 101 images) | aps_button | 0.770 | 0.757 | **0.691** |
| TLoNY, New York (val, 23 images; no test split) | ped_go / ped_stop / ped_unknown | 1.0 / 0.41 / 0.52 | 0.00 / 0.07 / 0.06 | 0.006 / 0.127 / 0.102 |
| | veh_red / veh_green / veh_unknown | 0.35 / 0.39 / 0.35 | 0.21 / 0.17 / 0.24 | 0.231 / 0.174 / 0.251 |

- **Pushbutton AP50 0.691** on the same 101 test photos as the baseline (0.598 at 320 px).
- **TLoNY is not solved**: 151 NYC photos with tiny signals (median ≈ 6 px at 640). This is the
  two-stage / higher-resolution problem in `DATASET_REPORT.md` §10, and the main US-signal gap (§9).

## 2. PTL, Shanghai, image level (never trained on)

Each photo's most confident `ped_go` / `ped_stop` box with confidence ≥ 0.40 is the answer; no box =
"unknown". Truth: red → stop; green, countdown green → go; none → no light (countdown blank skipped).
Unsafe-GO = "go" answered when the truth is stop or no light.

| Set | Photos | Answered correctly (of answered) | Reject ("unknown") | Unsafe-GO |
|---|---|---|---|---|
| All test | 609 | 71 / 71 (100%) | 87.2% | 1 / 280 (0.36%) |
| Clean test | 462 | 54 / 54 (100%) | 86.8% | 1 / 241 (0.41%) |

Red truth answered "go": **0 / 226** (baseline Model B at 320: 7 / 226). The one unsafe-GO is a "no light"
photo. The model is very **conservative** on PTL: PTL lights are small and far, and the Roboflow training
lamps are close-ups, so most photos get no confident box. Safe direction, low coverage; lowering the
threshold or the two-stage design would raise coverage and must be re-checked for unsafe-GO.

Files: `args.yaml`, `results.csv` (per epoch), `results.png`, `BoxPR_curve.png`,
`confusion_matrix_normalized.png`, `val_batch0_*` (labels vs predictions), `eval_metrics.json`.
Ultralytics' own validation numbers in `results.csv` count correct detections of classes a source does not
label as false positives, so they understate the model; use section 1.
