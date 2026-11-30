# Size and capacity sweep on the v2 data (rounds 3-4, 2026-11-29/30)

Same data as Model 1 v2 (`seg_v2`) and Model 2 v2 (`signals_aps_v2`), same trainers; only input size, epochs
and (Model 2) network width changed. Baselines: `results/context/lraspp_mbv3_all_384_v2`,
`results/signals/yolov8n_640_masked_v2`. Reproduce: `scripts/windows/run_round3.bat`, `run_round4.bat`.

## Model 2: signals + APS pushbutton (masked YOLOv8)

Per-source mAP50 on the v2 test lists; PTL = image-level GO/STOP on unseen PTL photos (conf 0.40).
GFLOPs from the Ultralytics model summary at 640 px, scaled by (size/640)^2 for 832 px.

| | n 640 (v2) | s 640 | n 832 | s 832 |
|---|---|---|---|---|
| Parameters | 3.0 M | 11.1 M | 3.0 M | 11.1 M |
| GFLOPs | 8.2 | 28.7 | ~13.9 | ~48.5 |
| Best epoch / val mAP50 | 96 / 0.476 | 108 / 0.520 | 97 / 0.523 | 90 / **0.558** |
| Roboflow ped-light | 0.792 | 0.793 | 0.794 | **0.817** |
| TLoNY (NYC, tiny boxes) | 0.183 | 0.268 | 0.291 | **0.319** |
| imagelable-a (go/stop/countdown) | 0.896 | 0.911 | 0.893 | **0.925** |
| countdown AP50 | 0.860 | 0.882 | 0.872 | **0.921** |
| UCI | 1.000 | 1.000 | 1.000 | 1.000 |
| Close-up pushbuttons (baseline) | 0.705 | **0.759** | 0.706 | 0.705 |
| Pole pushbuttons (Combined Proj, 29 img) | 0.636 | **0.799** | 0.705 | 0.633 |
| PTL accuracy on lit / reject | 95.5 % / 4.1 % | **96.8 % / 2.9 %** | 95.9 % / 4.0 % | 96.6 % / 3.2 % |
| PTL unsafe GO all / clean | 1/280 / 0/241 | 1/280 / 0/241 | 1/280 / 0/241 | 1/280 / 0/241 |

- Larger input helps the tiny, far signals (TLoNY); the wider network helps everything at 640 px.
- s 832 is the best signal detector, but its pushbutton scores fall back to the n 640 level (the 29-image pole
  test set is noisy; the baseline crop test has 101 images).
- s 640 is the best all-round model (pushbuttons + PTL decision) at 3.5x the compute of n 640.

## Model 1: crosswalk segmentation (LR-ASPP MobileNetV3, 3.2 M parameters)

| | 384 (v2) | 512 | 640 |
|---|---|---|---|
| Epochs / best | 40 / 28 | 60 / 38 | 60 / 52 |
| Pixel IoU, seg_v2 test pooled | **0.861** | 0.856 | 0.858 |
| Pixel IoU WalkScapes / FPV | 0.777 / 0.901 | 0.773 / 0.881 | **0.800 / 0.913** |
| Presence @0.005 WalkScapes recall / spec | 0.633 / **0.987** | 0.667 / 0.975 | **0.683** / 0.975 |
| Presence @0.005 CeyMo recall / spec | 0.447 / **0.984** | 0.504 / 0.978 | **0.610** / 0.904 |
| Presence PTL recall | 0.988 | **0.992** | 0.988 |
| Latency desktop CPU, batch 1 | **16.8 ms** | 27.7 ms | 36.7 ms |

- Larger input finds more small or distant crosswalks; at 640 px CeyMo false alarms rise (specificity 0.90).
- Pedestrian-view accuracy is high at every size; cost grows with the square of the input side.

## Deployment note (Coral Edge TPU)

Edge TPU latency was not measured here (needs int8 export and the device). Compute scales with GFLOPs above;
larger inputs also raise activation memory, which can push parts of the graph off the TPU. Weights and
checksums of all sweep runs: `weights.yaml`.
