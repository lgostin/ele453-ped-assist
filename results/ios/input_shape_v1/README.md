# Core ML input shape for the frozen Model 3 detectors: square vs camera-shaped (deployment experiment, 2026-11-30)

**Question.** Core ML needs a fixed input size. The frozen models were validated with Ultralytics' rectangular
letterbox (padding to a multiple of 32). Should the iPhone export use a square input (3A 960 × 960, 3B 640 × 640) or
one shaped like the canonical camera frame (3:4 portrait: 3A 736 × 960, 3B 480 × 640)? Frozen weights, conf 0.25 and
NMS IoU (3A 0.7, 3B 0.5) unchanged. Not a model selection; an input-geometry experiment.

**Camera aspect verified.** The iPhone 16 Pro records 1920 × 1440 (4:3), so the canonical portrait frame is
1440 × 1920. At 960: gain 0.5, image 720 × 960, padded to a multiple of 32 = **736 × 960** (8 px each side). At 640:
gain 1/3, **480 × 640**, no padding. These are exactly Ultralytics' rectangular letterbox for such a frame, so a
camera-shaped Core ML input reproduces the evaluated preprocessing; a square input pads 120 px (3A) / 80 px (3B) per side.

## Data

| set | images | labels | use |
|---|---|---|---|
| GuideCaneOD val (3A), all | 2,259, mixed shapes (16:9, 4:3, 3:4, …) | 17,386 boxes | accuracy, square vs rectangular |
| GuideCaneOD val, 3:4 portrait subset | 341 (1020 × 1360) | 4,586 boxes | accuracy with the camera-shaped export |
| 3B val, IndianFootpath + HRP4K | 932 (6000 × 4000, 3840 × 2160, …) | 1,019 boxes | accuracy, square vs rectangular |
| 3B val, WalkScapes verified negatives | 143 (56 are 3:4 portrait) | none | false alarms |
| iPhone walk 20261130-151440, one frame every 3 s | 283 canonical frames | none | agreement on the deployment domain only |

Validation partitions only (never the frozen test partitions). Copies on the Mac under `artifacts/datasets/`
(git-ignored). Scripts: `deployment/ios/input_shape_eval.py` (labelled), `deployment/ios/verify_coreml.py` (walk).
Mac: M3 Max, macOS 27.0, PyTorch 2.11 CPU, Core ML compute units ALL (labelled runs), CPU and ALL (walk).

**Scorer.** AP50 and precision / recall at conf 0.25 come from `models/hazards/obstacles/size_ap.py` (COCO-style
greedy matching, IoU ≥ 0.5), the same for every variant. Its AP50 is not the frozen table's number: E7 torch
rectangular scores 0.6530 here, while Ultralytics' own validator on this Mac gives **0.6645 / mAP50-95 0.4092**
(frozen, CUDA: 0.6653 / 0.4093), confirming that the model behaves the same on the Mac; the gap is scorer and val
batch padding. Differences between variants are what this report uses. 95 % intervals: paired bootstrap over images
(1,000 resamples).

## Results

### Accuracy on labelled data

| model, set | variant | AP50 | P / R at 0.25 | AP50 difference (95 % CI) |
|---|---|---|---|---|
| 3A E7, all 2,259 | torch rectangular (reference) | 0.6530 | 0.636 / 0.716 | |
| | torch square | 0.6552 | 0.635 / 0.716 | +0.0022 [−0.0032, +0.0068] |
| | Core ML square | 0.6543 | 0.632 / 0.718 | +0.0014 [−0.0039, +0.0062] |
| 3A E7, 3:4 portrait 341 | torch rectangular (= 736 × 960 geometry) | 0.6329 | 0.699 / 0.615 | |
| | torch square | 0.6448 | 0.703 / 0.617 | +0.0119 [+0.0022, +0.0210] |
| | Core ML square | 0.6430 | 0.700 / 0.620 | +0.0101 [0.0000, +0.0196] |
| | **Core ML 736 × 960** | 0.6314 | 0.691 / 0.617 | −0.0015 [−0.0031, −0.0005] |
| 3B E3, IndianFootpath + HRP4K 932 | torch rectangular | 0.3269 | 0.585 / 0.304 | |
| | torch square | 0.3278 | 0.590 / 0.312 | +0.0010 [−0.0053, +0.0079] |
| | Core ML square | 0.3276 | 0.582 / 0.312 | +0.0008 [−0.0071, +0.0095] |
| 3B E3, WalkScapes negatives 143 | images with a false detection: torch rect 3, torch square 2, Core ML square 2 | | | |
| 3B E3, portrait negatives 56 | 1 image for every variant, including Core ML 480 × 640 | | | |

No 3:4 portrait 3B data with labels exists, so the 480 × 640 export has no labelled accuracy measurement (only the
walk and the 56 negatives).

### Agreement with the torch rectangular reference (boxes at conf 0.25)

| | images reporting differently | threshold crossings / boxes | mean (p95) abs Δconf |
|---|---|---|---|
| 3A val all, square (torch / Core ML) | 1,359 / 1,368 of 2,259 | 3,174 / 3,232 of ~19,600 | 0.050 (0.18) |
| 3A val portrait, square (torch / Core ML) | 257 / 255 of 341 | 711 / 717 of ~4,050 | 0.049 (0.18) |
| 3A val portrait, **Core ML 736 × 960** | **71 of 341** | **82** of ~4,050 | **0.005 (0.013)** |
| 3A walk, square (torch) | 107 of 283 | 188 of ~1,280 | 0.048 (0.18) |
| 3A walk, Core ML 736 × 960 (CPU / ALL) | 17 / 15 of 283 | 19 / 17 | 0.005 (0.013) |
| 3B val, square (torch / Core ML) | 33 / 38 of 932 | 35 / 41 of ~535 | 0.016 / 0.018 |
| 3B walk, square (torch) | 7 of 283 | 7 of 10 | 0.20 |
| 3B walk, Core ML 480 × 640 (CPU / ALL) | 1 / 2 of 283 | 1 / 2 of 10 | 0.004 / 0.009 |

A threshold crossing is a box one variant reports and the other has only below 0.25. A square input reports a
different set of boxes on most 3A images even though its AP is the same or slightly higher.

### Conversion (Core ML vs PyTorch with the same input shape, walk frames)

Class agreement 1.0 and no box without a counterpart for all four exports; mean abs Δconf 0.004–0.009, p95 ≤ 0.018,
matched IoU 0.970–0.986; threshold crossings 1.3–2.3 % of 3A boxes (17–29 of ~1,280) and 0–2 of the 5–10 3B boxes.

Against the pre-set limits (fixed on the fixtures; not changed after these results) only **E3 480 × 640 on CPU**
passes. E7 fails max abs Δconf ≤ 0.02 on both shapes and both compute units (0.35–0.74); E3 640 × 640 fails mean
IoU ≥ 0.98 (0.970–0.976, from only 5 boxes); E3 480 × 640 on ALL fails max abs Δconf (0.026). The worst E7 case
(736 × 960, frame f23784) is an NMS tie: two overlapping vehicle boxes (IoU 0.72) at 0.365 and 0.368; PyTorch keeps
one, Core ML the other, so each one's best-IoU counterpart is the other's suppressed twin. Both report the vehicle at
the same confidence. The counterpart rule, not the conversion, fails on near-duplicate boxes; the limits stay as set.

## Recommendation (provisional; for the team)

Use the **camera-shaped exports (3A 736 × 960, 3B 480 × 640)** as the deployment candidate:
1. They reproduce the preprocessing every Model 3 result was obtained with, including the spatial-perception results
   and the Python runtime, so on-device detections agree with the Python reference on 94 % of walk frames (3A) instead
   of about 62 %; a square input changes which boxes are reported on most frames.
2. Labelled accuracy gives no reason to prefer square on the full 3A val (+0.002, CI includes 0) or on 3B (+0.001).
   On the 3:4 portrait 3A subset square scores +0.012 AP50 (CI +0.002 to +0.021) with near-identical precision and
   recall at the operating point; this is one subset of one dataset and does not outweigh 1.
3. 23 % (3A) and 25 % (3B) fewer input pixels, so less compute per frame.

Not decided here: the **on-device latency, throughput, memory and thermal comparison** has not been run (needs the
iPhone; `PedAssist` has a benchmark mode for it). If the camera-shaped models are not faster on the Neural Engine, or
the team weighs the portrait-subset AP gain more, square remains valid: its accuracy is not worse. Camera-shaped exports
only fit 3:4 frames; another camera format needs its own export.

Files: `3a_e7_val_all.json`, `3a_e7_val_portrait_3x4.json`, `3b_e3_val_footpath_hrp4k.json`,
`3b_e3_val_walkscapes_negatives*.json`, `walk/verify_*.json`.
