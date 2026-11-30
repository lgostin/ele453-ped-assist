# Model 3 deployment handoff (2026-11-30, branch `feat/hazards-foundation`)

Frozen selection: `results/hazards/phase4_final/frozen_manifest.yaml`. Held-out results:
`results/hazards/phase4_final/README.md`. **Stopped at the runtime integration checkpoint**: nothing below is wired
into `ped_assist/`, the runtime weights and configs are unchanged, nothing was pushed or merged. The next phase is
coordinated with Lola and the spatial perception owner.

Held-out results in brief: 3A E7 mAP50-95 0.425 on GuideCaneOD test (3A v1 0.401, E1 0.375; same order on the
leakage-reduced subset), but two_wheeler regresses against v1 (0.323 vs 0.378) and dog stays below COCO yolov8n.
3B E3 and E4 are within each other's uncertainty on IndianFootpath (high-severity recall 34 / 42 vs 35 / 42); E3
localises better (HRP4K area precision 0.47 vs 0.31), E4 has higher recall and fewer false detections on undamaged
road images. No verified-negative test set exists for the sidewalk false-detection rate.

## 1. Weights

Files are git-ignored copies in `artifacts/weights/model3/` (yolov8n, 3.0 M parameters, float16 EMA weights).

| id | role | input | sha256 | bytes |
|---|---|---|---|---|
| `model3a_e7_960.pt` | 3A obstacles, **selected** | 960 | `6c5b4431…` | 6,550,826 |
| `model3a_e1_640.pt` | 3A obstacles, lower-compute alternative | 640 | `7086d41d…` | 6,505,962 |
| `model3b_e3_epoch70.pt` | 3B surface damage, **selected** | 640 | `f30719b5…` | 6,503,072 |
| `model3b_e4_epoch30.pt` | 3B surface damage, alternative | 640 | `eda4f16f…` | 6,497,952 |

Full checksums and the source checkpoints are in the manifest. The 3B files were stripped of optimizer state; their
tensors are bit-identical to the evaluated checkpoints. The unified E5 model is not for deployment.

## 2. Classes

- **3A** (`hazards_3a` v1, ids 0–11): person, two_wheeler, vehicle, dog, pole, bollard, cone_barrel, barrier,
  stairs, trash_bin, fire_hydrant, tree. Not detected (background in training): tactile paving, crosswalks, traffic
  lights, signs, and every object outside these 12 classes (benches, curbs, boxes, fallen objects).
- **3B** (`hazards_3b` v1, id 0): surface_damage = potholes and broken pavement. Ordinary cracks are background by
  ontology decision, not because they cannot matter to a pedestrian.
- A missed detection is never evidence of a free path; no phrase may imply one (`alerts/phrases.py`).

## 3. Pre- and post-processing (Ultralytics 8.4.220, as evaluated)

1. Frame: BGR uint8 at native resolution, in the orientation the spatial step receives (rotate portrait frames
   before detection, or map the boxes; the two must agree).
2. Letterbox: scale $g = s / \max(W, H)$ with $s$ the input size (960 for 3A E7, 640 otherwise), $W, H$ the frame
   width and height; resize to $(\mathrm{round}(gW), \mathrm{round}(gH))$ bilinearly and pad equally on both sides
   with grey 114 to the model input (a multiple of 32 in PyTorch; the fixed export shape on Core ML).
3. Tensor: BGR → RGB, HWC → CHW, values / 255.
4. Network, then confidence filter and class-aware NMS, at most 300 boxes:

   | model | conf | NMS IoU | why |
   |---|---|---|---|
   | 3A (E7, E1) | 0.25 | 0.7 | every 3A operating-point metric was computed with these |
   | 3B (E3, E4) | 0.25 | 0.5 | the 3B region metrics used Ultralytics predict defaults |

   Not tuned on test. The runtime adapter (`perception/detectors.py`) currently passes no `iou` (so 0.5) and its
   hazard models use conf 0.35: integration must set both per model (config change, team decision).
5. Box back to the original frame: with $p_x, p_y$ the left and top padding, a model-input coordinate $(x', y')$
   maps to $x = (x' - p_x)/g$, $y = (y' - p_y)/g$, clipped to $[0, W] \times [0, H]$. Ultralytics' `Results.boxes.xyxy`
   already does this. The Core ML export returns `coordinates` as centre-x, centre-y, width, height normalised by the
   model input size: multiply by the input width / height first, then apply the same mapping.

## 4. Inference frequency (recommendation; scheduling is a team decision)

- 3A: every processed frame (ADR 0004: Model 3 always runs).
- 3B: every third processed frame. Surface damage is static; with 3B on every third frame the spatial prototype kept
  92 % continuity during misses and the mean first-report delay rose from 0.10 s to 0.18 s (synthetic, ADR 0008 §6).
  Frames where 3B did not run are passed as `None`, never as an empty list.

## 5. Desktop latency (not iPhone performance)

Batch 1, RTX 5080 / Ryzen 9 9950X3D, 200 GuideCaneOD val frames at native resolution, pre-processing + inference + NMS
(`results/hazards/phase4_campaign/README.md` §6):

| model | GPU mean / p95 ms | CPU mean / p95 ms |
|---|---|---|
| 3A E7 @960 | 6.51 / 7.87 | 17.36 / 23.69 |
| 3A E1 @640 | 5.42 / 6.45 | 10.36 / 12.12 |
| 3B @640 (measured with E4; E3 is the same network) | 4.83 / 5.54 | 10.07 / 13.53 |

Desktop numbers do not establish iPhone latency, energy or thermal behaviour. Keep both 3A configurations (E7 @960,
E1 @640) for on-device benchmarking, and decide between them on the device.

## 6. Core ML export

- Export on macOS or Linux (Ultralytics refuses Core ML export on Windows), Ultralytics 8.4.220, `coremltools>=9.0`,
  `numpy<=2.3.5`:
  `yolo export model=model3a_e7_960.pt format=coreml imgsz=960 nms=True conf=0.25 iou=0.7` (E1: `imgsz=640`);
  `yolo export model=model3b_e3_epoch70.pt format=coreml imgsz=640 nms=True conf=0.25 iou=0.5`.
  `nms=True` appends Apple's per-class NMS (outputs `confidence` N × classes, `coordinates` N × 4) and stores the
  weights as float16. INT8 quantisation was not evaluated.
- The input is a fixed-size RGB image. The models were evaluated on letterboxed square-capable inputs; a
  rectangular export matching the camera (for example 720 × 960 portrait padded to 736 × 960) would save about 23 %
  of the compute at 960 but was **not evaluated**: re-run `val_3a.py` on GuideCaneOD val at that shape first.
- Do the letterbox explicitly before the model rather than relying on Vision's crop-and-scale option, so the
  preprocessing stays the one evaluated.
- Parity check before any device measurement: run the exported and the PyTorch model on the 200 latency frames
  (`results/hazards/phase4_campaign/latency/frames.txt`) and compare matched boxes and confidences.

## 7. Compatibility with the spatial perception subsystem (`feat/spatial-perception`, ADR 0008)

- It reads only class names. The 12 3A names and `surface_damage` match `models/hazards/spatial/classes.py`
  unchanged: surface_damage is "flat" (box bottom = near edge, box top = far edge), bollard / cone_barrel share an
  association group, and person / two_wheeler / vehicle / dog are mobile.
- Detections go in as `Detection(cls, conf, xyxy in original-frame pixels, model)` per source, keyed `"3a"` and
  `"3b"`, with `(detections, t_det)` when a result belongs to an earlier frame.
- 3B boxes are too large (val: 0.34 of the IndianFootpath image area predicted vs 0.14 labelled), so a flat object's
  far edge (box top) overstates its extent; distances from the near edge are less affected.
- 3A at 960 finds more small and thin objects (poles, bollards, cones), which are the objects whose footprint the
  spatial step estimates least reliably; association across the bollard / cone_barrel group remains necessary.

## 8. Open for the integration phase (team decisions)

Runtime config entries for 3A / 3B (weights, imgsz, conf, NMS IoU), the scheduler's 3B period, the spatial call site
and phrases (ADR 0008 §4), and the Core ML backend owner. Integrated system evaluation has not been done.
