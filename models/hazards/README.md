# Model 3: environmental perception

**Owner:** Daniel (confirmed). **Status:** 3A runs in the baseline and standalone (COCO yolov8n), benchmarked at
320–960 px; the first trained 3A (12 classes, GuideCaneOD) is `3a_guidecane_v1`, compared with COCO in `3a_vs_coco_v1`.
3B: Canny proposals concluded (not adopted); first supervised detector `3b_surface_damage_v1` (one class), not adopted yet.

## Responsibility

Always-on perception of the user's surroundings, independent of crossing context.

| Part | What | Status |
|---|---|---|
| **3A** general obstacles | YOLOv8n; baseline uses COCO weights, trained 12-class version from GuideCaneOD | baseline Model A runs today; 3A v1 trained |
| **3B** ground hazards | experimental: YOLOv8n `surface_damage` (IndianFootpath + HRP4K); segmentation is the alternative | **optional**; v1 trained, adopt only if it improves hazard alerts |
| spatial interpretation | tracking, geometry, walking-corridor estimation, optional depth | baseline in `ped_assist/tracking/` and `ped_assist/geometry/`; prototype v2 in `spatial/` (standalone, not integrated, ADR 0008 proposed) |

Model 3 remains **one logical subsystem** even if it ends up using several networks. Split this
folder into `obstacles/`, `ground/` and `spatial/` only when their implementations justify it.

| | |
|---|---|
| Agreed | always on; 3A uses a COCO-pretrained YOLO; spatial interpretation uses tracking, geometry and the walking corridor |
| Decided (2026-11-29) | 3A ontology `hazards_3a` v1 (12 classes, `configs/datasets/ontology.yaml`); first 3A trains on GuideCaneOD only at 640 px; ROD kept for a later supplementary experiment; Canny proposals not used for 3B |
| Decided (2026-11-29) | 3B v1: single-class YOLOv8n `surface_damage`, ontology `hazards_3b` v1; RDD2022 excluded until official labels are recovered |
| Open | whether the trained 3A replaces COCO weights in the runtime (and the runtime input size); 3B adoption, box vs mask output, rate or merge into 3A; shared external evaluation partition (ADR 0007); depth sensor use |

## Existing implementation to build on

- `configs/runtime/desktop.yaml`, `role: hazard`: 3A detector settings.
- `ped_assist/tracking/iou_tracker.py`: IoU tracker; a track must be seen 3 frames before it can alert.
- `ped_assist/geometry/image_zones.py`: left/ahead/right zones; distance proxy $h/H$ (box height over frame height); walking corridor.
- `ped_assist/alerts/manager.py`: hazard alerts (vehicles once per track, people only in the corridor, crowd rule).

Tracking, geometry and alerts are **shared runtime**. Agree changes to them with the team (`CONTRIBUTING.md`).

## Files

| File | What |
|---|---|
| `obstacles/inference.py` | 3A on images: pretrained YOLO through the shared `UltralyticsDetector`; weights, input size, confidence, classes and device are options |
| `obstacles/train_3a.py` | 3A (and 3B, with `--data`) training with the Ultralytics API: COCO yolov8n start, 640 px, 100 epochs, patience 15, batch 32, AMP, RAM cache, seed 42, checkpoint every 5 epochs; `--resume` |
| `experiments/compare_coco_3a.py` | frozen COCO yolov8n vs trained 3A on the shared classes (person, vehicle, two_wheeler, dog, fire_hydrant): AP, recall / precision / TP IoU at the runtime threshold |
| `ground/eval_3b.py` | 3B per source (IndianFootpath, HRP4K): Ultralytics mAP / P / R plus region-level hazard recall, share of detections on damage, false alarms |
| `ground/eval_sidewalk.py` | 3B external point-hit recall on ProjectSidewalk, per tag, with the image fraction covered as the chance level |
| `ground/proposals.py` | 3B approach 3, step 1: ground region → Gaussian → Canny → closing → components → filter → NMS → padded crops, in original-image coordinates |
| `experiments/benchmark.py` | 3A latency per stage, end-to-end and peak GPU memory at several input sizes |
| `experiments/visualize.py` | figure of every proposal stage, candidate counts, sizes and latency |
| `experiments/eval_proposals.py` | proposal recall at IoU 0.25 / 0.50 against YOLO labels (HRP4K), proposals per image, latency, failure sheet |
| `experiments/rod_leakage.py` | checks ROD's cross-split Roboflow source-stem groups with flip / rotation-aware pHash |
| `experiments/label_completeness.py` | COCO yolov8n as an independent annotator: unlabelled people, vehicles, ... per dataset |
| `spatial/classes.py` | class name -> geometric kind (upright / flat / elevated), mobile, priority weight, association group; 3A, 3B, unified and COCO names |
| `spatial/walking.py` | walking direction vs device orientation (VIO displacement, stationary hold, gyroscope fallback, unknown) and the horizon from gravity |
| `spatial/geometry.py` | horizon coordinates, pitch and yaw, ground position <-> image in the walking frame, perspective corridor |
| `spatial/observation.py` | per detection: contact state, distance and footprint (box or ground-contact profile) in camera heights, relevance, ranges over horizon and walking-direction uncertainty, far edge of flat objects |
| `spatial/horizon.py` | horizon from vanishing points (Canny, Hough, homogeneous line intersections) and its smoothing |
| `spatial/ground_region.py` | appearance-based ground region (Lab Mahalanobis, morphology, components) and non-ground blobs |
| `spatial/tracking.py` | phase-correlation motion compensation, alpha-beta prediction, re-link, time-based expiry, late-detection alignment |
| `spatial/temporal.py` | relevance hysteresis, distance prediction, time to contact, certainty with staleness, priority score |
| `spatial/depth_plane.py` | optional: RANSAC ground plane from a depth map, camera height in metres, horizon $K^{-T}n$ |
| `spatial/frame.py`, `spatial/overlay.py` | the standalone pipeline step (per-source trackers, duplicate merge, ranking, timings); diagnostic overlay |
| `spatial/synthetic.py` | synthetic 3-D street scenes with exact truth and a detector simulator (tests and evaluation only) |
| `experiments/spatial_*.py` | CPU detection cache, horizon tuning, static evaluation, camera-motion sequences, figures (v0); synthetic scenes and renderer, temporal evaluation, orientation sensitivity, real-detector sequences, demo videos (v1); robustness and long-object evaluations (v2) |

```powershell
python data/preparation/prepare_hazards_3a.py --audit-dir <data root>/reports/audit_hazards   # prepared/hazards_3a/
python models/hazards/obstacles/train_3a.py                       # -> artifacts/runs/hazards/3a_guidecane_v1/
python models/hazards/obstacles/inference.py --source <image or folder> --device 0
python models/hazards/experiments/benchmark.py --source <image folder> --device 0
python models/hazards/experiments/visualize.py --images <img> [<img> ...]
python -m pytest -q tests/models
```

Pretrained weights download to `artifacts/weights/pretrained/` (checksum in
`results/hazards/obstacles_pretrained_v0/weights.yaml`); bulk outputs go to `artifacts/hazards/`.

Results: `results/hazards/obstacles_pretrained_v0/` (3A benchmark and failure cases),
`results/hazards/ground_proposals_v0/` (proposal figures and failure modes),
`results/hazards/dataset_audit_v1/` (ROD / GuideCaneOD / HRP4K audit, leakage, proposed 3A ontology and training set),
`results/hazards/proposals_hrp4k_v1/` (edge-proposal recall on HRP4K: 2 % at IoU 0.25, not worth pursuing),
`results/hazards/train_3a_smoke/` (3-epoch pipeline check, resume test, memory and epoch time),
`results/hazards/3a_guidecane_v1/` (prepared 3A set and the first training run, validation only),
`results/hazards/ground_audit_v1/` (RDD2022 / IndianFootpath / ProjectSidewalk audit and the 3B recommendation),
`results/hazards/3a_vs_coco_v1/` (3A vs COCO, 640 vs 960 px, latency, compute and export paths),
`results/hazards/3b_surface_damage_v1/` (3B data preparation, training and per-source evaluation),
`results/hazards/spatial_v0/` (spatial perception prototype: algorithms, WalkScapes / IndianFootpath / camera-motion results, latency, limitations).
`results/hazards/spatial_v1/` (standalone pipeline: persistence, scheduling, uncertainty, temporal and sensitivity evaluation, demo).
`results/hazards/spatial_v2/` (robustness: walking direction, long objects, class flips, persistence, announcement gating; iPhone capture spec in `docs/datasets/IPHONE_SPATIAL_CAPTURE.md`).
Incoming data: `docs/datasets/HAZARDS_DATA_PLAN.md`.

Evaluation, segmentation, classification and export scripts are added when those stages start.
Training outputs go to `artifacts/runs/`; results summaries go to `results/hazards/`.
