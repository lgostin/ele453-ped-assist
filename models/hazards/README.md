# Model 3: environmental perception

**Owner:** Daniel (confirmed). **Status:** training and held-out evaluation complete, selection frozen
(`results/hazards/phase4_final/`, handoff `docs/decisions/2026-11-30-model3-deployment-handoff.md`): 3A = E7 (YOLOv8n,
960 px, conf 0.25, NMS IoU 0.7), 3B = E3 epoch 70 (640 px, conf 0.25, NMS IoU 0.5). Not yet integrated: the runtime
still runs COCO yolov8n as Model A. Spatial perception: v2 in `spatial/`; frozen detectors + spatial perception as
one standalone component in `perception/` (phase 6B, `results/hazards/model3_v1/`; ADR 0008 Revision 3, proposed).

## Responsibility

Always-on perception of the user's surroundings, independent of crossing context.

| Part | What | Status |
|---|---|---|
| **3A** general obstacles | YOLOv8n; baseline uses COCO weights, trained 12-class version from GuideCaneOD | baseline Model A (COCO) runs today; E7 selected and frozen, not integrated |
| **3B** ground hazards | experimental: YOLOv8n `surface_damage` (IndianFootpath + HRP4K); segmentation is the alternative | **optional**; E3 selected and frozen, adopt only if it improves hazard alerts |
| spatial interpretation | tracking, geometry, walking-corridor estimation, optional depth | baseline in `ped_assist/tracking/` and `ped_assist/geometry/`; prototype v2 in `spatial/` (standalone, not integrated, ADR 0008 proposed) |

Model 3 remains **one logical subsystem** even if it ends up using several networks. Split this
folder into `obstacles/`, `ground/` and `spatial/` only when their implementations justify it.

| | |
|---|---|
| Agreed | always on; 3A uses a COCO-pretrained YOLO; spatial interpretation uses tracking, geometry and the walking corridor |
| Decided (2026-11-29) | 3A ontology `hazards_3a` v1 (12 classes, `configs/datasets/ontology.yaml`); first 3A trains on GuideCaneOD only at 640 px; ROD kept for a later supplementary experiment; Canny proposals not used for 3B |
| Decided (2026-11-29) | 3B v1: single-class YOLOv8n `surface_damage`, ontology `hazards_3b` v1; RDD2022 excluded until official labels are recovered |
| Open | whether the trained 3A replaces COCO weights in the runtime (and the runtime input size); 3B adoption, box vs mask output, rate or merge into 3A; shared external evaluation partition (ADR 0009); depth sensor use |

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
| `obstacles/train_3a.py --masked --mosaic 0` | Phase 4: per-image class-loss masking for mixed sources (unified 13-class view) |
| `masked_loss.py` | class-loss masking: exhaustive classes per source + positive-anchor rule; refuses mosaic / MixUp across different masks |
| `ground/eval_3b.py` | 3B per source (IndianFootpath, HRP4K; `--view v2` adds RDD2022 and verified WalkScapes negatives): Ultralytics mAP / P / R, region recall, area precision, box-size ratio, false alarms |
| `ground/review_negatives.py` | contact sheets with 3B v1 detections for verifying pedestrian-view negatives by eye |
| `ground/eval_sidewalk.py` | 3B external point-hit recall on ProjectSidewalk, per tag, with the image fraction covered as the chance level |
| `ground/proposals.py` | 3B approach 3, step 1: ground region → Gaussian → Canny → closing → components → filter → NMS → padded crops, in original-image coordinates |
| `experiments/benchmark.py` | latency per stage (mean, p95), end-to-end and peak GPU memory at several input sizes; several `--weights` = separate models per frame |
| `select_checkpoint.py` | Phase 4 checkpoint selection for 3B and unified runs (pre-registered score and minimums) |
| `obstacles/size_ap.py` | 3A AP50 and recall by object size (COCO-style buckets in input pixels) ; per class precision / recall at a fixed confidence |
| `experiments/test_leakage.py` | test images linked to each model's training set (global leak groups, PTL scene edges) or to COCO; writes the leakage-reduced exclusion list |
| `experiments/bootstrap_3a.py` | paired image-level bootstrap intervals for 3A mAP50 and recall, and for differences between models |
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
| `perception/detectors.py` | the frozen 3A / 3B detectors from the manifest (SHA-256 and class names checked; E1 / E4 as alternatives) |
| `perception/model3.py`, `perception/interface.py` | the Model 3 component: `FrameInput` (per-source run states, sensors) -> tracked hazards with status, path state, eligibility; its interface in `perception/README.md` |
| `perception/recording.py`, `perception/fixtures.py` | ARKit metadata -> `FrameInput`; JSON form of the Swift equivalence fixtures (`tests/fixtures/model3/`) |
| `spatial/depth_hazards.py`, `spatial/depth_synthetic.py`, `spatial/DEPTH_HAZARDS_SPEC.md` | LiDAR level changes (descending edges, stairs, kerbs) by classical geometry, frozen development baseline `lidar_levelchange_dev_v1`; synthetic terrains for tests and fixtures; the specification for the Swift port |
| `spatial/depth_hazards_v2.py` | experimental v2 (steep-slope correction in the hidden-gap branch only; not deployed); `results/hazards/model3_depth_v2/` |
| `perception/lidar.py` | the observation interface of the independent source `lidar` (agreed field names, skipped without evidence) |
| `experiments/model3_depth_detect.py`, `model3_depth_eval.py`, `model3_depth_cost.py`, `model3_depth_fixtures.py`, `model3_depth_sequence.py`, `model3_depth_diagnose.py`, `model3_depth_v2_cost.py` | depth characterisation and detections over a session, RGB / LiDAR / fused comparison (every frame and the iPhone rates), cost at 5 Hz, Swift fixtures |
| `perception/pose_filter.py` | causal rejection of ARKit position discontinuities before the walking direction uses them |
| `experiments/model3_recording_check.py`, `model3_walking_check.py`, `model3_pose_check.py` | iPhone session checks: manifest, conventions, pose discontinuities, walking direction against ARKit's trajectory, rejection side effects |
| `experiments/model3_ios_detect.py`, `model3_ios_eval.py`, `model3_ios_metrics.py` | frozen detectors over a whole session (cached), replay of 13 configurations, consistency / eligibility / latency summaries |
| `viz/walk_viewer.py`, `walk_data.py`, `walk_draw.py`, `walk_video.py`, `clips.json` | offline viewer and annotated MP4 export of recorded walks from the cached detections, LiDAR v1-v4 caches and replays (CPU only, no network); `viz/README.md` |
| `viz/presentation_figures.py`, `figure_style.py`, `fig_*.py` | presentation figures (SVG + PNG) from committed results, and overlay stills from cached results; `viz/README.md` |
| `experiments/model3_segments.py`, `model3_annotation.py` | manually identified scene segments and development cases; the fixed annotation subset, its private export and CVAT import |
| `experiments/model3_*.py` | detection caches of the frozen models, replay under detector schedules, animated-still / synthetic / static evaluation, benchmark, fixtures, checkpoint verification |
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
`results/hazards/phase4_proposal/` (v2 views, global leak groups, masked training, Phase 4 training proposal),
`results/hazards/3a_vs_coco_v1/` (3A vs COCO, 640 vs 960 px, latency, compute and export paths),
`results/hazards/3b_surface_damage_v1/` (3B data preparation, training and per-source evaluation),
`results/hazards/phase4_campaign/` (E1–E7: pre-registered campaign, selection, 3A / 3B / unified results, latency),
`results/hazards/phase4_final/` (frozen selection, test leakage check, held-out test results),
`results/hazards/spatial_v0/` (spatial perception prototype: algorithms, WalkScapes / IndianFootpath / camera-motion results, latency, limitations),
`results/hazards/spatial_v1/` (standalone pipeline: persistence, scheduling, uncertainty, temporal and sensitivity evaluation, demo),
`results/hazards/spatial_v2/` (robustness: walking direction, long objects, class flips, persistence, announcement gating; iPhone capture spec in `docs/datasets/IPHONE_SPATIAL_CAPTURE.md`),
`results/hazards/model3_v1/` (the component with the frozen E7 / E3: re-evaluation, confidence and duplicates, schedules, benchmark),
`results/hazards/model3_rgb_v1/` (Phase 6C.1: the RGB baseline on the first real iPhone walk, no depth, no labels yet),
`results/hazards/model3_depth_v1/` (Phase 6C: LiDAR level-change perception, RGB vs LiDAR vs fused on the first walk),
`results/hazards/model3_night_v1/` (the frozen evaluation of the held-out night walk, reported apart);
`results/hazards/MODEL3_DAY_NIGHT_COMPARISON.md` (a one-page comparison of the two walks).
spatial_v0–v2 used the earlier 3A v1 / 3B v1 detections (640 px); model3_v1 uses the frozen selection.
Incoming data: `docs/datasets/HAZARDS_DATA_PLAN.md`.

Evaluation, segmentation, classification and export scripts are added when those stages start.
Training outputs go to `artifacts/runs/`; results summaries go to `results/hazards/`.
