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
| spatial interpretation | tracking, geometry, walking-corridor estimation, optional depth | baseline versions in `ped_assist/tracking/` and `ped_assist/geometry/` |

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
`results/hazards/phase4_final/` (frozen selection, test leakage check, held-out test results).
Incoming data: `docs/datasets/HAZARDS_DATA_PLAN.md`.

Evaluation, segmentation, classification and export scripts are added when those stages start.
Training outputs go to `artifacts/runs/`; results summaries go to `results/hazards/`.
