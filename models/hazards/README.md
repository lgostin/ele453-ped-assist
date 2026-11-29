# Model 3: environmental perception

**Owner:** Daniel (confirmed). **Status:** 3A runs in the baseline and standalone (COCO yolov8n, no training),
benchmarked at 320–960 px. 3B: first classical-proposal experiment done; no network trained; architecture open.

## Responsibility

Always-on perception of the user's surroundings, independent of crossing context.

| Part | What | Status |
|---|---|---|
| **3A** general obstacles | COCO-pretrained YOLO detector (person, car, bus, truck, motorcycle, bicycle in the baseline) | baseline Model A, runs today |
| **3B** ground hazards | experimental: detection, segmentation, or classical edge-based region proposals + CNN classification | **optional**; adopt only if experiments show it adds value |
| spatial interpretation | tracking, geometry, walking-corridor estimation, optional depth | baseline versions in `ped_assist/tracking/` and `ped_assist/geometry/` |

Model 3 remains **one logical subsystem** even if it ends up using several networks. Split this
folder into `obstacles/`, `ground/` and `spatial/` only when their implementations justify it.

| | |
|---|---|
| Agreed | always on; 3A uses a COCO-pretrained YOLO; spatial interpretation uses tracking, geometry and the walking corridor |
| Open | whether 3B is adopted, and which of the three approaches; ground-hazard data source (no dataset is prepared yet; WalkScapes has `obstacle`, `wall` and `ground` classes); depth sensor use; 3A class list and input size |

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
| `ground/proposals.py` | 3B approach 3, step 1: ground region → Gaussian → Canny → closing → components → filter → NMS → padded crops, in original-image coordinates |
| `experiments/benchmark.py` | 3A latency per stage, end-to-end and peak GPU memory at several input sizes |
| `experiments/visualize.py` | figure of every proposal stage, candidate counts, sizes and latency |
| `experiments/eval_proposals.py` | proposal recall at IoU 0.25 / 0.50 against YOLO labels (HRP4K), proposals per image, latency, failure sheet |
| `experiments/rod_leakage.py` | checks ROD's cross-split Roboflow source-stem groups with flip / rotation-aware pHash |
| `experiments/label_completeness.py` | COCO yolov8n as an independent annotator: unlabelled people, vehicles, ... per dataset |

```powershell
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
`results/hazards/proposals_hrp4k_v1/` (edge-proposal recall on HRP4K: 2 % at IoU 0.25, not worth pursuing).
Incoming data: `docs/datasets/HAZARDS_DATA_PLAN.md`.

Training, evaluation, segmentation, classification and export scripts are added when those stages start.
Training outputs go to `artifacts/runs/`; results summaries go to `results/hazards/`.
