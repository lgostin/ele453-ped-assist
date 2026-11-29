# Model 3: environmental perception

**Owner:** Daniel (confirmed). **Status:** 3A runs in the baseline (COCO yolov8n, no training). 3B is not started.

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

## Planned files

`model.py`, `dataset.py`, `train.py`, `evaluate.py`, `export.py` (3B only; 3A needs no training).
Training outputs go to `artifacts/runs/`; results summaries go to `results/hazards/`.
