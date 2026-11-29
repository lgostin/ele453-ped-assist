# Model 1: crossing context

**Owner:** pending team confirmation (see `CONTRIBUTING.md`). **Status:** not started. Data prepared; no model code yet.

## Responsibility

Recognize whether the user is approaching a crossing, and supply crossing context and
geometry to the runtime scheduler. Lightweight, low resolution, run periodically rather than every frame.

| | |
|---|---|
| Agreed | separate subsystem; periodic low-resolution inference; output feeds the scheduler |
| Initial approach | MobileNetV3-based semantic segmentation |
| Open | input resolution and period; output form (mask, presence score, crossing geometry); classifier vs segmentation baseline (`DATASET_REPORT.md` §12) |

## Data (under `$PED_ASSIST_DATA_ROOT`)

- `prepared/crossing_context/seg_v1`: binary crosswalk masks (0 background, 1 crosswalk, 255 ignore) from FPV and WalkScapes.
- `prepared/crossing_context/det_v1`: 1-class crosswalk YOLO (`data_all.yaml`, and `data_strict.yaml` without FPV).
- `prepared/crossing_context/manifest_presence.csv`, `manifest_centerline.csv`: image-level presence and PTL centre lines.

Read `docs/datasets/DATASET_REPORT.md` §8.3 and §9 before training. Key caveats: FPV masks only the
approached crosswalk, and pedestrian-view negatives come only from WalkScapes.

## Planned files

`model.py`, `dataset.py`, `train.py`, `evaluate.py`, `export.py`. Add each one when it is
implemented. Training outputs go to `artifacts/runs/`; results summaries go to `results/context/`.
